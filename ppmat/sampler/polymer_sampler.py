# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sampling and prediction for one numeric PolyConFM polymer record."""

import inspect
import json
from pathlib import Path

import numpy as np
import paddle
from omegaconf import OmegaConf

from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.models.polyconfm.pretrained_encoder import PretrainedPolymerEncoder
from ppmat.utils import save_load

_LEGACY_DETERMINISTIC_BUFFERS = {"head.rotation_schedule.angle_cdf"}


def _decode_design(result, symbols, atom_classes):
    from rdkit import Chem

    if len(symbols) != atom_classes:
        raise ValueError("Atom vocabulary size does not match the design head")
    mol = Chem.RWMol()
    for index in result["atom_types"]:
        mol.AddAtom(Chem.Atom(symbols[index]))
    types = [
        None,
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    ]
    bonds = result["bond_types"]
    for a, b in zip(*np.nonzero(np.triu(bonds, 1))):
        mol.AddBond(int(a), int(b), types[bonds[a, b]])
    valid = Chem.SanitizeMol(mol, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE
    result["smiles"] = np.asarray(Chem.MolToSmiles(mol) if valid else "")
    sites = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    result["valid_linear_repeat"] = np.bool_(
        valid
        and len(Chem.GetMolFrags(mol)) == 1
        and len(sites) == 2
        and all(a.GetDegree() == 1 for a in sites)
    )


class PolymerSampler:
    """Load a native Polymer checkpoint and sample an NPZ record."""

    def __init__(
        self,
        config_path=None,
        checkpoint_path=None,
        *,
        model_name=None,
        weights_name=None,
        config_overrides=None,
    ):
        self.config_path = Path(config_path) if config_path is not None else None
        overrides = OmegaConf.from_dotlist(config_overrides or [])
        if model_name is not None:
            if config_path is not None or checkpoint_path is not None:
                raise ValueError(
                    "A named model and a local configuration are mutually exclusive"
                )

            def modify(config):
                return OmegaConf.to_container(
                    OmegaConf.merge(config, overrides.get("Model", {})), resolve=True
                )

            self.model, _ = build_model_from_name(model_name, weights_name, modify)
        else:
            if (
                config_path is None
                or checkpoint_path is None
                or weights_name is not None
            ):
                raise ValueError(
                    "Provide a local config and checkpoint, or a named model"
                )
            config = OmegaConf.merge(OmegaConf.load(config_path), overrides)
            model_config = OmegaConf.to_container(config.Model, resolve=True)
            model_config.get("__init_params__", {}).pop("encoder_checkpoint", None)
            self.model = build_model(model_config)
            if Path(checkpoint_path).is_dir() or str(checkpoint_path).startswith(
                "https://"
            ):
                save_load.load_pretrain(self.model, str(checkpoint_path))
            else:
                weights = paddle.load(str(checkpoint_path))
                state_dict = weights.get("state_dict", weights)
                missing, extra = self.model.set_state_dict(state_dict)
                # Older native checkpoints predate the persisted SO(3) angle
                # table. It is derived from ``steps`` in the constructor, so
                # keeping that one missing buffer is equivalent to loading it.
                legacy_buffer_only = (
                    not isinstance(self.model, PretrainedPolymerEncoder)
                    and set(missing) == _LEGACY_DETERMINISTIC_BUFFERS
                    and not extra
                )
                if (missing or extra) and not legacy_buffer_only:
                    raise ValueError(
                        f"Incompatible checkpoint: missing={missing}, extra={extra}"
                    )
        self.model.eval()

    def _metadata(self, metadata=None):
        """Resolve design metadata from the CLI or the model's package config."""
        candidates = []
        if metadata is not None:
            candidates.append(Path(metadata))
        configured = getattr(self.model, "metadata_path", None)
        if configured is not None:
            candidates.append(Path(configured))
            if self.config_path is not None and not Path(configured).is_absolute():
                candidates.append(self.config_path.parent / configured)
        for candidate in candidates:
            if candidate.is_file():
                return json.loads(candidate.read_text())
        if metadata is not None:
            raise FileNotFoundError(f"Polymer design metadata not found: {metadata}")
        return None

    @paddle.no_grad()
    def sample_file(
        self,
        input_path,
        output_path,
        *,
        geometry=None,
        condition=None,
        num_atoms=None,
        metadata=None,
        seed=42,
    ):
        """Read one NPZ sample, optionally use generated geometry, and save results."""
        if seed is not None:
            paddle.seed(seed)
        with np.load(input_path, allow_pickle=False) as data:
            record = {k: paddle.to_tensor(data[k]) for k in data.files}
        if geometry is not None:
            with np.load(geometry, allow_pickle=False) as data:
                if "local_coordinates" not in data.files:
                    raise ValueError(
                        "Geometry NPZ must contain a local_coordinates array"
                    )
                coords = data["local_coordinates"]
                if coords.shape != (
                    int(record["num_units"].item()),
                    len(record["atoms"]),
                    3,
                ):
                    raise ValueError(
                        "Generated geometry does not match the reference polymer"
                    )
                record["coords"] = paddle.to_tensor(coords)
        if condition is not None:
            record["condition"] = paddle.to_tensor(condition, dtype="float32")
        options = {"num_atoms": num_atoms}
        design_info = self._metadata(metadata) if self.model.task == "design" else None
        if design_info is not None:
            if "metadata" in inspect.signature(self.model.sample).parameters:
                options["metadata"] = design_info
        result = {k: v.numpy() for k, v in self.model.sample(record, **options).items()}
        if design_info is not None:
            _decode_design(
                result, design_info["active_atoms"], self.model.head.atom_classes
            )
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez(f, **result)
        return result
