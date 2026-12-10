# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import copy
import os
import os.path as osp
import pickle
from typing import Any
from typing import Callable
from typing import Dict
from typing import Optional

import numpy as np
import paddle
import paddle.distributed as dist
import pandas as pd
from paddle.io import Dataset

from ppmat.datasets.build_solvent import BuildSolvent
from ppmat.datasets.custom_data_type import ConcatNumpyWarper
from ppmat.models import build_graph_converter
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.download import DATASETS_HOME
from ppmat.utils.misc import RankZeroOnly
from ppmat.utils.misc import is_equal
from ppmat.vocab import build_vocab

__all__ = ["BinaryMixtureDataset"]


def build_mixture(solvent1, solvent2, x1):
    """Assemble two cached solvents and their composition."""
    x1 = float(x1)
    if not 0.0 <= x1 <= 1.0:
        raise ValueError("Mole fraction x1 must be finite and in [0, 1].")
    return {
        "g1": solvent1["graph"],
        "g2": solvent2["graph"],
        "atom_properties1": ConcatNumpyWarper(solvent1["atom_properties"]),
        "atom_properties2": ConcatNumpyWarper(solvent2["atom_properties"]),
        "hba1": np.asarray([solvent1["hba"]], dtype=np.float32),
        "hbd1": np.asarray([solvent1["hbd"]], dtype=np.float32),
        "hba2": np.asarray([solvent2["hba"]], dtype=np.float32),
        "hbd2": np.asarray([solvent2["hbd"]], dtype=np.float32),
        "x1": np.asarray([x1], dtype=np.float32),
    }


class BinaryMixtureDataset(Dataset):
    """Binary-mixture activity-coefficient dataset.

    Molecular graphs are built once and cached as indexed pickle files.

    Args:
        path: Path to the binary activity CSV. If it does not exist, the
            dataset will be downloaded.
        split_cfg: Options for preparing missing train/validation CSVs.
        solvent_list_path: Path to the solvent metadata CSV. Defaults to a
            ``solvent_list.csv`` sibling of ``path``.
        vocab: Vocabulary package provided by the shared vocabulary builder.
        build_molecule_cfg: Options for BuildMolecule. Defaults to SMILES.
        build_graph_cfg: Config for building molecular graphs.
        property_names: CSV columns to expose as labels. Defaults to both activity
            coefficients.
        transforms: Optional transform applied to each assembled sample.
        filter_unvalid: Exclude rows with nonfinite selected labels.
        cache_path: Directory for cached molecular graphs. Defaults to a
            ``_cache`` sibling of the data directory.
        overwrite: Whether to rebuild the cache even if it exists.
    """

    activity_properties = ("solv1_gamma", "solv2_gamma")
    name = "binary_activity"
    url = "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/"  # noqa
    md5 = {
        "output_binary_with_inf_all.csv": "67c7b4112cb248c7284004bab14398a4",
        "solvent_list.csv": "5fdb2e2295b327cd111cea5e19db9fcf",
    }

    def __init__(
        self,
        path: str = "./data/binary_activity/output_binary_with_inf_all.csv",
        solvent_list_path: Optional[str] = None,
        vocab: Optional[Dict] = None,
        build_graph_cfg: Optional[Dict] = None,
        build_molecule_cfg: Optional[Dict] = None,
        property_names: Optional[list[str]] = None,
        transforms: Optional[Callable] = None,
        cache_path: Optional[str] = None,
        overwrite: bool = False,
        filter_unvalid: bool = True,
        split_cfg: Optional[Dict] = None,
    ):
        super().__init__()
        vocab = build_vocab(vocab)

        if split_cfg is not None and osp.basename(path) in ("train.csv", "val.csv"):
            from ppmat.datasets.split_binary_activity_data import prepare_splits

            missing = [not osp.exists(path)]
            if dist.is_initialized():
                dist.broadcast_object_list(missing, src=0)
            if missing[0]:
                split_cfg = dict(split_cfg)
                input_path = split_cfg.pop("input_path")
                input_name = osp.basename(input_path)
                logger.message("The dataset split is not found. Preparing it now.")
                if not osp.exists(input_path):
                    if input_name not in self.md5:
                        raise FileNotFoundError(input_path)
                    input_path = download.get_path_from_url(
                        self.url + input_name,
                        osp.dirname(input_path) or ".",
                        md5sum=self.md5[input_name],
                        decompress=False,
                    )
                with RankZeroOnly() as is_master:
                    if is_master:
                        prepare_splits(
                            input_path,
                            osp.dirname(path),
                            reuse_existing=True,
                            **split_cfg,
                        )

        if not osp.exists(path):
            if osp.basename(path) not in self.md5:
                raise FileNotFoundError(
                    f"Dataset file {path} does not exist. Prepare the train/validation "
                    "CSV files with ppmat.datasets.split_binary_activity_data first."
                )
            logger.message("The dataset is not found. Will download it now.")
            root_path = osp.join(DATASETS_HOME, self.name)
            os.makedirs(root_path, exist_ok=True)
            path = download.get_path_from_url(
                self.url + osp.basename(path),
                root_path,
                md5sum=self.md5.get(osp.basename(path)),
                decompress=False,
            )
        if solvent_list_path is None:
            solvent_list_path = osp.join(osp.dirname(path), "solvent_list.csv")
        if not osp.exists(solvent_list_path):
            root_path = osp.join(DATASETS_HOME, self.name)
            os.makedirs(root_path, exist_ok=True)
            solvent_list_path = download.get_path_from_url(
                self.url + "solvent_list.csv",
                root_path,
                md5sum=self.md5.get("solvent_list.csv"),
                decompress=False,
            )

        self.path = path
        self.solvent_list_path = solvent_list_path
        self.build_graph_cfg = (
            copy.deepcopy(build_graph_cfg)
            if build_graph_cfg is not None
            else {
                "__class_name__": "MolecularGraphConverter",
                "__init_params__": {
                    "remove_h": False,
                    "add_self_loops": True,
                    "edge_mode": "bidirectional",
                },
            }
        )
        if vocab is not None and "__init_params__" in self.build_graph_cfg:
            self.build_graph_cfg["__init_params__"]["vocab"] = vocab
        self.build_molecule_cfg = build_molecule_cfg or {"format": "smiles"}
        self.transforms = transforms

        if cache_path is not None:
            self.cache_path = cache_path
        else:
            self.cache_path = osp.join(
                osp.split(path)[0] + "_cache",
                osp.splitext(osp.basename(path))[0],
            )
        logger.info(f"Cache path: {self.cache_path}")

        self.cache_exists = osp.exists(self.cache_path)

        self.row_data = self.read_data(path)
        self.property_names = (
            list(self.activity_properties) if property_names is None else property_names
        )
        if isinstance(self.property_names, str):
            self.property_names = [self.property_names]
        self.property_data = self.read_property_data(self.row_data, self.property_names)
        if filter_unvalid and self.property_names:
            self.filter_unvalid_by_property()
        self.num_samples = len(self.row_data)
        logger.info(f"Load {self.num_samples} binary-mixture samples from {path}")

        self.solvent_smiles = self.read_solvent_smiles(solvent_list_path)
        self.solvent_ids = list(self.solvent_smiles)
        self.solvent_index = {
            solvent_id: index for index, solvent_id in enumerate(self.solvent_ids)
        }
        self.num_solvents = len(self.solvent_ids)

        # Resolve the two cached-solvent indices once for each row.
        self.mixture_indices = (
            self.row_data[["solv1", "solv2"]]
            .replace(self.solvent_index)
            .to_numpy(dtype=np.int64)
        )
        self.compositions = self.row_data["solv1_x"].to_numpy()
        graph_cache_path = osp.join(self.cache_path, "graphs")
        self.graphs = [
            osp.join(graph_cache_path, f"{index:010d}.pkl")
            for index in range(self.num_solvents)
        ]
        config_cache_path = osp.join(self.cache_path, "build_graph_cfg.pkl")

        cache_config = {
            "build_graph_cfg": self.build_graph_cfg,
            "build_molecule_cfg": self.build_molecule_cfg,
            "format": "molecular_graph_and_atom_properties",
            "solvent_ids": self.solvent_ids,
            "solvent_smiles": [
                self.solvent_smiles[solvent_id] for solvent_id in self.solvent_ids
            ],
        }

        if self.cache_exists and not overwrite:
            try:
                if not all(osp.exists(path) for path in self.graphs):
                    raise FileNotFoundError("The cached graph files are incomplete.")
                cached_config = self.load_from_cache(config_cache_path)
                if is_equal(cached_config, cache_config):
                    logger.info(
                        "The cached graph configuration matches the current "
                        "settings. Reusing previously generated molecular graphs."
                    )
                else:
                    logger.warning(
                        "build_graph_cfg or solvent metadata differs from cache. "
                        "Will rebuild the graphs."
                    )
                    overwrite = True
            except Exception as error:
                logger.warning(error)
                logger.warning(
                    "Failed to load graph cache metadata. Will rebuild the graphs."
                )
                overwrite = True

        if overwrite or not self.cache_exists:
            if not dist.is_initialized() or dist.get_rank() == 0:
                os.makedirs(graph_cache_path, exist_ok=True)
                build_solvent = BuildSolvent(
                    build_graph_converter(self.build_graph_cfg),
                    self.build_molecule_cfg,
                )
                for graph_path, solvent_id in zip(self.graphs, self.solvent_ids):
                    self.save_to_cache(
                        graph_path, build_solvent(self.solvent_smiles[solvent_id])
                    )
                self.save_to_cache(config_cache_path, cache_config)
                logger.info(f"Save {self.num_solvents} graphs to {graph_cache_path}")
            if dist.is_initialized():
                dist.barrier()

    def read_data(self, path):
        """Read the binary-mixture records."""
        return pd.read_csv(path, low_memory=False)

    def read_property_data(self, data: pd.DataFrame, property_names: list[str]):
        return {
            name: pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=np.float32)
            for name in property_names
        }

    def filter_unvalid_by_property(self):
        valid = np.isfinite(np.column_stack(list(self.property_data.values()))).all(
            axis=1
        )
        self.row_data = self.row_data.loc[valid].reset_index(drop=True)
        self.property_data = {
            name: values[valid] for name, values in self.property_data.items()
        }

    def read_solvent_smiles(self, solvent_list_path):
        """Read SMILES for solvent IDs used by the dataset."""
        solvents = pd.read_csv(solvent_list_path, index_col="solvent_id")
        if "smiles_can" not in solvents:
            raise ValueError("Solvent metadata must contain 'smiles_can'.")
        solvent_ids = pd.unique(
            self.row_data[["solv1", "solv2"]].to_numpy().ravel()
        ).tolist()
        return {
            solvent_id: solvents.loc[solvent_id, "smiles_can"]
            for solvent_id in solvent_ids
        }

    def save_to_cache(self, cache_path: str, data: Any):
        with open(cache_path, "wb") as file:
            pickle.dump(data, file)

    def load_from_cache(self, cache_path: str):
        if osp.exists(cache_path):
            with open(cache_path, "rb") as file:
                return pickle.load(file)
        raise FileNotFoundError(f"No such file or directory: {cache_path}")

    def __getitem__(self, idx: int):
        """Get one binary-mixture sample."""
        if isinstance(idx, paddle.Tensor):
            idx = idx.item()
        first, second = self.mixture_indices[idx]
        data = build_mixture(
            self.load_from_cache(self.graphs[first]),
            self.load_from_cache(self.graphs[second]),
            self.compositions[idx],
        )
        data.update(
            {
                name: np.asarray([values[idx]], dtype=np.float32)
                for name, values in self.property_data.items()
            }
        )
        if all(name in self.property_data for name in self.activity_properties):
            data["gamma"] = np.asarray(
                [self.property_data[name][idx] for name in self.activity_properties],
                dtype=np.float32,
            )
        data["id"] = self.row_data["id"].iloc[idx] if "id" in self.row_data else idx
        return self.transforms(data) if self.transforms is not None else data

    def __len__(self):
        return self.num_samples
