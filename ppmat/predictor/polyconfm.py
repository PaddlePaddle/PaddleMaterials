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

"""Sample a trained Paddle PolyConFM checkpoint on a numeric polymer record."""

import argparse
import json
from pathlib import Path

import numpy as np
import paddle
from omegaconf import OmegaConf

from ppmat.models import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-atoms", type=int, help="Requested graph size for design")
    parser.add_argument(
        "--geometry", type=Path, help="Conformation sampling NPZ for this same polymer"
    )
    parser.add_argument(
        "--condition",
        nargs="+",
        type=float,
        help="Override design conditions in training order",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Design metadata with active_atoms; export decoded SMILES",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paddle.seed(args.seed)
    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    config["Model"]["__init_params__"].pop("encoder_checkpoint", None)
    model = build_model(config["Model"])
    weights = paddle.load(args.checkpoint)
    missing, extra = model.set_state_dict(weights)
    if missing or extra:
        raise ValueError(f"Incompatible checkpoint: missing={missing}, extra={extra}")
    model.eval()
    with np.load(args.input, allow_pickle=False) as data:
        record = {k: paddle.to_tensor(data[k]) for k in data.files}
    if args.geometry:
        with np.load(args.geometry, allow_pickle=False) as geom:
            coords = geom["local_coordinates"]
            if coords.shape != (
                int(record["num_units"].item()),
                len(record["atoms"]),
                3,
            ):
                raise ValueError(
                    "Generated geometry does not match the reference polymer"
                )
            record["coords"] = paddle.to_tensor(coords)
    if args.condition:
        record["condition"] = paddle.to_tensor(args.condition, dtype="float32")
    result = {
        k: v.numpy() for k, v in model.sample(record, num_atoms=args.num_atoms).items()
    }
    if model.task == "design" and args.metadata:
        from rdkit import Chem

        symbols = json.loads(args.metadata.read_text())["active_atoms"]
        if len(symbols) != model.head.atom_classes:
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
        valid = (
            Chem.SanitizeMol(mol, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE
        )
        result["smiles"] = np.asarray(Chem.MolToSmiles(mol) if valid else "")
        sites = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        result["valid_linear_repeat"] = np.bool_(
            valid
            and len(Chem.GetMolFrags(mol)) == 1
            and len(sites) == 2
            and all(a.GetDegree() == 1 for a in sites)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        np.savez(f, **result)


if __name__ == "__main__":
    main()
