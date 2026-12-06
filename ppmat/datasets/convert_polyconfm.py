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

"""Convert trusted upstream LMDB/PyG records to portable numeric NPZ records."""

import argparse
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
from rdkit import Chem


def convert(row, task, active_indices=None):
    graph = row["whole_pyg"]
    coords = np.asarray(row["repeat_unit_atom_coordinates"], dtype=np.float32)
    r = int(row["repeat_unit_actual_num"])
    symbols = row["repeat_unit_atom_symbols"]
    atoms = np.array(
        [
            Chem.GetPeriodicTable().GetAtomicNumber(a) if a != "*" else 0
            for a in symbols
        ],
        dtype=np.int64,
    )
    if coords.ndim not in (3, 4) or coords.shape[-2:] != (len(atoms), 3):
        raise ValueError(
            f"Mismatch between atom template and conformer axes: {coords.shape}"
        )
    if r < 1 or r > coords.shape[-3]:
        raise ValueError(f"Invalid repeat count {r} for {coords.shape}")
    coords = coords[..., :r, :, :]
    data = dict(
        graph_x=np.asarray(graph.x, dtype=np.int64),
        edge_index=np.asarray(graph.edge_index, dtype=np.int64),
        edge_attr=np.asarray(graph.edge_attr, dtype=np.int64),
        psmi_rep=np.asarray(row["psmi_rep"], dtype=np.float32).reshape(768),
        num_units=np.int64(r),
        atoms=atoms,
        coords=coords,
    )
    if task == "property":
        if "target" in row:
            data["target"] = np.asarray(row["target"], dtype=np.float32).reshape(1)
    elif task == "design":
        unit = row["repeat_unit_pyg"]
        raw_types = np.asarray(unit.x).reshape(-1)
        lookup = {int(raw): i for i, raw in enumerate(active_indices)}
        data["design_atoms"] = np.array(
            [lookup[int(raw)] for raw in raw_types], dtype=np.int64
        )
        adjacency = np.zeros((len(raw_types), len(raw_types)), dtype=np.int64)
        src, dst = np.asarray(unit.edge_index)
        adjacency[src, dst] = np.asarray(unit.edge_attr).reshape(-1)
        if not np.array_equal(adjacency, adjacency.T):
            raise ValueError("Expected bidirectional design graph")
        data["design_bonds"] = adjacency
        data["condition"] = np.asarray(unit.y, dtype=np.float32).reshape(-1)
    elif task == "conformation":
        topo = row["repeat_unit_torsion_pyg"]
        edge_mask = getattr(topo, "edge_mask", None)
        if edge_mask is None:
            edge_mask = topo.mask_edges
        edges = np.asarray(topo.edge_index).T[np.asarray(edge_mask, dtype=bool)]
        masks = np.asarray(topo.mask_rotate, dtype=bool).reshape((-1, len(atoms)))
        if len(edges) != len(masks):
            raise ValueError("Inconsistent torsion bond and rotation mask counts")
        data.update(
            torsion_edges=edges.astype(np.int64),
            rotate_mask=masks,
            key_points=np.asarray(row["key_point_index"], dtype=np.int64),
            quaternions=np.asarray(row["rigids_0"], dtype=np.float32)[:r, :4],
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["conformation", "property", "design"])
    parser.add_argument("lmdb", type=Path)
    parser.add_argument("directory", type=Path, help="New output split directory")
    parser.add_argument("--metadata", type=Path, help="Design dataset .meta.json")
    args = parser.parse_args()
    active = None
    if args.task == "design":
        if not args.metadata:
            parser.error("design requires --metadata")
        meta = json.loads(args.metadata.read_text())
        active = np.flatnonzero(np.asarray(meta["atom_type_dist"]) > 0)
        if len(active) != len(meta["active_atoms"]):
            raise ValueError("Design metadata and atom vocabulary disagree")
    args.directory.mkdir(parents=True, exist_ok=False)
    with lmdb.open(str(args.lmdb), subdir=False, readonly=True, lock=False) as env:
        with env.begin() as txn, (args.directory / "manifest.txt.tmp").open(
            "w"
        ) as manifest:
            for key, value in txn.cursor():
                identity = int(key.decode("ascii"))
                record = convert(pickle.loads(value), args.task, active)
                name = f"{identity}.npz"
                np.savez_compressed(args.directory / name, **record)
                manifest.write(name + "\n")
    (args.directory / "manifest.txt.tmp").rename(args.directory / "manifest.txt")


if __name__ == "__main__":
    main()
