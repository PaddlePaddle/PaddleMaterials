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

import json
import os
import os.path as osp
import pickle
from typing import Any
from typing import Dict

import numpy as np
import paddle.distributed as dist
from ase import Atoms
from paddle.io import Dataset

from ppmat.datasets.build_structure import BuildStructure
from ppmat.datasets.geometric_data_type.data import Data
from ppmat.models import build_graph_converter
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.io import open_text
from ppmat.utils.io import read_json
from ppmat.utils.misc import is_equal


class HamiltonianDataset(Dataset):
    """Periodic Hamiltonian samples in the DeepH processed-directory format.

    File parsing and label selection belong to the dataset. BuildStructure and
    the configured graph converter handle structures and topology; LCMP feature
    preparation uses the model's spherical-harmonic convention.

    Args:
        path: Directory containing sample folders with geometry and rc.npz.
        build_graph_cfg: Common graph-converter factory configuration.
        hamiltonian_cfg: Hamiltonian target selection. ``orbital`` selects output
            channels; omit it for all blocks defined by orbital_types.dat.
        build_structure_cfg: BuildStructure configuration; preserve coordinates.
        nums: Optional maximum number of structures.
        cache_path: Directory for per-sample graph caches.
        overwrite: Rebuild caches even when their configuration matches.
        url: Dataset archive URL used if path does not exist.
        md5: Checksum of that dataset archive.
        split: Optional train, val or test partition.
        split_file: Partition JSON; defaults to the published checkpoint manifest.
        include_hamiltonian: Read rh.npz labels; disable for inference.
    """

    name = "graphene"
    url = "https://github.com/Belugaaaa/PaddleMaterials/releases/download/deeph-graphene-v1.0.0/deeph_graphene_dataset.zip"
    md5 = "0f8a77098cb9334214c6111f967e9afb"
    checkpoint_url = "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/Hamiltonian/graphene.zip"
    checkpoint_md5 = "d56da49ba4e83ac05f281c34eeff7a9c"

    def __init__(
        self,
        path: str,
        build_graph_cfg: Dict,
        hamiltonian_cfg: Dict | None = None,
        build_structure_cfg: Dict | None = None,
        nums: int | None = None,
        cache_path: str | None = None,
        overwrite: bool = False,
        url: str | None = None,
        md5: str | None = None,
        split: str | None = None,
        split_file: str | None = None,
        include_hamiltonian: bool = True,
        transforms=None,
    ):
        super().__init__()
        if not osp.exists(path):
            root_path = download.get_datasets_path_from_url(
                url or self.url, md5 or self.md5
            )
            path = osp.join(root_path, "processed")
        self.path = path
        self.hamiltonian_cfg = dict(hamiltonian_cfg or {})
        self.orbital = self.hamiltonian_cfg.get("orbital")
        self.transforms = transforms
        self.include_hamiltonian = include_hamiltonian
        self.build_structure_cfg = build_structure_cfg or {
            "format": "ase_atoms",
            "primitive": False,
            "niggli": False,
            "canocial": False,
            "num_cpus": 1,
        }
        if any(
            self.build_structure_cfg.get(key, default)
            for key, default in (
                ("primitive", False),
                ("niggli", True),
                ("canocial", True),
            )
        ):
            raise ValueError(
                "Hamiltonian matrices require primitive=False, niggli=False "
                "and canocial=False to preserve the original coordinates."
            )
        self.build_graph_cfg = build_graph_cfg
        self.default_dtype = np.dtype(
            build_graph_cfg["__init_params__"].get("default_dtype", "float32")
        ).type
        self.folder_list = sorted(
            osp.abspath(root) for root, _, files in os.walk(path) if "rc.npz" in files
        )
        if nums is not None:
            if nums <= 0:
                raise ValueError("nums must be positive.")
            self.folder_list = self.folder_list[:nums]
        self.num_samples = len(self.folder_list)
        if not self.num_samples:
            raise ValueError(
                f"No Hamiltonian samples containing rc.npz found in {path}."
            )
        # Match the suite's read/build/cache flow; raw geometry never includes labels.
        self.raw_data = [self.read_data(folder) for folder in self.folder_list]
        if self.orbital is None:
            self.orbital = self.build_orbital_mapping(self.raw_data)
        self.hamiltonian_cfg["orbital"] = self.orbital
        self.sample_ids = list(range(self.num_samples))
        if split is not None:
            if split not in {"train", "val", "test"}:
                raise ValueError("split must be train, val or test.")
            if split_file is None:
                package = download.get_weights_path_from_url(
                    self.checkpoint_url, self.checkpoint_md5
                )
                split_file = osp.join(package, "graphene_split.json")
            elif not osp.isabs(split_file) and not osp.isfile(split_file):
                split_file = osp.join(osp.dirname(path), split_file)
            split_data = read_json(os.fspath(split_file))
            if set(split_data) != {"train", "val", "test"}:
                raise ValueError("The split manifest must contain train, val and test.")
            entries = [str(entry) for group in split_data.values() for entry in group]
            if len(entries) != len(set(entries)):
                raise ValueError("Duplicate sample IDs in the split manifest.")
            folder_ids = {
                osp.relpath(folder, path): index
                for index, folder in enumerate(self.folder_list)
            }
            unknown = set(entries) - set(folder_ids)
            if unknown:
                raise ValueError(
                    f"Split manifest contains missing samples: {sorted(unknown)}"
                )
            if set(entries) != set(folder_ids):
                raise ValueError("The split manifest must cover all dataset samples.")
            self.sample_ids = [folder_ids[str(entry)] for entry in split_data[split]]
        self.cache_path = cache_path or path.rstrip(os.sep) + "_cache"
        self.structures = [
            osp.join(self.cache_path, "structures", f"{index:010d}.pkl")
            for index in range(self.num_samples)
        ]
        self.graphs = [
            osp.join(self.cache_path, "graphs", f"{index:010d}.pkl")
            for index in range(self.num_samples)
        ]
        self.properties = [
            osp.join(self.cache_path, "properties", f"{index:010d}.pkl")
            for index in range(self.num_samples)
        ]
        structure_cfg = {
            "version": 1,
            "folders": self.folder_list,
            "build_structure_cfg": self.build_structure_cfg,
        }
        graph_cfg = {"version": 1, "build_graph_cfg": self.build_graph_cfg}
        rebuild_structure = overwrite or not all(
            osp.isfile(item) for item in self.structures
        )
        rebuild_graph = overwrite or not all(osp.isfile(item) for item in self.graphs)
        for filename, expected, kind in (
            ("build_structure_cfg.pkl", structure_cfg, "structure"),
            ("build_graph_cfg.pkl", graph_cfg, "graph"),
        ):
            try:
                different = not is_equal(
                    self.load_from_cache(osp.join(self.cache_path, filename)), expected
                )
            except (OSError, EOFError, pickle.UnpicklingError):
                different = True
            if kind == "structure":
                rebuild_structure = rebuild_structure or different
            else:
                rebuild_graph = rebuild_graph or different
        rebuild_graph = rebuild_graph or rebuild_structure
        property_cfg = {
            "version": 1,
            "structure": structure_cfg,
            "graph": graph_cfg,
            "hamiltonian_cfg": self.hamiltonian_cfg,
        }
        rebuild_property = rebuild_graph or not all(
            osp.isfile(item) for item in self.properties
        )
        if include_hamiltonian and not rebuild_property:
            try:
                rebuild_property = not is_equal(
                    self.load_from_cache(
                        osp.join(self.cache_path, "hamiltonian_cfg.pkl")
                    ),
                    property_cfg,
                )
            except (OSError, EOFError, pickle.UnpicklingError):
                rebuild_property = True
        if dist.get_rank() == 0:
            if rebuild_structure:
                builder = BuildStructure(**self.build_structure_cfg)
                structures = builder([raw["structure"] for raw in self.raw_data])
                for filename, structure in zip(self.structures, structures):
                    self.save_to_cache(filename, structure)
                self.save_to_cache(
                    osp.join(self.cache_path, "build_structure_cfg.pkl"), structure_cfg
                )
            if rebuild_graph:
                converter = build_graph_converter(build_graph_cfg)
                for index, raw in enumerate(self.raw_data):
                    structure = self.load_from_cache(self.structures[index])
                    graph = converter(structure, raw["local_rotations"])
                    self.save_to_cache(self.graphs[index], graph)
                self.save_to_cache(
                    osp.join(self.cache_path, "build_graph_cfg.pkl"), graph_cfg
                )
                logger.info(
                    f"Cached {self.num_samples} Hamiltonian graphs and LCMP features"
                )
            if include_hamiltonian and rebuild_property:
                for index, folder in enumerate(self.folder_list):
                    labels = self.read_property_data(
                        folder,
                        self.load_from_cache(self.graphs[index]),
                        self.load_from_cache(self.structures[index]),
                    )
                    self.save_to_cache(self.properties[index], labels)
                self.save_to_cache(
                    osp.join(self.cache_path, "hamiltonian_cfg.pkl"), property_cfg
                )
        if dist.is_initialized():
            dist.barrier()

    @staticmethod
    def build_orbital_mapping(raw_data):
        """Use per-atom basis metadata as the source of full-block dimensions."""
        counts_by_species = {}
        for raw in raw_data:
            for number, count in zip(raw["structure"].numbers, raw["orbital_counts"]):
                number, count = int(number), int(count)
                if number in counts_by_species and counts_by_species[number] != count:
                    raise ValueError(
                        "Different basis sizes for one species; "
                        "configure target orbitals explicitly."
                    )
                counts_by_species[number] = count
        # Columns follow row-major orbital pairs; masks handle mixed basis sizes.
        maximum = max(counts_by_species.values())
        return [
            {
                f"{a} {b}": [i, j]
                for a, na in sorted(counts_by_species.items())
                for b, nb in sorted(counts_by_species.items())
                if i < na and j < nb
            }
            for i in range(maximum)
            for j in range(maximum)
        ]

    def read_data(self, folder):
        """Read geometry, orbital metadata and local frames, without labels."""
        with open_text(osp.join(folder, "lat.dat")) as stream:
            lattice = np.loadtxt(stream).T
        with open_text(osp.join(folder, "element.dat")) as stream:
            numbers = np.loadtxt(stream, dtype=np.int64).reshape(-1)
        with open_text(osp.join(folder, "site_positions.dat")) as stream:
            positions = np.loadtxt(stream).reshape(3, -1).T
        with open_text(osp.join(folder, "orbital_types.dat")) as stream:
            orbital_counts = [
                sum(2 * int(degree) + 1 for degree in line.split())
                for line in stream
                if line.strip()
            ]
        if len(orbital_counts) != len(numbers):
            raise ValueError("Orbital metadata must contain one entry per atom.")
        with np.load(osp.join(folder, "rc.npz")) as matrices:
            rotations = {
                (
                    *json.loads(key)[:3],
                    json.loads(key)[3] - 1,
                    json.loads(key)[4] - 1,
                ): np.asarray(value, dtype=self.default_dtype)
                for key, value in matrices.items()
            }
        return {
            "structure": Atoms(
                numbers=numbers, positions=positions, cell=lattice, pbc=True
            ),
            "local_rotations": rotations,
            "orbital_counts": np.asarray(orbital_counts, dtype=np.int64),
        }

    @staticmethod
    def assemble_input(graph, structure, folder, orbital_counts):
        """Assemble model arrays in the dataset before tensor collation."""
        numbers = np.asarray(structure.atomic_numbers, dtype=np.int64)
        return Data(
            num_nodes=len(structure),
            x=numbers,
            edge_index=graph.edges.T,
            edge_attr=graph.edge_feat["edge_attr"],
            pos=np.asarray(
                structure.cart_coords, dtype=graph.edge_feat["edge_attr"].dtype
            ),
            sub_atom_idx=graph.edge_feat["subgraph_atom_idx"],
            sub_edge_idx=graph.edge_feat["subgraph_edge_idx"],
            sub_edge_ang=graph.edge_feat["subgraph_edge_ang"],
            sub_index=graph.edge_feat["subgraph_index"],
            structure_lattice=np.asarray(
                structure.lattice.matrix, dtype=graph.edge_feat["edge_attr"].dtype
            ).reshape(1, 3, 3),
            structure_frac_coords=np.asarray(
                structure.frac_coords, dtype=graph.edge_feat["edge_attr"].dtype
            ),
            structure_atomic_numbers=numbers,
            structure_folder=osp.abspath(folder),
            orbital_counts=orbital_counts,
        )

    def read_property_data(self, folder, graph, structure):
        """Read rh.npz supervision and select the configured orbital entries."""
        shifts = np.rint(
            (
                graph.edge_feat["edge_attr"][:, 4:7]
                - graph.edge_feat["edge_attr"][:, 7:10]
            )
            @ np.linalg.inv(
                np.asarray(structure.lattice.matrix, dtype=self.default_dtype)
            )
        ).astype(int)
        keys = [
            json.dumps([*(int(value) for value in shift), int(i) + 1, int(j) + 1])
            for shift, (i, j) in zip(shifts, graph.edges)
        ]
        label = np.zeros((len(keys), len(self.orbital)), dtype=self.default_dtype)
        mask = np.zeros(label.shape, dtype=bool)
        numbers = np.asarray(structure.atomic_numbers)
        with np.load(osp.join(folder, "rh.npz")) as matrices:
            # Normalize JSON whitespace without changing the archive's edge order.
            by_key = {tuple(json.loads(key)): key for key in matrices.files}
            blocks = []
            for key in keys:
                source = by_key.get(tuple(json.loads(key)))
                if source is None:
                    raise ValueError("Graph contains edges without Hamiltonian labels.")
                blocks.append(matrices[source])
        numbers_i, numbers_j = numbers[graph.edges.T]
        for column, entries in enumerate(self.orbital):
            for pair, (orbital_i, orbital_j) in entries.items():
                number_i, number_j = map(int, pair.split())
                selected = np.flatnonzero(
                    (numbers_i == number_i) & (numbers_j == number_j)
                )
                label[selected, column] += [
                    blocks[index][orbital_i, orbital_j] for index in selected
                ]
                mask[selected, column] = True
        return {"label": label, "mask": mask}

    def save_to_cache(self, cache_path: str, data: Any):
        os.makedirs(osp.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as stream:
            pickle.dump(data, stream)

    def load_from_cache(self, cache_path: str):
        with open(cache_path, "rb") as stream:
            return pickle.load(stream)

    def __getitem__(self, index: int):
        index = self.sample_ids[index]
        structure = self.load_from_cache(self.structures[index])
        graph = self.load_from_cache(self.graphs[index])
        sample = self.assemble_input(
            graph,
            structure,
            self.folder_list[index],
            self.raw_data[index]["orbital_counts"],
        )
        if self.include_hamiltonian:
            for key, value in self.load_from_cache(self.properties[index]).items():
                sample[key] = value
        return self.transforms(sample) if self.transforms is not None else sample

    def __len__(self):
        return len(self.sample_ids)
