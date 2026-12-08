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
from ppmat.models.deeph.lcmp import build_lcmp_subgraph
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.io import open_text
from ppmat.utils.io import read_json
from ppmat.utils.misc import is_equal


class DeepHData(Data):
    """Graph sample with DeepH-specific batching increments."""

    def __cat_dim__(self, key, value):
        if key in {"sub_atom_idx", "sub_edge_idx", "sub_edge_ang", "sub_index"}:
            return 0
        return super().__cat_dim__(key, value)

    def __inc__(self, key, value):
        if key == "sub_atom_idx":
            return self.num_nodes
        if key == "sub_edge_idx":
            return self.num_edges
        if key == "sub_index":
            return self.num_edges * 2
        return super().__inc__(key, value)


class HamiltonianDataset(Dataset):
    """Periodic Hamiltonian samples in the DeepH processed-directory format.

    File parsing and label selection belong to the dataset. BuildStructure and
    the configured graph converter handle structures and topology; LCMP feature
    preparation uses the model's spherical-harmonic convention.

    Args:
        path: Directory containing sample folders with geometry and rc.npz.
        build_graph_cfg: Common graph-converter factory configuration.
        species: Atomic numbers in checkpoint embedding order.
        num_l: Number of spherical-harmonic degrees for LCMP features.
        orbital: Species-pair orbital entries to predict.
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
        species,
        num_l: int,
        orbital=None,
        build_structure_cfg: Dict | None = None,
        nums: int | None = None,
        cache_path: str | None = None,
        overwrite: bool = False,
        url: str | None = None,
        md5: str | None = None,
        split: str | None = None,
        split_file: str | None = None,
        include_hamiltonian: bool = True,
    ):
        super().__init__()
        if not osp.exists(path):
            root_path = download.get_datasets_path_from_url(
                url or self.url, md5 or self.md5
            )
            path = osp.join(root_path, "processed")
        self.path = path
        self.species = list(species)
        self.num_l = num_l
        self.orbital = orbital
        self.include_hamiltonian = include_hamiltonian
        if include_hamiltonian and not orbital:
            raise ValueError("Configure orbital entries for Hamiltonian labels.")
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
        self.graphs = [
            osp.join(self.cache_path, "graphs", f"{index:010d}.pkl")
            for index in range(self.num_samples)
        ]
        cfg_cache_path = osp.join(self.cache_path, "dataset_cfg.pkl")
        cache_cfg = {
            "cache_version": 6,
            "folders": self.folder_list,
            "build_structure_cfg": self.build_structure_cfg,
            "build_graph_cfg": self.build_graph_cfg,
            "species": self.species,
            "num_l": num_l,
            "orbital": orbital,
            "include_hamiltonian": include_hamiltonian,
        }
        if all(osp.isfile(path) for path in self.graphs) and not overwrite:
            try:
                overwrite = not is_equal(
                    self.load_from_cache(cfg_cache_path), cache_cfg
                )
            except (OSError, EOFError, pickle.UnpicklingError):
                overwrite = True
        else:
            overwrite = True
        if overwrite and dist.get_rank() == 0:
            structure_builder = BuildStructure(**self.build_structure_cfg)
            converter = build_graph_converter(build_graph_cfg)
            for index, folder in enumerate(self.folder_list):
                raw = self.read_data(folder)
                structure = structure_builder(raw["structure"])
                graph = converter(structure, raw["local_rotations"])
                sample = self.assemble_input(
                    graph, structure, folder, raw["orbital_counts"]
                )
                if include_hamiltonian:
                    for key, value in self.read_property_data(
                        folder, graph, structure
                    ).items():
                        sample[key] = value
                self.save_to_cache(self.graphs[index], sample)
                if (index + 1) % 25 == 0 or index + 1 == self.num_samples:
                    logger.info(
                        f"Cached {index + 1}/{self.num_samples} Hamiltonian graphs"
                    )
            self.save_to_cache(cfg_cache_path, cache_cfg)
        if dist.is_initialized():
            dist.barrier()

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

    def assemble_input(self, graph, structure, folder, orbital_counts):
        """Assemble model arrays in the dataset before tensor collation."""
        numbers = np.asarray(structure.atomic_numbers, dtype=np.int64)
        species_to_index = {
            int(number): index for index, number in enumerate(self.species)
        }
        unknown = set(numbers) - set(species_to_index)
        if unknown:
            raise ValueError(
                f"Structure contains species missing from the model: {sorted(unknown)}"
            )
        subgraph = build_lcmp_subgraph(
            graph.edge_index,
            graph.edge_attr,
            graph.local_rotations,
            graph.connected_atoms,
            graph.connected_edges,
            self.num_l,
        )
        return DeepHData(
            num_nodes=len(structure),
            x=np.asarray(
                [species_to_index[int(number)] for number in numbers], dtype=np.int64
            ),
            edge_index=graph.edge_index,
            edge_attr=graph.edge_attr,
            pos=np.asarray(structure.cart_coords, dtype=self.default_dtype),
            sub_atom_idx=subgraph["subgraph_atom_idx"],
            sub_edge_idx=subgraph["subgraph_edge_idx"],
            sub_edge_ang=subgraph["subgraph_edge_ang"],
            sub_index=subgraph["subgraph_index"],
            structure_lattice=np.asarray(
                structure.lattice.matrix, dtype=self.default_dtype
            ).reshape(1, 3, 3),
            structure_frac_coords=np.asarray(
                structure.frac_coords, dtype=self.default_dtype
            ),
            structure_atomic_numbers=numbers,
            structure_folder=osp.abspath(folder),
            orbital_counts=orbital_counts,
        )

    def read_property_data(self, folder, graph, structure):
        """Read rh.npz supervision and select the configured orbital entries."""
        shifts = np.rint(
            (graph.edge_attr[:, 4:7] - graph.edge_attr[:, 7:10])
            @ np.linalg.inv(
                np.asarray(structure.lattice.matrix, dtype=self.default_dtype)
            )
        ).astype(int)
        keys = [
            json.dumps([*(int(value) for value in shift), int(i) + 1, int(j) + 1])
            for shift, (i, j) in zip(shifts, graph.edge_index.T)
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
        numbers_i, numbers_j = numbers[graph.edge_index]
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

    @staticmethod
    def restore_hamiltonian(prediction, model_input, orbital):
        """Restore edge outputs to matrix blocks using sample metadata."""

        def to_numpy(value):
            return value.numpy() if hasattr(value, "numpy") else np.asarray(value)

        lattice = to_numpy(model_input["structure_lattice"])
        if lattice.reshape(-1, 3, 3).shape[0] != 1:
            raise ValueError("Hamiltonian export expects batch_size=1.")
        prediction = to_numpy(prediction)
        edges = to_numpy(model_input["edge_index"])
        features = to_numpy(model_input["edge_attr"])
        numbers = to_numpy(model_input["structure_atomic_numbers"])
        counts = to_numpy(model_input["orbital_counts"])
        shifts = np.rint(
            (features[:, 4:7] - features[:, 7:10])
            @ np.linalg.inv(lattice.reshape(3, 3))
        ).astype(int)
        blocks = {}
        for edge, (i, j) in enumerate(edges.T):
            block = np.zeros((counts[i], counts[j]), dtype=prediction.dtype)
            for column, entries in enumerate(orbital):
                for pair, (orbital_i, orbital_j) in entries.items():
                    number_i, number_j = map(int, pair.split())
                    if numbers[i] == number_i and numbers[j] == number_j:
                        block[orbital_i, orbital_j] = prediction[edge, column]
            key = json.dumps(
                [*(int(value) for value in shifts[edge]), int(i) + 1, int(j) + 1]
            )
            blocks[key] = block
        return blocks

    def save_to_cache(self, cache_path: str, data: Any):
        os.makedirs(osp.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as stream:
            pickle.dump(data, stream)

    def load_from_cache(self, cache_path: str):
        with open(cache_path, "rb") as stream:
            return pickle.load(stream)

    def __getitem__(self, index: int):
        return self.load_from_cache(self.graphs[self.sample_ids[index]])

    def __len__(self):
        return len(self.sample_ids)
