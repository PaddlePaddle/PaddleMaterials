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

import os
import os.path as osp
import pickle
from typing import Any
from typing import Dict

import numpy as np
import paddle.distributed as dist
from paddle.io import Dataset

from ppmat.datasets.build_structure import BuildStructure
from ppmat.models import build_graph_converter
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.hamiltonian import basis_by_species
from ppmat.utils.hamiltonian import build_orbital_mapping
from ppmat.utils.hamiltonian import encode_hamiltonian
from ppmat.utils.hamiltonian import read_blocks
from ppmat.utils.hamiltonian import read_structure
from ppmat.utils.io import read_json
from ppmat.utils.misc import is_equal


class HamiltonianDataset(Dataset):
    """Periodic Hamiltonian samples in the DeepH processed-directory format.

    File parsing and label selection belong to the dataset. BuildStructure and
    the configured graph converter handle structures and topology; LCMP feature
    preparation uses the model's spherical-harmonic convention.

    Args:
        path: Directory containing sample folders with geometry and rc.npz.
            If absent, the Graphene dataset is downloaded automatically.
        build_graph_cfg: Common graph-converter factory configuration.
        hamiltonian_cfg: ``basis_counts`` maps atomic numbers to basis sizes;
            values are checked against orbital_types.dat. ``orbital`` selects
            output channels; null uses all entries of the configured bases.
        build_structure_cfg: BuildStructure configuration; preserve coordinates.
        cache_path: Directory for per-sample graph caches.
        overwrite: Rebuild caches even when their configuration matches.
        split: Optional train, val or test partition.
        split_file: Partition JSON, relative to the dataset root or absolute.
        include_hamiltonian: Read rh.npz labels; disable for inference.
    """

    name = "graphene"
    url = "https://github.com/Belugaaaa/PaddleMaterials/releases/download/deeph-graphene-v1.0.0/deeph_graphene_dataset.zip"
    md5 = "0f8a77098cb9334214c6111f967e9afb"

    def __init__(
        self,
        path: str,
        build_graph_cfg: Dict,
        hamiltonian_cfg: Dict | None = None,
        build_structure_cfg: Dict | None = None,
        cache_path: str | None = None,
        overwrite: bool = False,
        split: str | None = None,
        split_file: str | None = None,
        include_hamiltonian: bool = True,
        transforms=None,
    ):
        super().__init__()
        if not osp.exists(path):
            logger.message("The dataset is not found. Will download it now.")
            root_path = download.get_datasets_path_from_url(self.url, self.md5)
            path = osp.join(osp.dirname(root_path), self.name, "processed")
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
        self.sample_dirs = sorted(
            osp.abspath(root) for root, _, files in os.walk(path) if "rc.npz" in files
        )
        self.num_samples = len(self.sample_dirs)
        logger.info(f"Load {self.num_samples} samples from {path}")
        # Match the suite's read/build/cache flow; raw geometry never includes labels.
        self.raw_data = [self.read_data(folder) for folder in self.sample_dirs]
        basis_counts = self.hamiltonian_cfg.get("basis_counts", {})
        for raw in self.raw_data:
            basis_counts = basis_by_species(
                raw["structure"].numbers, raw["orbital_counts"], basis_counts
            )
        if self.orbital is None:
            self.orbital = build_orbital_mapping(basis_counts)
        self.hamiltonian_cfg["orbital"] = self.orbital
        self.sample_ids = list(range(self.num_samples))
        if split is not None:
            if not osp.isabs(split_file):
                split_file = osp.join(osp.dirname(path), split_file)
            split_data = read_json(os.fspath(split_file))
            folder_ids = {
                osp.relpath(folder, path): index
                for index, folder in enumerate(self.sample_dirs)
            }
            self.sample_ids = [folder_ids[str(entry)] for entry in split_data[split]]
        self.cache_path = cache_path or path.rstrip(os.sep) + "_cache"
        logger.info(f"Cache path: {self.cache_path}")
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
        cache_configs = {
            "build_structure_cfg": self.build_structure_cfg,
            "build_graph_cfg": self.build_graph_cfg,
            "hamiltonian_cfg": self.hamiltonian_cfg,
        }
        cache_files = self.structures + self.graphs
        if include_hamiltonian:
            cache_files += self.properties
        cache_exists = all(osp.isfile(item) for item in cache_files)
        if cache_exists and not overwrite:
            logger.warning(
                "Cache enabled. If raw data changes, set overwrite=True to rebuild."
            )
            # Follow the existing dataset build-config comparison and logging flow.
            for name, config in cache_configs.items():
                try:
                    cached = self.load_from_cache(
                        osp.join(self.cache_path, name + ".pkl")
                    )
                    if not is_equal(cached, config):
                        logger.warning(f"{name} differs from cache. Will rebuild.")
                        overwrite = True
                        break
                    logger.info(f"Reuse cached {name}.")
                except Exception as error:
                    logger.warning(error)
                    logger.warning(f"Failed to load cached {name}. Will rebuild.")
                    overwrite = True
                    break
        if overwrite or not cache_exists:
            if dist.get_rank() == 0:
                builder = BuildStructure(**self.build_structure_cfg)
                structures = builder([raw["structure"] for raw in self.raw_data])
                for filename, structure in zip(self.structures, structures):
                    self.save_to_cache(filename, structure)
                converter = build_graph_converter(build_graph_cfg)
                for index, raw in enumerate(self.raw_data):
                    structure = self.load_from_cache(self.structures[index])
                    graph = converter(structure, raw["local_rotations"])
                    self.save_to_cache(self.graphs[index], graph)
                logger.info(
                    f"Cached {self.num_samples} Hamiltonian graphs and LCMP features"
                )
                if include_hamiltonian:
                    for index, folder in enumerate(self.sample_dirs):
                        labels = self.read_property_data(
                            folder,
                            self.load_from_cache(self.graphs[index]),
                            self.load_from_cache(self.structures[index]),
                        )
                        self.save_to_cache(self.properties[index], labels)
                else:
                    # Label caches must not outlive graphs rebuilt for inference.
                    for filename in self.properties:
                        if osp.isfile(filename):
                            os.remove(filename)
                for name, config in cache_configs.items():
                    self.save_to_cache(osp.join(self.cache_path, name + ".pkl"), config)
        if dist.is_initialized():
            dist.barrier()

    def read_data(self, folder):
        """Read geometry, orbital metadata and local frames, without labels."""
        return read_structure(folder, self.default_dtype)

    def read_property_data(self, folder, graph, structure):
        """Read rh.npz supervision and select the configured orbital entries."""
        return encode_hamiltonian(
            read_blocks(osp.join(folder, "rh.npz"), self.default_dtype),
            structure.atomic_numbers,
            graph.edges,
            graph.edge_feat["pbc_offset"],
            self.orbital,
            self.default_dtype,
        )

    def save_to_cache(self, cache_path: str, data: Any):
        os.makedirs(osp.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as stream:
            pickle.dump(data, stream)

    def load_from_cache(self, cache_path: str):
        with open(cache_path, "rb") as stream:
            return pickle.load(stream)

    def __getitem__(self, index: int):
        index = self.sample_ids[index]
        graph = self.load_from_cache(self.graphs[index])
        sample = {
            "graph": graph,
            "structure_folder": self.sample_dirs[index],
            "orbital_counts": self.raw_data[index]["orbital_counts"],
        }
        if self.include_hamiltonian:
            for key, value in self.load_from_cache(self.properties[index]).items():
                sample[key] = value
        return self.transforms(sample) if self.transforms is not None else sample

    def __len__(self):
        return len(self.sample_ids)
