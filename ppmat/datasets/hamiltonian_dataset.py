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

import hashlib
import os
import os.path as osp
import pickle
from typing import Any
from typing import Dict

import numpy as np
import paddle.distributed as dist
from paddle.io import Dataset

from ppmat.datasets.build_structure import BuildStructure
from ppmat.models import MODEL_REGISTRY
from ppmat.models import build_graph_converter
from ppmat.models.deeph.utils import graph_to_data
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.hamiltonian import basis_by_species
from ppmat.utils.hamiltonian import build_orbital_mapping
from ppmat.utils.hamiltonian import encode_hamiltonian
from ppmat.utils.hamiltonian import read_blocks
from ppmat.utils.hamiltonian import read_structure
from ppmat.utils.io import read_json
from ppmat.utils.misc import is_equal
from ppmat.utils.model_package import resolve_model_package_dir


class HamiltonianDataset(Dataset):
    """Periodic Hamiltonian samples in the DeepH processed-directory format.

    File parsing and label selection belong to the dataset. BuildStructure and
    the configured graph converter handle structures and topology; LCMP feature
    preparation uses the model's spherical-harmonic convention.

    Args:
        path: Directory containing sample folders with geometry and rc.npz.
        build_graph_cfg: Common graph-converter factory configuration.
        hamiltonian_cfg: ``basis_counts`` maps atomic numbers to basis sizes;
            values are checked against orbital_types.dat. ``orbital`` selects
            output channels; null uses all entries of the configured bases.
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
        self.sample_dirs = sorted(
            osp.abspath(root) for root, _, files in os.walk(path) if "rc.npz" in files
        )
        if nums is not None:
            if nums <= 0:
                raise ValueError("nums must be positive.")
            self.sample_dirs = self.sample_dirs[:nums]
        self.num_samples = len(self.sample_dirs)
        if not self.num_samples:
            raise ValueError(
                f"No Hamiltonian samples containing rc.npz found in {path}."
            )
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
            if split not in {"train", "val", "test"}:
                raise ValueError("split must be train, val or test.")
            if split_file is None:
                package = resolve_model_package_dir(
                    "deeph_graphene",
                    download.get_weights_path_from_url(
                        MODEL_REGISTRY["deeph_graphene"]
                    ),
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
                for index, folder in enumerate(self.sample_dirs)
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
            "sources": self.source_fingerprints(
                ("lat.dat", "element.dat", "site_positions.dat", "orbital_types.dat")
            ),
            "build_structure_cfg": self.build_structure_cfg,
        }
        graph_cfg = {
            "sources": self.source_fingerprints(("rc.npz",)),
            "structure": structure_cfg,
            "build_graph_cfg": self.build_graph_cfg,
        }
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
            "sources": self.source_fingerprints(("rh.npz",))
            if include_hamiltonian
            else None,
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
                for index, folder in enumerate(self.sample_dirs):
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

    def source_fingerprints(self, filenames):
        """Track file content, including same-size edits and moved sample folders."""
        sources = {}
        for folder in self.sample_dirs:
            for filename in filenames:
                path = osp.join(folder, filename)
                digest = hashlib.sha256()
                with open(path, "rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                sources[path] = digest.hexdigest()
        return sources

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
        sample = graph_to_data(graph)
        sample["structure_folder"] = self.sample_dirs[index]
        sample["orbital_counts"] = self.raw_data[index]["orbital_counts"]
        if self.include_hamiltonian:
            for key, value in self.load_from_cache(self.properties[index]).items():
                sample[key] = value
        return self.transforms(sample) if self.transforms is not None else sample

    def __len__(self):
        return len(self.sample_ids)
