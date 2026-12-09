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
from copy import deepcopy

import numpy as np
from pymatgen.core.structure import Structure

from ppmat.datasets.build_structure import BuildStructure
from ppmat.datasets.collate_fn import DeepHCollator
from ppmat.datasets.hamiltonian_dataset import HamiltonianDataset
from ppmat.models import build_graph_converter
from ppmat.models.deeph.utils import restore_hamiltonian
from ppmat.predictor.base import BasePredictor


class HamiltonianPredictor(BasePredictor):
    """Predict local-basis Hamiltonians from processed data or crystal structures.

    Processed data retains supplied DFT local frames. Structure-only prediction
    builds radius edges and frames from geometry using the configured converter.
    Basis sizes come from orbital_types.dat or explicit per-site orbital counts;
    neither is inferred silently from an arbitrary crystal file.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.model_name is not None or self.config_path is not None:
            self.load_inference_model(interface_type="deeph_dft")

    def _data_config(self, build_graph_cfg=None, hamiltonian_cfg=None):
        graph_cfg = build_graph_cfg or getattr(self, "build_graph_cfg", None)
        if graph_cfg is None:
            raise ValueError("Configure the Hamiltonian graph converter.")
        return graph_cfg, hamiltonian_cfg if hamiltonian_cfg is not None else getattr(
            self, "hamiltonian_cfg", {}
        )

    def load_inference_model(self, interface_type="deeph_dft"):
        super().load_inference_model(interface_type=interface_type)
        cfg = self.config["Dataset"]["train"]["dataset"]["__init_params__"]
        self.build_graph_cfg = deepcopy(cfg["build_graph_cfg"])
        params = self.build_graph_cfg["__init_params__"]
        # The currently hosted checkpoint predates the dataset/graph split.
        # Normalize its metadata at the loading boundary; weights are unchanged.
        legacy_species = params.pop("species", cfg.get("species"))
        legacy_orbital = params.pop("orbital", None)
        params.pop("interface", None)
        self.hamiltonian_cfg = cfg.get(
            "hamiltonian_cfg", {"orbital": legacy_orbital} if legacy_orbital else {}
        )
        if self.model.species is None:
            if legacy_species is None:
                raise ValueError("Configure the checkpoint's species embedding order.")
            self.model.species = list(legacy_species)

    def modify_model_config(self, interface_type, model_config):
        if interface_type == "deeph_dft":
            return model_config
        return super().modify_model_config(interface_type, model_config)

    def predict_hamiltonian(
        self,
        processed_dir,
        output_path,
        hamiltonian_cfg=None,
        build_graph_cfg=None,
        build_structure_cfg=None,
    ):
        """Predict one structure without loading Hamiltonian labels."""
        output_path = osp.abspath(output_path)
        build_graph_cfg, hamiltonian_cfg = self._data_config(
            build_graph_cfg, hamiltonian_cfg
        )
        dataset = HamiltonianDataset(
            path=processed_dir,
            build_graph_cfg=build_graph_cfg,
            build_structure_cfg=build_structure_cfg,
            hamiltonian_cfg=hamiltonian_cfg,
            include_hamiltonian=False,
            cache_path=osp.join(osp.dirname(output_path), "graph_cache"),
        )
        if len(dataset) != 1:
            raise ValueError("Hamiltonian export expects a single processed structure.")
        batch = DeepHCollator()([dataset[0]])
        prediction = self._run_model(batch)[self.model.target_name]
        blocks = restore_hamiltonian(prediction, batch, dataset.orbital)
        os.makedirs(osp.dirname(output_path), exist_ok=True)
        np.savez(output_path, **blocks)
        return output_path

    def from_structures(
        self, structures, orbital_counts, hamiltonian_cfg=None, build_graph_cfg=None
    ):
        """Predict from pymatgen structures with explicit local-basis sizes.

        Returns one dictionary of periodic Hamiltonian blocks per structure.
        For overlap-derived graphs, use predict_hamiltonian with processed data.
        """
        structures = (
            [structures] if isinstance(structures, Structure) else list(structures)
        )
        counts = (
            [orbital_counts]
            if len(structures) == 1 and np.asarray(orbital_counts).ndim == 1
            else orbital_counts
        )
        if len(counts) != len(structures):
            raise ValueError("Supply orbital counts for each structure.")
        graph_cfg, hamiltonian_cfg = self._data_config(build_graph_cfg, hamiltonian_cfg)
        converter = build_graph_converter(graph_cfg)
        # Reuse dataset assembly and basis/target conventions without file I/O.
        results = []
        for structure, basis in zip(structures, counts):
            basis = np.asarray(basis, dtype=np.int64)
            if basis.shape != (len(structure),) or np.any(basis <= 0):
                raise ValueError("Supply a positive orbital count for every atom.")
            orbital = hamiltonian_cfg.get("orbital")
            if orbital is None:
                from pymatgen.io.ase import AseAtomsAdaptor

                orbital = HamiltonianDataset.build_orbital_mapping(
                    [
                        {
                            "structure": AseAtomsAdaptor.get_atoms(structure),
                            "orbital_counts": basis,
                        }
                    ]
                )
            graph = converter(structure)
            sample = HamiltonianDataset.assemble_input(graph, structure, "", basis)
            batch = DeepHCollator()([sample])
            prediction = self._run_model(batch)[self.model.target_name]
            results.append(restore_hamiltonian(prediction, batch, orbital))
        return results

    def from_cif_file(self, cif_file_path, orbital_counts, **kwargs):
        """Read one CIF without changing its basis, then predict its Hamiltonian."""
        structure = BuildStructure(
            format="cif_file", primitive=False, niggli=False, canocial=False
        )(cif_file_path)
        return self.from_structures(structure, orbital_counts, **kwargs)
