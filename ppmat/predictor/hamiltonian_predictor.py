# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

"""Single-structure Hamiltonian prediction using the common predictor runtime."""

from copy import deepcopy

from pymatgen.core.structure import Structure

from ppmat.datasets.build_structure import BuildStructure
from ppmat.models import build_graph_converter
from ppmat.predictor.base import BasePredictor
from ppmat.utils.hamiltonian import basis_by_species
from ppmat.utils.hamiltonian import build_orbital_mapping
from ppmat.utils.hamiltonian import read_structure
from ppmat.utils.hamiltonian import restore_hamiltonian
from ppmat.utils.hamiltonian import write_blocks


class HamiltonianPredictor(BasePredictor):
    """Predict periodic matrix blocks from one structure with explicit basis sizes.

    Model loading, execution and graph-converter initialization follow
    BasePredictor. Runtime parameters come from Predict in the model YAML.
    """

    def __init__(
        self,
        model_name=None,
        weights_name=None,
        config_path=None,
        checkpoint_path=None,
        work_dir=None,
        device=None,
        config_overrides=None,
    ):
        super().__init__(
            model_name=model_name,
            weights_name=weights_name,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            work_dir=work_dir,
            device=device,
            config_overrides=config_overrides,
        )
        if model_name is not None or config_path is not None:
            self.load_inference_model()

    def load_inference_model(self, interface_type=None):
        if getattr(self, "model", None) is not None:
            return
        super().load_inference_model(interface_type=interface_type)
        self.hamiltonian_cfg = self.predict_config.get("hamiltonian_cfg", {})
        # The published package predates Predict.graph_converter. Adapt its
        # metadata once at the loading boundary, retaining the hosted weights.
        legacy = (
            self.config.get("Dataset", {})
            .get("train", {})
            .get("dataset", {})
            .get("__init_params__", {})
        )
        if self.graph_converter_fn is None:
            graph_cfg = deepcopy(legacy.get("build_graph_cfg"))
            if graph_cfg is None:
                raise ValueError("Configure Predict.graph_converter.")
            params = graph_cfg["__init_params__"]
            legacy_species = params.pop("species", legacy.get("species"))
            orbital = params.pop("orbital", None)
            params.pop("interface", None)
            if self.model.species is None and legacy_species is not None:
                self.model.species = list(legacy_species)
            if not self.hamiltonian_cfg:
                self.hamiltonian_cfg = legacy.get(
                    "hamiltonian_cfg", {"orbital": orbital}
                )
            self.graph_converter_fn = build_graph_converter(graph_cfg)
        if self.model.species is None:
            species = legacy.get("species") or (
                legacy.get("build_graph_cfg", {})
                .get("__init_params__", {})
                .get("species")
            )
            if species is None:
                raise ValueError("Configure the checkpoint's species embedding order.")
            self.model.species = list(species)

    def _predict_blocks(self, graph, atomic_numbers, orbital_counts):
        basis = basis_by_species(
            atomic_numbers, orbital_counts, self.hamiltonian_cfg.get("basis_counts")
        )
        orbital = self.hamiltonian_cfg.get("orbital") or build_orbital_mapping(basis)
        prediction = self._run_model(graph)[self.model.target_name]
        return restore_hamiltonian(
            prediction,
            atomic_numbers,
            graph.edges,
            graph.edge_feat["pbc_offset"],
            orbital_counts,
            orbital,
        )

    def predict_hamiltonian(self, processed_dir, output_path):
        """Read one processed structure and export predictions without labels."""
        raw = read_structure(processed_dir)
        structure = BuildStructure(
            format="ase_atoms", primitive=False, niggli=False, canocial=False
        )(raw["structure"])
        graph = self.graph_converter_fn(structure, raw["local_rotations"])
        blocks = self._predict_blocks(
            graph, structure.atomic_numbers, raw["orbital_counts"]
        )
        write_blocks(output_path, blocks)
        return str(output_path)

    def from_structures(self, structure, orbital_counts):
        """Predict one pymatgen Structure; basis sizes are specified per atom."""
        if not isinstance(structure, Structure):
            raise TypeError("Supply a single pymatgen Structure.")
        basis_by_species(structure.atomic_numbers, orbital_counts)
        graph = self.graph_converter(structure)
        return self._predict_blocks(graph, structure.atomic_numbers, orbital_counts)

    def from_cif_file(self, cif_file_path, orbital_counts):
        """Read a CIF without changing its basis and predict one Hamiltonian."""
        structure = BuildStructure(
            format="cif_file", primitive=False, niggli=False, canocial=False
        )(cif_file_path)
        return self.from_structures(structure, orbital_counts)
