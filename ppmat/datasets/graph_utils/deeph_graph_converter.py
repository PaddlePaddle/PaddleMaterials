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

"""Hamiltonian graph topology built from already parsed structures and frames."""

from __future__ import annotations

from itertools import product

import numpy as np
from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from ppmat.datasets.graph_utils.deeph_graph_utils import build_deeph_graph
from ppmat.datasets.graph_utils.deeph_graph_utils import periodic_image_ranges
from ppmat.models.common.graph_converter import FindPointsInSpheres


class DeepHGraphConverter:
    """Build topology only; datasets supply arrays and assemble model inputs."""

    def __init__(
        self,
        radius,
        max_num_nbr=0,
        default_dtype="float32",
        create_from_DFT=False,
        neighbor_cfg=None,
    ):
        self.radius = radius
        self.default_dtype = np.dtype(default_dtype).type
        self.create_from_DFT = create_from_DFT
        self.neighbor_converter = (
            None
            if create_from_DFT
            else FindPointsInSpheres(**(neighbor_cfg or {"cutoff": radius}))
        )
        if max_num_nbr > 0:
            raise NotImplementedError("Hamiltonian graphs expect max_num_nbr=0.")

    @staticmethod
    def _to_structure(structure):
        if isinstance(structure, Structure):
            return structure
        return AseAtomsAdaptor.get_structure(structure)

    def __call__(
        self,
        structure,
        local_rotations=None,
        converter_graph=None,
        only_periodic_images=False,
    ):
        structure = self._to_structure(structure)
        if only_periodic_images:
            ranges = periodic_image_ranges(
                np.asarray(structure.frac_coords),
                np.asarray(structure.lattice.matrix),
                self.radius,
            )
            return np.asarray(list(product(*ranges)), dtype=self.default_dtype)
        if local_rotations is None:
            raise ValueError("Pass parsed local rotation matrices from the dataset.")
        if converter_graph is None and self.neighbor_converter is not None:
            converter_graph = self.neighbor_converter(structure)
        return build_deeph_graph(
            np.asarray(structure.cart_coords, dtype=self.default_dtype),
            np.asarray(structure.atomic_numbers, dtype=np.int64),
            lattice=np.asarray(structure.lattice.matrix, dtype=self.default_dtype),
            default_dtype=self.default_dtype,
            local_rotation_dict=local_rotations,
            create_from_DFT=self.create_from_DFT,
            converter_graph=converter_graph,
        )
