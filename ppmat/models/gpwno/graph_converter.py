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


import numpy as np

from ppmat.models.common.graph_converter import RadiusGraphConverter


class GPWNOGraphConverter(RadiusGraphConverter):
    """Build GPWNO atom graphs, completing closed-cell boundary images for MP."""

    def __init__(self, pbc=False, **kwargs):
        kwargs.setdefault("cutoff", 3.0)
        kwargs.setdefault("max_num_neighbors", 32)
        kwargs.setdefault("inclusive_cutoff", True)
        kwargs.setdefault("include_distance", False)
        super().__init__(**kwargs)
        self.pbc = pbc

    def from_arrays(self, atomic_numbers, positions, node_features=None, *, cell=None):
        if self.pbc:
            if cell is None:
                raise ValueError("Periodic GPWNO graphs require a cell.")
            atomic_numbers, positions, sources = self._expand_boundary_atoms(
                atomic_numbers, positions, cell
            )
            if node_features is not None:
                node_features = {
                    key: np.asarray(value)[sources]
                    for key, value in node_features.items()
                }
        return super().from_arrays(atomic_numbers, positions, node_features, cell=cell)

    def get_radius_edges(self, positions):
        edge_index, distances, directions = super().get_radius_edges(positions)
        # Preserve the released GPWNO source/destination aggregation order.
        order = np.lexsort((edge_index[1], edge_index[0]))
        return edge_index[:, order], distances[order], directions[order]

    @staticmethod
    def _expand_boundary_atoms(atomic_numbers, positions, cell):
        """Complete MP lower-face images in training order, skipping existing images."""
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)
        positions = np.asarray(positions, dtype=np.float32)
        cell = np.asarray(cell, dtype=np.float32).reshape(3, 3)
        fractional = positions @ np.linalg.inv(cell)
        directions = np.asarray(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 1, 1],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=np.int64,
        )
        tolerance = 1e-6
        existing = {}
        for number, position in zip(atomic_numbers, fractional):
            existing.setdefault(int(number), []).append(position)
        sources, shifts = [], []
        for index, position in enumerate(fractional):
            key = int(atomic_numbers[index])
            for direction in directions:
                shifted = position + direction
                if direction.any():
                    if np.any(shifted > 1.0 + tolerance):
                        continue
                    if np.any(
                        np.all(
                            np.isclose(existing[key], shifted, atol=tolerance, rtol=0),
                            axis=1,
                        )
                    ):
                        continue
                    existing[key].append(shifted)
                sources.append(index)
                shifts.append(direction)
        sources = np.asarray(sources, dtype=np.int64)
        if len(sources) == len(positions):
            return atomic_numbers, positions, sources
        offsets = np.asarray(shifts, dtype=np.float32) @ cell
        return atomic_numbers[sources], positions[sources] + offsets, sources
