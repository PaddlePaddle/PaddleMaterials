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

"""Restore model output channels to the original local-basis matrix blocks."""

import json

import numpy as np


def restore_hamiltonian(prediction, model_input, orbital):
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
        (features[:, 4:7] - features[:, 7:10]) @ np.linalg.inv(lattice.reshape(3, 3))
    ).astype(int)
    if prediction.shape[1] != len(orbital):
        raise ValueError("Target orbitals must match the checkpoint's output channels.")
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
