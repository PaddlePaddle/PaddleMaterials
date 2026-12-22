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

"""Model-independent local-basis Hamiltonian blocks.

Internal keys are (Rx, Ry, Rz, atom_i, atom_j) tuples with zero-based atom
indices. NPZ files use JSON keys with one-based indices, as in DeepH/OpenMX.
"""

import json
from pathlib import Path

import numpy as np
from ase import Atoms

from ppmat.utils.io import open_text


def block_keys(atom_pairs, cell_shifts):
    """Return periodic block identifiers from atom pairs and lattice shifts."""
    pairs = np.asarray(atom_pairs, dtype=np.int64).reshape(-1, 2)
    shifts = np.asarray(cell_shifts).reshape(-1, 3)
    if len(pairs) != len(shifts) or not np.allclose(shifts, np.rint(shifts)):
        raise ValueError("Supply one integer lattice translation per atom pair.")
    return [
        (*map(int, shift), int(i), int(j))
        for shift, (i, j) in zip(np.rint(shifts).astype(np.int64), pairs)
    ]


def read_blocks(path, dtype=None):
    """Read NPZ matrices, translating JSON keys only at the file boundary."""
    blocks = {}
    with np.load(path) as archive:
        for name in archive.files:
            rx, ry, rz, i, j = json.loads(name)
            key = (rx, ry, rz, i - 1, j - 1)
            if key in blocks:
                raise ValueError(f"Duplicate periodic matrix block: {key}")
            blocks[key] = np.asarray(archive[name], dtype=dtype)
    return blocks


def write_blocks(path, blocks):
    """Write periodic blocks using one-based JSON atom indices."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **{
            json.dumps([rx, ry, rz, i + 1, j + 1]): value
            for (rx, ry, rz, i, j), value in blocks.items()
        },
    )


def read_structure(folder, dtype="float32"):
    """Read processed geometry, local basis sizes and DFT local frames."""
    folder = Path(folder)
    with open_text(folder / "lat.dat") as stream:
        lattice = np.loadtxt(stream).T
    with open_text(folder / "element.dat") as stream:
        numbers = np.loadtxt(stream, dtype=np.int64).reshape(-1)
    with open_text(folder / "site_positions.dat") as stream:
        positions = np.loadtxt(stream).reshape(3, -1).T
    with open_text(folder / "orbital_types.dat") as stream:
        orbital_counts = np.asarray(
            [
                sum(2 * int(degree) + 1 for degree in line.split())
                for line in stream
                if line.strip()
            ],
            dtype=np.int64,
        )
    if len(orbital_counts) != len(numbers) or np.any(orbital_counts <= 0):
        raise ValueError("Supply a positive orbital count for every atom.")
    return {
        "structure": Atoms(
            numbers=numbers, positions=positions, cell=lattice, pbc=True
        ),
        "orbital_counts": orbital_counts,
        "local_rotations": read_blocks(folder / "rc.npz", dtype),
    }


def basis_by_species(atomic_numbers, orbital_counts, basis_counts=None):
    """Validate per-atom basis metadata against optional per-species dimensions."""
    counts = {int(number): int(count) for number, count in (basis_counts or {}).items()}
    numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    orbitals = np.asarray(orbital_counts, dtype=np.int64).reshape(-1)
    if len(numbers) != len(orbitals) or np.any(orbitals <= 0):
        raise ValueError("Supply a positive orbital count for every atom.")
    for number, count in zip(numbers, orbitals):
        number, count = int(number), int(count)
        if number in counts and counts[number] != count:
            raise ValueError(f"Inconsistent basis size for atomic number {number}.")
        counts[number] = count
    return counts


def build_orbital_mapping(basis_counts):
    """Build row-major output channels, masking pairs with smaller bases."""
    counts = {int(number): int(count) for number, count in basis_counts.items()}
    if not counts or min(counts.values()) < 1:
        raise ValueError("Positive per-species basis sizes are required.")
    maximum = max(counts.values())
    return [
        {
            f"{a} {b}": [i, j]
            for a, na in sorted(counts.items())
            for b, nb in sorted(counts.items())
            if i < na and j < nb
        }
        for i in range(maximum)
        for j in range(maximum)
    ]


def encode_hamiltonian(
    blocks, atomic_numbers, atom_pairs, cell_shifts, orbital, dtype="float32"
):
    """Select orbital entries for each atom pair, returning labels and masks."""
    pairs = np.asarray(atom_pairs, dtype=np.int64).reshape(-1, 2)
    keys = block_keys(pairs, cell_shifts)
    if set(keys) - blocks.keys():
        raise ValueError("Graph contains edges without Hamiltonian labels.")
    numbers_i, numbers_j = np.asarray(atomic_numbers)[pairs.T]
    labels = np.zeros((len(pairs), len(orbital)), dtype=dtype)
    mask = np.zeros(labels.shape, dtype=bool)
    for column, entries in enumerate(orbital):
        for species, (row, col) in entries.items():
            a, b = map(int, species.split())
            selected = np.flatnonzero((numbers_i == a) & (numbers_j == b))
            labels[selected, column] = [
                blocks[keys[index]][row, col] for index in selected
            ]
            mask[selected, column] = True
    return {"label": labels, "mask": mask}


def restore_hamiltonian(
    prediction, atomic_numbers, atom_pairs, cell_shifts, orbital_counts, orbital
):
    """Invert orbital selection using physical atom indices and basis dimensions."""
    prediction = np.asarray(prediction)
    pairs = np.asarray(atom_pairs, dtype=np.int64).reshape(-1, 2)
    numbers = np.asarray(atomic_numbers)
    counts = np.asarray(orbital_counts, dtype=np.int64)
    if prediction.shape != (len(pairs), len(orbital)):
        raise ValueError("Target orbitals must match the checkpoint's output channels.")
    blocks = {}
    for edge, (key, (i, j)) in enumerate(zip(block_keys(pairs, cell_shifts), pairs)):
        block = np.zeros((counts[i], counts[j]), dtype=prediction.dtype)
        for column, entries in enumerate(orbital):
            pair = f"{numbers[i]} {numbers[j]}"
            if pair in entries:
                row, col = entries[pair]
                block[row, col] = prediction[edge, column]
        blocks[key] = block
    return blocks
