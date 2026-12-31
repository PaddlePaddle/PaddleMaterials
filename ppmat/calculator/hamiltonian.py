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

"""Nonorthogonal local-orbital band calculations using SciPy's dense solver."""

from pathlib import Path

import numpy as np
from ase import units
from scipy import linalg

from ppmat.utils.hamiltonian import read_blocks
from ppmat.utils.hamiltonian import read_structure


def calculate_bands(
    hamiltonians, overlaps, orbital_counts, kpoints, overlap_threshold=5e-4
):
    """Solve H(k)c = E S(k)c for non-spin-polarized periodic NPZ blocks.

    Keys use the common zero-based atom indexing. Hamiltonians are in eV,
    overlaps are dimensionless, and kpoints are fractional reciprocal coordinates.
    The Fourier convention is exp(2 pi i k.R), as in DeepH dense_calc.py.
    Near-null overlap modes are projected out before the generalized solve;
    no identity overlaps or artificial eigenvalues are substituted.

    Returns eigenvalues [kpoint, band] and the retained overlap ranks. If ranks
    differ, only the lowest min(rank) bands are returned for every kpoint.
    """
    counts = np.asarray(orbital_counts, dtype=np.int64)
    points = np.asarray(kpoints, dtype=np.float64)
    if counts.ndim != 1 or not counts.size or np.any(counts <= 0):
        raise ValueError("Supply positive per-atom orbital counts.")
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("kpoints must have nonempty shape [N, 3].")
    if not np.isfinite(points).all():
        raise ValueError("kpoints must be finite.")
    if not np.isfinite(overlap_threshold) or overlap_threshold < 0:
        raise ValueError("overlap_threshold must be finite and nonnegative.")
    if not hamiltonians or hamiltonians.keys() != overlaps.keys():
        raise ValueError("Hamiltonian and overlap blocks must have identical keys.")
    offsets = np.concatenate(([0], np.cumsum(counts)))
    size = int(offsets[-1])
    matrices = {}
    for key, hamiltonian in hamiltonians.items():
        rx, ry, rz, atom_i, atom_j = key
        if not (0 <= atom_i < len(counts) and 0 <= atom_j < len(counts)):
            raise ValueError(f"Atom index outside orbital metadata: {key}")
        shift = np.asarray([rx, ry, rz])
        if not np.isfinite(shift).all() or not np.equal(shift, np.rint(shift)).all():
            raise ValueError(f"Lattice translations must be integers: {key}")
        overlap = overlaps[key]
        expected = (counts[atom_i], counts[atom_j])
        if hamiltonian.shape != expected or overlap.shape != expected:
            raise ValueError(f"Block {key} must have non-spinful shape {expected}.")
        if not np.isfinite(hamiltonian).all() or not np.isfinite(overlap).all():
            raise ValueError(f"Nonfinite Hamiltonian or overlap block: {key}")
        translation = (rx, ry, rz)
        if translation not in matrices:
            matrices[translation] = (
                np.zeros((size, size), dtype=np.complex128),
                np.zeros((size, size), dtype=np.complex128),
            )
        rows = slice(offsets[atom_i], offsets[atom_i + 1])
        columns = slice(offsets[atom_j], offsets[atom_j + 1])
        matrices[translation][0][rows, columns] = hamiltonian
        matrices[translation][1][rows, columns] = overlap

    eigenvalues = []
    ranks = []
    for point in points:
        h_k = np.zeros((size, size), dtype=np.complex128)
        s_k = np.zeros_like(h_k)
        for translation, (h_r, s_r) in matrices.items():
            phase = np.exp(2j * np.pi * np.dot(point, translation))
            h_k += h_r * phase
            s_k += s_r * phase
        h_k = (h_k + h_k.conj().T) / 2
        s_k = (s_k + s_k.conj().T) / 2
        s_values, s_vectors = linalg.eigh(s_k)
        if s_values[0] < -max(overlap_threshold, 1e-10):
            raise ValueError(f"Overlap is indefinite at k={point.tolist()}.")
        keep = s_values > overlap_threshold
        if not np.any(keep):
            raise ValueError(f"No positive overlap modes at k={point.tolist()}.")
        if not np.all(keep):
            projection = s_vectors[:, keep]
            h_k = projection.conj().T @ h_k @ projection
            s_k = np.diag(s_values[keep])
        values = linalg.eigvalsh(h_k, s_k)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite band eigenvalues at k={point.tolist()}.")
        eigenvalues.append(values)
        ranks.append(len(values))
    bands = min(ranks)
    return np.stack([values[:bands] for values in eigenvalues]), np.asarray(ranks)


def save_band_structure(
    processed_dir,
    hamiltonian_path,
    output_dir,
    k_data,
    fermi_level=0.0,
    overlap_threshold=5e-4,
):
    """Export bands.npz (eV) and openmx.Band (Hartree, reciprocal Bohr).

    k_data uses DeepH/OpenMX segment strings: ``N kx ky kz kx ky kz A B``.
    A/B are endpoint labels. fermi_level is supplied in eV; eigenvalues remain
    absolute and the reference energy is stored separately in both formats.
    """
    if not k_data or not np.isfinite(fermi_level):
        raise ValueError("Supply k_data segments and a finite Fermi level in eV.")
    segments = [str(line).split() for line in k_data]
    points = []
    for segment in segments:
        if len(segment) != 9 or int(segment[0]) < 2:
            raise ValueError("Use k_data segments 'N kx ky kz kx ky kz A B', N>=2.")
        endpoints = np.asarray(segment[1:7], dtype=np.float64).reshape(2, 3)
        points.append(np.linspace(*endpoints, int(segment[0])))
    kpoints = np.concatenate(points)
    processed_dir = Path(processed_dir)
    overlap_path = processed_dir / "overlaps.npz"
    if not overlap_path.is_file():
        raise FileNotFoundError(
            f"Band calculations need {overlap_path}. Run overlap-output OpenMX "
            "or supply matching real overlaps; Hamiltonian-only data is insufficient."
        )
    raw = read_structure(processed_dir)
    eigenvalues, ranks = calculate_bands(
        read_blocks(hamiltonian_path),
        read_blocks(overlap_path),
        raw["orbital_counts"],
        kpoints,
        overlap_threshold,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "bands.npz",
        kpoints=kpoints,
        eigenvalues=eigenvalues,
        fermi_level=fermi_level,
        retained_ranks=ranks,
        energy_unit="eV",
        k_data=np.asarray(k_data),
    )
    reciprocal = 2 * np.pi * np.linalg.inv(raw["structure"].cell.array).T
    bands = eigenvalues.shape[1]
    with (output_dir / "openmx.Band").open("w") as stream:
        stream.write(f"{bands} 0 {fermi_level / units.Hartree:.16g}\n")
        stream.write(" ".join(map(str, (reciprocal * units.Bohr).ravel())) + "\n")
        stream.write(f"{len(segments)}\n")
        for line in segments:
            stream.write(" ".join(line) + "\n")
        for point, values in zip(kpoints, eigenvalues):
            stream.write(f"{bands} " + " ".join(map(str, point)) + "\n")
            stream.write(" ".join(map(str, values / units.Hartree)) + "\n")
    return str(output_dir / "bands.npz")
