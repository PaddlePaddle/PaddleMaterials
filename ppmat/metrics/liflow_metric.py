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

"""Trajectory metrics for the LiFlow molecular dynamics integrator."""

from __future__ import annotations

import numpy as np

# Default LGPS reference sampling protocol used by the published alignment run.
RDF_REFERENCE_START = 500
RDF_REFERENCE_STRIDE = 100
MIN_RDF_REFERENCE_FRAMES = RDF_REFERENCE_START + 1


def calculate_msd(
    trajectory: np.ndarray,
    atom_mask: np.ndarray | None = None,
    final_only: bool = True,
) -> np.ndarray | float:
    """Mean squared displacement relative to the first frame."""

    trajectory = np.asarray(trajectory, dtype=np.float64)
    squared_displacements = np.sum((trajectory - trajectory[0]) ** 2, axis=-1)
    if atom_mask is not None:
        squared_displacements = squared_displacements[:, atom_mask]
    if final_only:
        return np.mean(squared_displacements[-1])
    return np.mean(squared_displacements, axis=-1)


def calculate_average_rdf(
    trajectory: np.ndarray,
    lattice: np.ndarray,
    rmax: float = 5.0,
    nbins: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Radial distribution function averaged over the trajectory frames."""

    from ase import Atoms
    from ase import neighborlist

    trajectory = np.asarray(trajectory, dtype=np.float64)
    lattice = np.asarray(lattice, dtype=np.float64)
    if trajectory.ndim != 3 or trajectory.shape[0] == 0:
        raise ValueError(
            "trajectory must have shape [num_frames, num_atoms, 3] with at least "
            "one frame."
        )
    num_atoms = trajectory.shape[1]
    volume = abs(np.linalg.det(lattice))
    bins = np.linspace(0, rmax, nbins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    shell_volume = 4 * np.pi * centers**2 * (bins[1] - bins[0])
    density = num_atoms / volume
    normalization = shell_volume * density * num_atoms

    frame_rdfs = []
    for positions in trajectory:
        atoms = Atoms(
            numbers=np.ones(num_atoms, dtype=np.int64),
            positions=positions,
            cell=lattice,
            pbc=True,
        )
        source, target, image = neighborlist.neighbor_list(
            "ijS", atoms, rmax, self_interaction=False
        )
        vectors = positions[target] - positions[source] + image @ lattice
        distances = np.linalg.norm(vectors, axis=-1)
        counts, _ = np.histogram(distances, bins=bins)
        frame_rdfs.append(counts / normalization)
    return centers, np.mean(frame_rdfs, axis=0)


def evaluate_trajectory(
    prediction: np.ndarray,
    reference: np.ndarray,
    atomic_numbers: np.ndarray,
    lattice: np.ndarray,
    rmax: float = 5.0,
    nbins: int = 50,
) -> dict:
    """Compare a generated trajectory with a reference trajectory.

    Li and framework displacements are reported separately because the target
    of the LiFlow benchmark is lithium transport.
    """

    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.ndim != 3 or prediction.shape[0] == 0:
        raise ValueError(
            "prediction trajectory must have shape [num_frames, num_atoms, 3] with "
            "at least one frame."
        )
    if reference.ndim != 3:
        raise ValueError(
            "reference trajectory must have shape [num_frames, num_atoms, 3]."
        )
    if reference.shape[0] < MIN_RDF_REFERENCE_FRAMES:
        raise ValueError(
            f"reference trajectory has {reference.shape[0]} frames, but the "
            f"default LGPS RDF protocol (reference[500::100]) requires at least "
            f"{MIN_RDF_REFERENCE_FRAMES} frames."
        )
    li_mask = atomic_numbers == 3
    frame_mask = ~li_mask

    msd_li = calculate_msd(prediction, li_mask)
    msd_li_reference = calculate_msd(reference, li_mask)
    msd_frame = calculate_msd(prediction, frame_mask)
    msd_frame_reference = calculate_msd(reference, frame_mask)
    trajectory_for_rdf = prediction[-1:] if prediction.shape[0] <= 5 else prediction[5:]
    reference_for_rdf = reference[RDF_REFERENCE_START::RDF_REFERENCE_STRIDE]
    _, rdf = calculate_average_rdf(trajectory_for_rdf, lattice, rmax=rmax, nbins=nbins)
    _, reference_rdf = calculate_average_rdf(
        reference_for_rdf, lattice, rmax=rmax, nbins=nbins
    )
    return {
        "msd_Li": float(msd_li),
        "msd_Li_ref": float(msd_li_reference),
        "msd_frame": float(msd_frame),
        "msd_frame_ref": float(msd_frame_reference),
        "rdf_mae": float(np.mean(np.abs(rdf - reference_rdf))),
        "final_step": int(prediction.shape[0] - 1),
    }
