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

from typing import Optional

import numpy as np
from p_tqdm import p_map


class BuildTrajectory:
    """Load one molecular-dynamics trajectory from an ``npz`` archive.

    A trajectory file stores ``name -> float32 [num_frames, num_atoms, 3]``
    positions. Atomic numbers and the cell may be stored next to the positions
    in the same archive, or supplied by the dataset's static lookup tables.

    Args:
        format (str): Trajectory storage format. Only ``"npz"`` is supported.
        num_cpus (Optional[int]): Number of processes used when a sequence of
            trajectories is built. Defaults to one process.
    """

    def __init__(self, format: str = "npz", num_cpus: Optional[int] = None):
        if format != "npz":
            raise ValueError(f"Unsupported trajectory format: {format}")
        self.format = format
        self.num_cpus = num_cpus if num_cpus is not None else 1

    @staticmethod
    def build_one(
        position_file: str,
        name: str,
        atomic_numbers: Optional[np.ndarray] = None,
        lattice: Optional[np.ndarray] = None,
        format: str = "npz",
    ) -> dict:
        if format != "npz":
            raise ValueError(f"Unsupported trajectory format: {format}")

        with np.load(position_file) as archive:
            if name in archive:
                positions = archive[name]
            elif "positions" in archive:
                positions = archive["positions"]
            else:
                positions = archive["R"]

            if atomic_numbers is None:
                key = "atomic_numbers" if "atomic_numbers" in archive else "z"
                atomic_numbers = archive[key]
            if lattice is None:
                lattice = archive["lattice"]

        return {
            "positions": np.asarray(positions, dtype=np.float32),
            "atomic_numbers": np.asarray(atomic_numbers, dtype=np.int64),
            "lattice": np.asarray(lattice, dtype=np.float32),
        }

    def __call__(
        self,
        position_files,
        names,
        atomic_numbers=None,
        lattices=None,
    ):
        atomic_numbers = (
            [None] * len(position_files) if atomic_numbers is None else atomic_numbers
        )
        lattices = [None] * len(position_files) if lattices is None else lattices

        if self.num_cpus == 1:
            return [
                BuildTrajectory.build_one(
                    position_file,
                    name,
                    atom_numbers,
                    cell,
                    self.format,
                )
                for position_file, name, atom_numbers, cell in zip(
                    position_files, names, atomic_numbers, lattices
                )
            ]
        return p_map(
            BuildTrajectory.build_one,
            position_files,
            names,
            atomic_numbers,
            lattices,
            [self.format] * len(position_files),
            num_cpus=self.num_cpus,
        )
