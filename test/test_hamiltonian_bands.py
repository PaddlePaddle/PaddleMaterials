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

"""Analytical nonorthogonal tight-binding checks for band postprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase import units

from ppmat.calculator.hamiltonian import calculate_bands
from ppmat.calculator.hamiltonian import save_band_structure
from ppmat.utils.hamiltonian import write_blocks


class TestHamiltonianBands(unittest.TestCase):
    def test_periodic_complex_hopping_with_nonorthogonal_basis(self):
        # H(k)=2-0.8*sin(2*pi*kx), S(k)=2; fixes the Fourier sign and units.
        hamiltonians = {
            (0, 0, 0, 0, 0): np.array([[2.0]]),
            (1, 0, 0, 0, 0): np.array([[0.4j]]),
            (-1, 0, 0, 0, 0): np.array([[-0.4j]]),
        }
        overlaps = {key: np.zeros((1, 1)) for key in hamiltonians}
        overlaps[(0, 0, 0, 0, 0)][:] = 2
        points = [[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0], [0.75, 0, 0]]
        values, ranks = calculate_bands(hamiltonians, overlaps, [1], points)
        np.testing.assert_allclose(values[:, 0], [1, 0.6, 1, 1.4], atol=1e-12)
        np.testing.assert_array_equal(ranks, [1, 1, 1, 1])

    def test_atom_blocks_with_different_orbital_counts(self):
        hamiltonians = {
            (0, 0, 0, 0, 0): np.array([[2.0]]),
            (0, 0, 0, 0, 1): np.array([[0.0, 0.0]]),
            (0, 0, 0, 1, 0): np.array([[0.0], [0.0]]),
            (0, 0, 0, 1, 1): np.diag([6.0, 12.0]),
        }
        overlaps = {key: np.zeros_like(value) for key, value in hamiltonians.items()}
        overlaps[(0, 0, 0, 0, 0)][:] = 2
        overlaps[(0, 0, 0, 1, 1)][:] = np.diag([3.0, 4.0])
        values, _ = calculate_bands(hamiltonians, overlaps, [1, 2], [[0, 0, 0]])
        np.testing.assert_allclose(values, [[1, 2, 3]], atol=1e-12)

    def test_overlap_projection_and_invalid_inputs(self):
        key = (0, 0, 0, 0, 0)
        hamiltonians = {key: np.diag([4.0, 9.0])}
        points = [[0, 0, 0]]
        values, ranks = calculate_bands(
            hamiltonians, {key: np.diag([2.0, 1e-6])}, [2], points
        )
        np.testing.assert_allclose(values, [[2.0]], atol=1e-12)
        np.testing.assert_array_equal(ranks, [1])
        for overlap in [np.diag([-1.0, 1.0]), np.zeros((2, 2))]:
            with self.assertRaisesRegex(ValueError, "Overlap|overlap"):
                calculate_bands(hamiltonians, {key: overlap}, [2], points)
        with self.assertRaisesRegex(ValueError, "identical keys"):
            calculate_bands(hamiltonians, {}, [2], points)
        with self.assertRaisesRegex(ValueError, "non-spinful shape"):
            calculate_bands(hamiltonians, {key: np.eye(2)}, [1], points)
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_bands(hamiltonians, {key: np.eye(2)}, [2], [[np.nan, 0, 0]])

    def test_k_dependent_overlap_rank_uses_common_bands(self):
        hamiltonians = {
            (0, 0, 0, 0, 0): np.diag([2.0, 1.0]),
            (1, 0, 0, 0, 0): np.zeros((2, 2)),
            (-1, 0, 0, 0, 0): np.zeros((2, 2)),
        }
        overlaps = {
            (0, 0, 0, 0, 0): np.diag([1.0, 1.0]),
            (1, 0, 0, 0, 0): np.diag([0.0, 0.5]),
            (-1, 0, 0, 0, 0): np.diag([0.0, 0.5]),
        }
        values, ranks = calculate_bands(
            hamiltonians, overlaps, [2], [[0, 0, 0], [0.5, 0, 0]]
        )
        np.testing.assert_array_equal(ranks, [2, 1])
        np.testing.assert_allclose(values, [[0.5], [2.0]], atol=1e-12)

    def test_band_export_units_and_reciprocal_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
            np.savetxt(root / "lat.dat", cell.T)
            np.savetxt(root / "site_positions.dat", np.zeros((3, 1)))
            (root / "element.dat").write_text("1\n")
            (root / "orbital_types.dat").write_text("0\n")
            key = (0, 0, 0, 0, 0)
            write_blocks(root / "rc.npz", {key: np.eye(3)})
            write_blocks(root / "rh_pred.npz", {key: np.array([[4.0]])})
            write_blocks(root / "overlaps.npz", {key: np.array([[2.0]])})
            output = root / "bands"
            path = save_band_structure(
                root,
                root / "rh_pred.npz",
                output,
                ["3 0 0 0 0.5 0 0 G X"],
                fermi_level=0.7,
            )
            with np.load(path) as archive:
                np.testing.assert_allclose(archive["eigenvalues"], [[2.0]] * 3)
                points = archive["kpoints"]
            lines = (output / "openmx.Band").read_text().splitlines()
            header = lines[0].split()
            self.assertEqual(header[:2], ["1", "0"])
            self.assertAlmostEqual(float(header[2]) * units.Hartree, 0.7)
            reciprocal = np.fromstring(lines[1], sep=" ").reshape(3, 3)
            np.testing.assert_allclose(
                cell @ reciprocal.T, 2 * np.pi * units.Bohr * np.eye(3), atol=1e-12
            )
            self.assertEqual(lines[2:4], ["1", "3 0 0 0 0.5 0 0 G X"])
            for index, point in enumerate(points):
                row = np.fromstring(lines[4 + index * 2], sep=" ")
                np.testing.assert_allclose(row, np.r_[1, point])
                values = np.fromstring(lines[5 + index * 2], sep=" ")
                np.testing.assert_allclose(values * units.Hartree, [2.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
