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

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT

from ppmat.calculator.openmx import BandStructureTask
from ppmat.calculator.openmx import OpenMXCalculator
from ppmat.calculator.openmx import preprocess_openmx_overlap
from ppmat.datasets.collate_fn import DeepHCollator
from ppmat.datasets.hamiltonian_dataset import HamiltonianDataset
from ppmat.models.common.graph_converter import DeepHGraphConverter
from ppmat.models.deeph import DeepHHamiltonian
from ppmat.predictor.hamiltonian_predictor import HamiltonianPredictor


class TestASEDFT(unittest.TestCase):
    @staticmethod
    def _write_openmx_overlap_fixture(raw_dir):
        os.makedirs(os.path.join(raw_dir, "output"), exist_ok=True)
        with open(os.path.join(raw_dir, "openmx.out"), "w") as file:
            file.write(
                """<Definition.of.Atomic.Species
C C6.0-s1p1 C_PBE
Definition.of.Atomic.Species>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
Atoms.UnitVectors>
Fractional coordinates of the final structure
index element x y z
---
---
1 C 0.0 0.0 0.0
2 C 0.25 0.0 0.0
3 C 0.0 0.25 0.0

"""
            )
        overlap_path = os.path.join(raw_dir, "output", "overlaps_0.h5")
        with h5py.File(overlap_path, "w") as overlap_file:
            for atom_i in range(1, 4):
                for atom_j in range(1, 4):
                    key = json.dumps([0, 0, 0, atom_i, atom_j])
                    overlap_file[key] = np.eye(4, dtype=np.float64)

    def test_ase_calculator_schedules_backend(self):
        atoms = Atoms(
            symbols=["Cu"],
            positions=[[0.0, 0.0, 0.0]],
            cell=np.eye(3) * 4.0,
            pbc=True,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            calculator = OpenMXCalculator(
                predictor=SimpleNamespace(),
                calculator_kwargs={"scf_kgrid": [1, 1, 1]},
            )
            self.assertEqual(calculator.calculator_kwargs["scf_kgrid"], (1, 1, 1))
            self.assertEqual(calculator.output_filename, "openmx.out")
            # Exercise scheduling without requiring an installed DFT executable.
            with mock.patch.object(calculator, "_build_calculator", return_value=EMT()):
                calculator._run_dft(atoms, tmpdir)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "structure.xyz")))

    def test_openmx_input_keeps_outputs_in_sample_directory(self):
        atoms = Atoms("C", cell=np.eye(3) * 4, pbc=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_dir = os.path.join(tmpdir, "sample", "dft")
            calculator = OpenMXCalculator(
                predictor=SimpleNamespace(),
                command="openmx",
                calculator_kwargs={"data_path": os.path.join(tmpdir, "DFT_DATA19")},
            )
            backend = calculator._build_calculator(sample_dir)
            with mock.patch(
                "ase.calculators.openmx.writer.read_electron_valency", return_value=4
            ):
                backend.write_input(atoms, properties=[])
            lines = Path(sample_dir, "openmx.dat").read_text().splitlines()
            directory = next(
                line.split(maxsplit=1)[1]
                for line in lines
                if line.startswith("System.CurrentDirectory")
            )
            self.assertEqual(directory.strip(), sample_dir + os.sep)

    def test_openmx_overlap_to_deeph_inference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = os.path.join(tmpdir, "raw")
            processed_dir = os.path.join(tmpdir, "processed")
            self._write_openmx_overlap_fixture(raw_dir)

            preprocess_openmx_overlap(raw_dir, processed_dir)
            predictor = HamiltonianPredictor()
            graph_cfg = {
                "__class_name__": "DeepHGraphConverter",
                "__init_params__": {
                    "radius": -1.0,
                    "create_from_DFT": True,
                    "num_l": 2,
                },
            }
            dataset = HamiltonianDataset(
                path=processed_dir,
                build_graph_cfg=graph_cfg,
                include_hamiltonian=False,
            )
            batch = DeepHCollator()([dataset[0]])
            self.assertEqual(list(batch["edge_index"].shape), [2, 9])
            self.assertEqual(batch["sub_edge_ang"].shape[-1], 4)

            orbital = [
                {"6 6": [orbital_i, orbital_j]}
                for orbital_i in range(4)
                for orbital_j in range(4)
            ]

            model = DeepHHamiltonian(
                num_species=1,
                species=[6],
                in_atom_fea_len=16,
                in_edge_fea_len=32,
                num_orbital=16,
                num_l=2,
                gauss_stop=6.0,
                if_exp=True,
                normalization="LayerNorm",
                target_name="label",
            )
            predictor.model = model
            predictor.hamiltonian_cfg = {"orbital": orbital}
            predictor.graph_converter_fn = DeepHGraphConverter(
                **graph_cfg["__init_params__"]
            )
            predictor.eval_with_no_grad = True
            predictor.post_process = lambda data: data
            calculator = OpenMXCalculator(predictor=predictor)
            calculator.run_deeph_inference(
                structures=[Atoms("C3")],
                output_dir=os.path.join(tmpdir, "result"),
                run_dft=False,
                processed_dirs=[processed_dir],
            )

            output_path = os.path.join(tmpdir, "result", "000000", "rh_pred.npz")
            with np.load(output_path) as prediction:
                self.assertEqual(len(prediction.files), 9)
                self.assertEqual(prediction[prediction.files[0]].shape, (4, 4))

            # The synthetic overlap fixture has rank 4, not a 12D identity.
            # Exercise prediction -> projection -> bands through the task API.
            task = BandStructureTask(
                k_data=["3 0 0 0 0.5 0 0 G X"],
                output_dir=os.path.join(tmpdir, "bands"),
                run_dft=False,
                processed_dirs=[processed_dir],
                fermi_level=-1.5,
            )
            bands_path = task(calculator, [Atoms("C3")])[0]
            with np.load(bands_path) as bands:
                self.assertEqual(bands["eigenvalues"].shape, (3, 4))
                self.assertTrue(np.isfinite(bands["eigenvalues"]).all())
                np.testing.assert_array_equal(bands["retained_ranks"], [4, 4, 4])
                self.assertEqual(float(bands["fermi_level"]), -1.5)
                self.assertEqual(str(bands["energy_unit"]), "eV")
            self.assertTrue(
                os.path.isfile(os.path.join(os.path.dirname(bands_path), "openmx.Band"))
            )
            # Check the run_dft=True orchestration using fixture external output;
            # the real predictor and OpenMX preprocessing still run normally.
            task.run_dft = True
            task.output_dir = os.path.join(tmpdir, "scheduled_bands")

            def write_dft_fixture(structure, dft_dir):
                self._write_openmx_overlap_fixture(dft_dir)

            with mock.patch.object(
                calculator,
                "_run_dft",
                side_effect=write_dft_fixture,
            ) as run_dft:
                scheduled_path = task(calculator, [Atoms("C3")])[0]
                run_dft.assert_called_once()
            with np.load(scheduled_path) as bands:
                self.assertEqual(bands["eigenvalues"].shape, (3, 4))
                self.assertTrue(np.isfinite(bands["eigenvalues"]).all())
            task.run_dft = False
            os.remove(os.path.join(processed_dir, "overlaps.npz"))
            with self.assertRaisesRegex(FileNotFoundError, "matching real overlaps"):
                task(calculator, [Atoms("C3")])


if __name__ == "__main__":
    unittest.main()
