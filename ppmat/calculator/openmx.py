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

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.calculators.openmx import OpenMX
from ase.data import atomic_numbers
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor

from ppmat.calculator.hamiltonian import save_band_structure
from ppmat.models.deeph.lcmp import build_local_coordinates
from ppmat.utils import logger


def _parse_openmx_metadata(output_path):
    lines = Path(output_path).read_text().splitlines()
    orbital_by_element = {}
    lattice = None
    elements = []
    frac_coords = []

    in_species = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("<Definition.of.Atomic.Species"):
            in_species = True
            continue
        if stripped.startswith("Definition.of.Atomic.Species>"):
            in_species = False
            continue
        if in_species:
            fields = stripped.split()
            if len(fields) >= 2:
                basis = fields[1].rsplit("-", 1)[-1]
                orbital_tokens = re.findall(r"([spdf])(\d+)", basis)
                if orbital_tokens:
                    angular_momentum = {"s": 0, "p": 1, "d": 2, "f": 3}
                    orbital_by_element[fields[0]] = [
                        angular_momentum[name]
                        for name, count in orbital_tokens
                        for _ in range(int(count))
                    ]

        if "Atoms.UnitVectors.Unit" in line:
            fields = stripped.split()
            if len(fields) < 2 or fields[1].lower() != "ang":
                raise ValueError("OpenMX lattice vectors must use Angstrom units.")
            vectors = []
            cursor = index + 1
            while cursor < len(lines) and len(vectors) < 3:
                values = lines[cursor].split()
                if len(values) == 3:
                    try:
                        vectors.append([float(value) for value in values])
                    except ValueError:
                        pass
                cursor += 1
            if len(vectors) != 3:
                raise ValueError("Can not parse lattice vectors from OpenMX output.")
            lattice = np.asarray(vectors, dtype=np.float64)

        if "Fractional coordinates of the final structure" in line:
            cursor = index + 1
            started = False
            while cursor < len(lines):
                fields = lines[cursor].split()
                if len(fields) == 5 and fields[0].isdigit():
                    expected_index = len(elements) + 1
                    if int(fields[0]) != expected_index:
                        raise ValueError("Unexpected atom index in OpenMX output.")
                    elements.append(fields[1])
                    frac_coords.append([float(value) for value in fields[2:5]])
                    started = True
                elif started:
                    break
                cursor += 1

    if lattice is None:
        raise ValueError("Can not find lattice vectors in OpenMX output.")
    if not elements:
        raise ValueError("Can not find final fractional coordinates in OpenMX output.")
    missing_orbitals = sorted(set(elements) - set(orbital_by_element))
    if missing_orbitals:
        raise ValueError(
            "Can not find OpenMX orbital definitions for: " f"{missing_orbitals}"
        )
    return lattice, elements, np.asarray(frac_coords), orbital_by_element


def _read_openmx_overlaps(raw_dir, overlap_pattern):
    overlap_paths = sorted(glob.glob(os.path.join(raw_dir, overlap_pattern)))
    if not overlap_paths:
        raise FileNotFoundError(
            f"No OpenMX overlap files match {overlap_pattern!r} in {raw_dir}."
        )

    overlaps = {}
    for overlap_path in overlap_paths:
        with h5py.File(overlap_path, "r") as overlap_file:
            for key, value in overlap_file.items():
                if key in overlaps:
                    raise ValueError(f"Duplicate OpenMX overlap block: {key}")
                overlaps[key] = value[...]
    return overlaps


def _build_local_coordinates(overlap_keys, cart_coords, lattice, tolerance=1e-8):
    keys = [
        tuple(json.loads(key)[:3]) + (json.loads(key)[3] - 1, json.loads(key)[4] - 1)
        for key in overlap_keys
    ]
    frames = build_local_coordinates(keys, cart_coords, lattice, tolerance)
    return {original: frames[key] for original, key in zip(overlap_keys, keys)}


def preprocess_openmx_overlap(
    raw_dir,
    output_dir,
    output_filename="openmx.out",
    overlap_pattern="output/overlaps_*.h5",
):
    """Convert overlap-only OpenMX output into DeepH inference inputs."""
    raw_dir = os.path.abspath(raw_dir)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    overlaps = _read_openmx_overlaps(raw_dir, overlap_pattern)
    lattice, elements, frac_coords, orbital_by_element = _parse_openmx_metadata(
        os.path.join(raw_dir, output_filename)
    )
    cart_coords = frac_coords @ lattice

    np.savetxt(os.path.join(output_dir, "lat.dat"), lattice.T)
    np.savetxt(os.path.join(output_dir, "rlat.dat"), np.linalg.inv(lattice) * 2 * np.pi)
    np.savetxt(os.path.join(output_dir, "site_positions.dat"), cart_coords.T)
    np.savetxt(
        os.path.join(output_dir, "element.dat"),
        np.asarray([atomic_numbers[element] for element in elements]),
        fmt="%d",
    )
    with open(os.path.join(output_dir, "orbital_types.dat"), "w") as file:
        for element in elements:
            file.write(" ".join(str(value) for value in orbital_by_element[element]))
            file.write("\n")

    rotations = _build_local_coordinates(overlaps, cart_coords, lattice)
    np.savez(os.path.join(output_dir, "overlaps.npz"), **overlaps)
    np.savez(os.path.join(output_dir, "rc.npz"), **rotations)
    return output_dir


class HamiltonianInferenceTask:
    def __init__(
        self,
        output_dir="hamiltonian_results",
        run_dft=True,
        processed_dirs=None,
    ):
        self.output_dir = output_dir
        self.run_dft = run_dft
        self.processed_dirs = processed_dirs

    def __call__(self, interface_obj, structures):
        logger.info("Run Hamiltonian inference.")
        interface_obj.run_deeph_inference(
            structures=structures,
            output_dir=self.output_dir,
            run_dft=self.run_dft,
            processed_dirs=self.processed_dirs,
        )
        logger.info("All Hamiltonian inference tasks finished successfully.")


class BandStructureTask:
    """Predict Hamiltonians and calculate bands through the same interface."""

    def __init__(
        self,
        k_data,
        output_dir="band_results",
        fermi_level=0.0,
        overlap_threshold=5e-4,
        run_dft=True,
        processed_dirs=None,
    ):
        self.k_data = list(k_data)
        self.output_dir = output_dir
        self.fermi_level = fermi_level
        self.overlap_threshold = overlap_threshold
        self.run_dft = run_dft
        self.processed_dirs = processed_dirs

    def __call__(self, interface_obj, structures):
        logger.info("Run Hamiltonian band structure calculation.")
        outputs = interface_obj.run_band_structure(
            structures=structures,
            output_dir=self.output_dir,
            run_dft=self.run_dft,
            processed_dirs=self.processed_dirs,
            k_data=self.k_data,
            fermi_level=self.fermi_level,
            overlap_threshold=self.overlap_threshold,
        )
        logger.info("All band structure tasks finished successfully.")
        return outputs


class OpenMXCalculator:
    """Run overlap-only DFT through ASE and infer Hamiltonians with DeepH."""

    def __init__(
        self,
        predictor,
        calculator_kwargs=None,
        command=None,
        output_filename="openmx.out",
        overlap_pattern="output/overlaps_*.h5",
        **kwargs,
    ):
        del kwargs
        self.predictor = predictor
        self.calculator_kwargs = dict(calculator_kwargs or {})
        if "scf_kgrid" in self.calculator_kwargs:
            self.calculator_kwargs["scf_kgrid"] = tuple(
                self.calculator_kwargs["scf_kgrid"]
            )
        self.command = command
        self.output_filename = output_filename
        self.overlap_pattern = overlap_pattern

    @staticmethod
    def _to_ase(structure):
        if isinstance(structure, Atoms):
            return structure.copy()
        return AseAtomsAdaptor.get_atoms(structure)

    def _build_calculator(self, dft_dir):
        dft_dir = os.path.abspath(dft_dir)
        kwargs = dict(self.calculator_kwargs)
        kwargs.setdefault("label", os.path.join(dft_dir, "openmx"))
        kwargs.setdefault("system_currentdirectory", dft_dir + os.sep)
        if self.command is not None:
            kwargs.setdefault("command", self.command)
        return OpenMX(**kwargs)

    def _run_dft(self, structure, dft_dir):
        os.makedirs(dft_dir, exist_ok=True)
        atoms = self._to_ase(structure)
        write(os.path.join(dft_dir, "structure.xyz"), atoms)
        calculator = self._build_calculator(dft_dir)
        if hasattr(calculator, "write_input") and hasattr(calculator, "run"):
            calculator.atoms = atoms.copy()
            calculator.write_input(
                atoms=atoms,
                properties=[],
                system_changes=all_changes,
            )
            calculator.run()
        else:
            atoms.calc = calculator
            atoms.get_potential_energy()

    def run_deeph_inference(
        self,
        structures,
        output_dir,
        run_dft,
        processed_dirs,
    ):
        if not run_dft and processed_dirs is None:
            raise ValueError("processed_dirs is required when run_dft=False.")
        if processed_dirs is not None and len(processed_dirs) != len(structures):
            raise ValueError("processed_dirs and structures must have the same length.")

        os.makedirs(output_dir, exist_ok=True)
        results = []
        for index, structure in enumerate(structures):
            sample_dir = os.path.join(output_dir, f"{index:06d}")
            processed_dir = os.path.join(sample_dir, "processed")
            if run_dft:
                dft_dir = os.path.join(sample_dir, "dft")
                self._run_dft(structure, dft_dir)
                preprocess_openmx_overlap(
                    raw_dir=dft_dir,
                    output_dir=processed_dir,
                    output_filename=self.output_filename,
                    overlap_pattern=self.overlap_pattern,
                )
            else:
                processed_dir = os.path.abspath(processed_dirs[index])

            required_files = {
                "lat.dat",
                "site_positions.dat",
                "element.dat",
                "orbital_types.dat",
                "rc.npz",
            }
            missing = sorted(
                filename
                for filename in required_files
                if not os.path.exists(os.path.join(processed_dir, filename))
            )
            if missing:
                raise FileNotFoundError(
                    f"Incomplete DeepH DFT data in {processed_dir}: {missing}"
                )

            os.makedirs(sample_dir, exist_ok=True)
            self.predictor.from_hamiltonian_dir(
                processed_dir=processed_dir,
                output_path=os.path.join(sample_dir, "rh_pred.npz"),
            )
            results.append((processed_dir, sample_dir))
        return results

    def run_band_structure(
        self,
        structures,
        output_dir,
        run_dft,
        processed_dirs,
        k_data,
        fermi_level=0.0,
        overlap_threshold=5e-4,
    ):
        results = self.run_deeph_inference(
            structures, output_dir, run_dft, processed_dirs
        )
        return [
            save_band_structure(
                processed_dir=processed_dir,
                hamiltonian_path=os.path.join(sample_dir, "rh_pred.npz"),
                output_dir=sample_dir,
                k_data=k_data,
                fermi_level=fermi_level,
                overlap_threshold=overlap_threshold,
            )
            for processed_dir, sample_dir in results
        ]
