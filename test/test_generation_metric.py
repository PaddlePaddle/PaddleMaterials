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

import gzip
import pickle
import shutil
from collections import defaultdict

import lmdb
import numpy as np
import pytest
from ase import units
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.ase import AseAtomsAdaptor

from ppmat.metrics import build_metric
from ppmat.metrics.generation_metric import MatterSimCalculator


def cu_au():
    return Structure(
        Lattice.tetragonal(2.8, 3.7), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def l12(majority, minority):
    return Structure(
        Lattice.cubic(3.8),
        [minority, majority, majority, majority],
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


def fcc(element, a=3.7):
    return Structure(
        Lattice.from_parameters(a / 2**0.5, a / 2**0.5, a / 2**0.5, 60, 60, 60),
        [element],
        [[0, 0, 0]],
    )


def write_reference(path, entries):
    """Write entries in the gzip-compressed LMDB format of MatterGen."""
    groups = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        chemsys = "-".join(sorted(el.symbol for el in entry.composition.elements))
        groups[chemsys][entry.composition.reduced_formula].append(entry.as_dict())
    lmdb_path = path.with_suffix("")
    env = lmdb.open(str(lmdb_path), subdir=False, map_size=1 << 24)
    with env.begin(write=True) as txn:

        def put(key, value):
            txn.put(key.encode("ascii"), pickle.dumps(value))

        put("name", "test_reference")
        put("chemical_systems", list(groups))
        for chemsys, formulas in groups.items():
            put(f"{chemsys}.reduced_formulas", list(formulas))
            for formula, items in formulas.items():
                put(f"{chemsys}.{formula}.length", len(items))
                for index, item in enumerate(items):
                    put(f"{chemsys}.{formula}.{index}", item)
    env.close()
    with open(lmdb_path, "rb") as source, gzip.open(path, "wb") as target:
        shutil.copyfileobj(source, target)


def as_pred(structure):
    return {
        "atom_types": [site.specie.Z for site in structure],
        "frac_coords": structure.frac_coords.tolist(),
        "lattice": structure.lattice.matrix.tolist(),
    }


class MatterSimLikeModel:
    """Return MatterSim outputs: energy per atom, forces and stress in GPa."""

    stress = np.array([[1.0, 0.6, 0.5], [0.6, 2.0, 0.4], [0.5, 0.4, 3.0]])

    def predict(self, structure):
        forces = np.arange(3 * len(structure), dtype=float).reshape(-1, 3) * 0.01
        return {
            "energy": np.array([[-2.5]]),
            "force": forces,
            "stress": self.stress[None],
        }


class Graph:
    def __init__(self, structure):
        self.structure = structure

    def tensor(self):
        return self.structure


@pytest.fixture
def metric(tmp_path):
    # Hull per atom: Cu -4.0 eV, CuAu -3.8 eV, Au -3.0 eV, so the hull lies at
    # -3.9 eV/atom for Cu3Au and at -3.4 eV/atom for CuAu3.
    reference = tmp_path / "reference.gz"
    write_reference(
        reference,
        [
            ComputedStructureEntry(fcc("Cu"), -4.0),
            ComputedStructureEntry(fcc("Au", 4.1), -3.0),
            ComputedStructureEntry(cu_au(), -7.6),
        ],
    )
    metric = build_metric(
        {
            "__class_name__": "GenerationMetric",
            "__init_params__": {"reference_path": str(reference)},
        }
    )
    metric.calculator = MatterSimCalculator(MatterSimLikeModel(), Graph)
    return metric


def test_counts_joint_sun_with_failed_and_unsupported_structures(metric):
    energies = {"CuAu": -7.6, "Cu3Au": -3.7 * 4, "CuAu3": -3.45 * 4}

    def relax(structure):
        formula = structure.composition.reduced_formula
        if formula == "Cu":
            raise RuntimeError("relaxation diverged")
        return structure, energies[formula]

    metric.relax = relax
    generated = [
        cu_au(),  # stable and unique, but in the reference
        l12("Cu", "Au"),  # 0.2 eV/atom above hull
        l12("Cu", "Au"),  # duplicate
        l12("Au", "Cu"),  # 0.05 eV/atom below hull, the only S.U.N. structure
        fcc("Cu"),  # failed relaxation
        fcc("Pd"),  # no Pd terminal phase in the reference
    ]

    result = metric([as_pred(structure) for structure in generated])

    assert result["num_generated"] == 6
    assert result["num_evaluated"] == 4
    assert result["num_failed"] == 1
    assert result["num_unsupported"] == 1
    # Failed relaxations count as unstable jobs; unsupported structures are excluded.
    assert result["sun_rate"] == pytest.approx(1 / 5)
    assert result["stable_rate"] == pytest.approx(2 / 5)
    assert result["unique_rate"] == pytest.approx(3 / 4)
    assert result["novel_rate"] == pytest.approx(3 / 4)
    assert result["relaxation_rmsd"] == pytest.approx(0.0, abs=1e-6)


def test_calculator_converts_mattersim_outputs_to_ase_units():
    atoms = AseAtomsAdaptor.get_atoms(l12("Cu", "Au"))
    atoms.calc = MatterSimCalculator(MatterSimLikeModel(), Graph)

    # Total energy from the per-atom prediction.
    assert atoms.get_potential_energy() == pytest.approx(-10.0)
    np.testing.assert_allclose(atoms.get_forces()[3], [0.09, 0.10, 0.11])
    # Voigt order xx, yy, zz, yz, xz, xy, converted from GPa to eV/Angstrom^3.
    np.testing.assert_allclose(
        atoms.get_stress(), np.array([1.0, 2.0, 3.0, 0.4, 0.5, 0.6]) * units.GPa
    )


def test_calculator_rejects_non_finite_predictions():
    model = MatterSimLikeModel()
    model.stress = np.full((3, 3), np.nan)
    atoms = AseAtomsAdaptor.get_atoms(l12("Cu", "Au"))
    atoms.calc = MatterSimCalculator(model, Graph)

    with pytest.raises(FloatingPointError):
        atoms.get_stress()


def test_missing_reference_fails_before_sampling(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_metric(
            {
                "__class_name__": "GenerationMetric",
                "__init_params__": {"reference_path": str(tmp_path / "missing.gz")},
            }
        )
