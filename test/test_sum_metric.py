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
from types import SimpleNamespace

import lmdb
import numpy as np
import pytest
from ase import units
from ase.calculators.emt import EMT
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry

from ppmat.metrics import build_metric
from ppmat.sampler import structure_sampler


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


def write_reference(path, entries, name="test_reference"):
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

        put("name", name)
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


@pytest.fixture
def reference_path(tmp_path):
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
    return str(reference)


@pytest.fixture
def metric(reference_path):
    metric = build_metric(
        {
            "__class_name__": "SUMMetric",
            "__init_params__": {"reference_path": reference_path},
        }
    )
    metric.calculator = EMT()
    return metric


@pytest.mark.parametrize(
    "name,model_cls,stress_key",
    [
        ("chgnet_mptrj", "CHGNet", "stress"),
        ("mattersim_5M", "M3GNet", None),
        ("mattersim_1M", "M3GNet", "stress_gpa"),
    ],
)
def test_registered_potential_is_loaded_once_for_relaxation(
    reference_path, monkeypatch, name, model_cls, stress_key
):
    from ppmat.metrics.sum_metric import SUMMetric
    from ppmat.predictor import PotentialPredictor
    from ppmat.predictor import base as predictor_base

    loads = []
    energy_key = "energy_per_atom" if model_cls == "CHGNet" else "energy"
    model = SimpleNamespace(stress_key=stress_key, eval=lambda: None)
    if model_cls == "CHGNet":
        model.property_names = ["energy_per_atom", "force", "stress"]
        model.is_intensive = True
    else:
        model.energy_key = energy_key
        model.force_key = "force"
    model.predict = lambda structure: {
        energy_key: -3.9,
        "force": np.zeros((len(structure), 3)),
        model.stress_key: np.eye(3),
    }

    def load_model(model_name, weights_name):
        loads.append((model_name, weights_name))
        return model, {
            "Global": {"label_names": [energy_key, "force", stress_key]},
            "Model": {
                "__class_name__": model_cls,
                "__init_params__": {"stress_key": stress_key},
            },
            "Predict": {"graph_converter": {}},
        }

    monkeypatch.setattr(predictor_base, "build_model_from_name", load_model)
    monkeypatch.setattr(
        predictor_base,
        "build_graph_converter",
        lambda cfg, **kwargs: lambda structure: SimpleNamespace(
            tensor=lambda: structure
        ),
    )
    metric = SUMMetric(
        reference_path,
        potential_name=name,
        potential_weights_name="custom.pdparams",
        fmax=1.0,
        max_steps=1,
    )
    assert not loads
    data = [as_pred(l12("Cu", "Au"))]
    assert metric(data)["num_evaluated"] == 1
    calculator = metric.calculator
    assert metric(data)["num_evaluated"] == 1
    assert metric.calculator is calculator
    assert loads == [(name, "custom.pdparams")]
    assert isinstance(calculator.predictor, PotentialPredictor)
    assert calculator.results["energy"] == pytest.approx(-3.9 * 4)
    np.testing.assert_allclose(calculator.results["stress"][:3], units.GPa)
    if model_cls == "M3GNet":
        params = calculator.predictor.config["Model"]["__init_params__"]
        assert params["stress_key"] == model.stress_key == (stress_key or "stress")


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


def test_oxidation_states_use_elemental_reference(metric):
    copper = as_pred(fcc("Cu"))
    copper["atom_types"] = ["Cu+"]

    def relax(structure):
        assert structure[0].specie.oxi_state == 1
        return structure, -4.0

    metric.relax = relax
    result = metric([copper])
    assert result["num_evaluated"] == 1
    assert result["num_unsupported"] == 0
    assert result["stable_rate"] == 1.0


def test_rejected_correction_counts_as_failed(metric, monkeypatch):
    def correct(entry, *, on_error):
        assert on_error == "raise"
        if entry.composition.reduced_formula == "Cu":
            return None
        return ComputedStructureEntry(entry.structure, -7.6)

    metric.relax = lambda structure: (structure, 0.0)
    monkeypatch.setattr(metric.energy_correction_scheme, "process_entry", correct)
    result = metric([as_pred(fcc("Cu")), as_pred(cu_au())])

    assert result["num_evaluated"] == result["num_failed"] == 1
    assert result["stable_rate"] == pytest.approx(1 / 2)


def test_unconverged_relaxation_fails_at_step_limit(metric):
    metric.max_steps = 1
    metric.fmax = 1e-8
    with pytest.raises(RuntimeError, match="did not converge"):
        metric.relax(cu_au())


def test_missing_reference_fails_before_sampling(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_metric(
            {
                "__class_name__": "SUMMetric",
                "__init_params__": {"reference_path": str(tmp_path / "missing.gz")},
            }
        )


def test_rejected_reference_is_rejected_again(metric, tmp_path):
    reference = tmp_path / "reference_TRI2024.gz"
    entry = ComputedStructureEntry(cu_au(), -7.6)
    write_reference(
        reference,
        [
            ComputedStructureEntry(fcc("Cu"), -4.0),
            ComputedStructureEntry(fcc("Au", 4.1), -3.0),
            entry,
        ],
        name="reference_TRI2024correction",
    )
    metric.reference_path = str(reference)

    for _ in range(2):
        with pytest.raises(ValueError, match="MP2020"):
            metric.compute_metrics([cu_au()], [entry])


def test_raw_predictions_count_none_in_denominator(metric):
    metric.relax = lambda structure: (structure, -7.6)

    result = metric([as_pred(cu_au()), None, as_pred(cu_au())])

    assert result["num_generated"] == 3
    assert result["num_evaluated"] == 2
    assert result["num_failed"] == 1
    assert result["num_unsupported"] == 0
    assert result["stable_rate"] == pytest.approx(2 / 3)
    assert result["unique_rate"] == pytest.approx(1 / 2)
    assert result["novel_rate"] == pytest.approx(0.0)
    assert result["sun_rate"] == pytest.approx(0.0)
    assert result["relaxation_rmsd"] == pytest.approx(0.0, abs=1e-6)


def test_sampler_counts_failed_constructions_with_real_sum_metric(
    metric, monkeypatch, tmp_path
):
    predictions = [
        as_pred(cu_au()),
        {"atom_types": [29, 79], "frac_coords": [[0, 0, 0]]},
        as_pred(l12("Au", "Cu")),
    ]
    energies = {"CuAu": -7.6, "CuAu3": -3.45 * 4}
    metric.relax = lambda structure: (
        structure,
        energies[structure.composition.reduced_formula],
    )
    sampler = structure_sampler.StructureSampler.__new__(
        structure_sampler.StructureSampler
    )
    sampler.sample_config = {
        "metrics": {"__class_name__": "SUMMetric", "__init_params__": {}},
        "data": {},
        "build_structure_cfg": {"format": "array", "niggli": False},
    }
    sampler.sample = lambda batch: {"result": predictions}
    monkeypatch.setattr(structure_sampler, "build_dataloader", lambda cfg: [{}])
    monkeypatch.setattr(structure_sampler, "build_metric", lambda cfg: metric)

    result = sampler.compute_metric(save_path=tmp_path / "structures")

    assert result["num_generated"] == 3
    assert result["num_evaluated"] == 2
    assert result["num_failed"] == 1
    assert result["sun_rate"] == pytest.approx(1 / 3)
    assert result["stable_rate"] == pytest.approx(2 / 3)
    assert result["unique_rate"] == pytest.approx(1.0)
    assert result["novel_rate"] == pytest.approx(1 / 2)
    saved_formulas = {
        Structure.from_file(path).composition.reduced_formula
        for path in (tmp_path / "structures").glob("*.cif")
    }
    assert saved_formulas == {"CuAu", "CuAu3"}
