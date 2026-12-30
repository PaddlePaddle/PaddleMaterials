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

import numpy as np
import pytest
from ase import Atoms
from ase import units
from pymatgen.core import Lattice
from pymatgen.core import Structure

from ppmat.calculator.ase import ASECalculator


class StructureGraph:
    def __init__(self, structure):
        self.positions = np.array(structure.cart_coords)
        self.cell = np.array(structure.lattice.matrix)

    def tensor(self):
        return self


class GeometryPredictor:
    def __init__(self, model_name):
        self.config = {
            "Global": {"label_names": ["energy", "force"]},
            "Model": {
                "__class_name__": model_name,
                "__init_params__": {"is_intensive": False},
            },
        }
        self.model = self

    def graph_converter(self, structure):
        return StructureGraph(structure)

    def predict(self, graph):
        if hasattr(graph, "node_feat"):
            positions = graph.node_feat["cart_coords"].numpy()
            cell = graph.node_feat["lattice"].numpy()[0]
        else:
            positions = graph.positions
            cell = graph.cell
        energy = np.sum(positions**2) + np.sum(cell**2)
        if self.config["Model"]["__class_name__"] == "M3GNet":
            energy /= len(positions)
        return {"energy": np.array([energy]), "force": -2 * positions}

    def post_process(self, prediction):
        return prediction


@pytest.mark.parametrize("model_name", ["CHGNet", "M3GNet"])
def test_calculator_uses_current_positions_and_cell(model_name):
    structure = Structure(Lattice.cubic(5), ["Li", "Li"], [[0, 0, 0], [0.2, 0, 0]])
    calc = ASECalculator(GeometryPredictor(model_name))
    atoms = calc.structure_to_ase([structure])[0]
    atoms.info.update(charge=0, spin=0)
    atoms.calc = calc

    assert atoms.get_potential_energy() == pytest.approx(76.0)
    atoms.positions[1, 0] += 1.0
    assert atoms.get_potential_energy() == pytest.approx(79.0)
    np.testing.assert_allclose(atoms.get_forces()[1], [-4.0, 0.0, 0.0])

    atoms.set_cell(atoms.cell * 1.1, scale_atoms=True)
    assert atoms.get_potential_energy() == pytest.approx(95.59)
    np.testing.assert_allclose(atoms.get_forces()[1], [-4.4, 0.0, 0.0])


@pytest.mark.parametrize("model_name", ["CHGNet", "M3GNet"])
def test_calculator_accepts_ase_atoms_without_a_stored_graph(model_name):
    atoms = Atoms("Li2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=True)
    atoms.info.update(charge=0, spin=0)
    atoms.calc = ASECalculator(GeometryPredictor(model_name))

    assert atoms.get_potential_energy() == pytest.approx(76.0)
    np.testing.assert_allclose(atoms.get_forces()[1], [-2.0, 0.0, 0.0])


@pytest.mark.parametrize("model_name", ["CHGNet", "M3GNet"])
def test_calculator_refreshes_model_graph(model_name):
    if model_name == "CHGNet":
        from ppmat.models.chgnet.chgnet_graph_converter import CHGNetGraphConverter

        converter = CHGNetGraphConverter(atom_graph_cutoff=3, bond_graph_cutoff=3)
    else:
        from ppmat.models.mattersim.m3gnet_graph_converter import M3GNetGraphConvertor

        converter = M3GNetGraphConvertor(cutoff=3, has_threebody=False)

    predictor = GeometryPredictor(model_name)
    predictor.graph_converter = converter
    atoms = Atoms("Li2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=True)
    atoms.info.update(charge=0, spin=0)
    atoms.calc = ASECalculator(predictor)

    assert atoms.get_potential_energy() == pytest.approx(76.0)
    atoms.positions[1, 0] += 1.0
    assert atoms.get_potential_energy() == pytest.approx(79.0)
    np.testing.assert_allclose(atoms.get_forces()[1], [-4.0, 0.0, 0.0])


class PotentialPredictor:
    """Small potential with the actual model energy and stress conventions."""

    def __init__(self, model_name, is_intensive=True, stress_key="stress"):
        self.energy_key = "energy" if model_name == "M3GNet" else "energy_per_atom"
        self.is_intensive = is_intensive
        self.config = {
            "Global": {"label_names": [self.energy_key, "force"]},
            "Model": {
                "__class_name__": model_name,
                "__init_params__": {"is_intensive": is_intensive},
            },
        }
        if stress_key is not None:
            self.config["Global"]["label_names"].append(stress_key)
        if model_name == "M3GNet":
            self.config["Model"]["__init_params__"]["stress_key"] = stress_key
        self.model = self
        self.energy = -2.5 if is_intensive else -10.0
        self.stress_key = stress_key
        self.force = np.arange(12, dtype=float).reshape(4, 3) * 0.01
        self.stress = np.array([[1.0, 0.6, 0.5], [0.6, 2.0, 0.4], [0.5, 0.4, 3.0]])

    def graph_converter(self, structure):
        return StructureGraph(structure)

    def predict(self, graph):
        return {
            self.energy_key: np.array([[self.energy]]),
            "force": self.force,
            self.stress_key: self.stress,
        }

    def post_process(self, prediction):
        return prediction


def potential_atoms():
    atoms = Atoms(
        "Cu3Au",
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        cell=[3.8, 3.8, 3.8],
        pbc=True,
    )
    atoms.info.update(charge=0, spin=0)
    return atoms


@pytest.mark.parametrize(
    "model_name,is_intensive",
    [("M3GNet", True), ("CHGNet", True), ("CHGNet", False)],
)
def test_calculator_uses_total_energy_without_scaling_derivatives(
    model_name, is_intensive
):
    atoms = potential_atoms()
    atoms.calc = ASECalculator(PotentialPredictor(model_name, is_intensive))

    assert atoms.get_potential_energy() == pytest.approx(-10.0)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(-10.0)
    np.testing.assert_allclose(atoms.get_forces()[3], [0.09, 0.10, 0.11])
    np.testing.assert_allclose(
        atoms.get_stress(), np.array([1.0, 2.0, 3.0, 0.4, 0.5, 0.6]) * units.GPa
    )


@pytest.mark.parametrize("property_name", ["energy", "force", "stress"])
def test_calculator_rejects_non_finite_predictions(property_name):
    predictor = PotentialPredictor("M3GNet")
    setattr(
        predictor,
        property_name,
        np.full_like(getattr(predictor, property_name), np.nan),
    )
    atoms = potential_atoms()
    atoms.calc = ASECalculator(predictor)

    with pytest.raises(FloatingPointError):
        atoms.get_potential_energy()


def test_chgnet_uses_model_properties_instead_of_training_labels():
    predictor = PotentialPredictor("CHGNet", stress_key=None)
    predictor.property_names = ["energy_per_atom", "force"]
    predictor.config["Global"]["label_names"].append("stress")
    atoms = potential_atoms()
    atoms.calc = ASECalculator(predictor)

    assert atoms.get_potential_energy() == pytest.approx(-10.0)
    assert "stress" not in atoms.calc.implemented_properties
    np.testing.assert_allclose(atoms.get_forces(), predictor.force)


def test_mattersim_custom_stress_key():
    predictor = PotentialPredictor("M3GNet", stress_key="stress_gpa")
    atoms = potential_atoms()
    atoms.calc = ASECalculator(predictor)

    assert atoms.get_potential_energy() == pytest.approx(-10.0)
    assert "stress_gpa" not in atoms.calc.implemented_properties
    np.testing.assert_allclose(
        atoms.get_stress(voigt=False), predictor.stress * units.GPa
    )


@pytest.mark.parametrize(
    "name,model_cls,stress_key",
    [
        ("chgnet_mptrj", "CHGNet", "stress"),
        ("mattersim_1M", "M3GNet", None),
        ("mattersim_1M", "M3GNet", "stress_gpa"),
    ],
)
def test_registered_calculator_energy_and_stress(
    monkeypatch, name, model_cls, stress_key
):
    from ppmat.predictor import base as predictor_base

    predictor = PotentialPredictor(model_cls, stress_key=stress_key)
    predictor.config["Predict"] = {"graph_converter": {}}

    def load_model(model_name, weights_name, model_config_modifier=None):
        assert model_name == name
        assert weights_name is None
        if model_config_modifier:
            config = model_config_modifier(predictor.config["Model"])
            predictor.is_intensive = config["__init_params__"]["is_intensive"]
        return predictor.model, predictor.config

    predictor.eval = lambda: None
    monkeypatch.setattr(predictor_base, "build_model_from_name", load_model)
    monkeypatch.setattr(
        predictor_base,
        "build_graph_converter",
        lambda cfg, **kwargs: predictor.graph_converter,
    )
    atoms = potential_atoms()
    atoms.calc = ASECalculator.from_name(name)

    assert atoms.get_potential_energy() == pytest.approx(len(atoms) * predictor.energy)
    if model_cls == "M3GNet":
        assert predictor.config["Model"]["__init_params__"]["stress_key"] == (
            stress_key or "stress"
        )
        assert predictor.model.stress_key == (stress_key or "stress")
    np.testing.assert_allclose(
        atoms.get_stress(), np.array([1.0, 2.0, 3.0, 0.4, 0.5, 0.6]) * units.GPa
    )
