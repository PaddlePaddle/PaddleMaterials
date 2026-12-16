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
from cvve import Structure as CVVEStructure
from pymatgen.core import Lattice
from pymatgen.core import Structure

from ppmat.datasets.build_molecule import BuildMolecule
from ppmat.models.common import graph_converter as graph_module
from ppmat.models.common.graph_converter import RadiusGraphConverter
from ppmat.models.gpwno.graph_converter import GPWNOGraphConverter


def equivalent_inputs():
    positions = np.asarray([[0, 0.4, 0.5], [0.8, 0.4, 0.5]], dtype="float32")
    cell = np.eye(3) * 3
    molecule = BuildMolecule(format="dict", sanitize=False)(
        {"atomic_numbers": [1, 6], "positions": positions}
    )
    cvve = CVVEStructure(
        symbols=["H", "C"], positions=positions, position_unit="angstrom", lattice=cell
    )
    crystal = Structure(Lattice(cell), ["H", "C"], positions, coords_are_cartesian=True)
    return molecule, cvve, crystal


@pytest.mark.parametrize("sequence", [list, tuple])
@pytest.mark.parametrize("num_cpus", [1, 2])
def test_callable_accepts_mixed_structures_and_retains_parallel_dispatch(
    sequence, num_cpus, monkeypatch
):
    calls = []

    def map_graphs(function, inputs, **kwargs):
        calls.append(kwargs["num_cpus"])
        return [function(item) for item in inputs]

    monkeypatch.setattr(graph_module, "p_map", map_graphs)
    inputs = equivalent_inputs()
    converter = RadiusGraphConverter(num_cpus=num_cpus)
    graphs = converter(sequence([*inputs, None]))
    expected = converter(inputs[0])
    for graph in graphs[:-1]:
        np.testing.assert_array_equal(graph.edges, expected.edges)
        for key in expected.node_feat:
            np.testing.assert_array_equal(graph.node_feat[key], expected.node_feat[key])
    assert graphs[-1] is None
    assert calls == ([2] if num_cpus == 2 else [])
    assert converter(sequence()) == []


@pytest.mark.parametrize("kind", [1, 2])
def test_structure_cell_and_node_features_reach_periodic_converter(kind):
    structure = equivalent_inputs()[kind]
    labels = np.asarray([[10], [20]])
    converter = GPWNOGraphConverter(pbc=True)
    graph = converter.from_structure(structure, {"labels": labels})
    np.testing.assert_allclose(
        graph.node_feat["cart_coords"],
        [[0, 0.4, 0.5], [3, 0.4, 0.5], [0.8, 0.4, 0.5]],
    )
    np.testing.assert_array_equal(graph.node_feat["labels"], labels[[0, 0, 1]])
    np.testing.assert_array_equal(converter(structure).edges, graph.edges)
    np.testing.assert_array_equal(
        converter.from_structures([structure])[0].edges, graph.edges
    )


def test_base_converter_accepts_optional_cell_and_nonperiodic_molecules():
    _, structure, _ = equivalent_inputs()
    converter = RadiusGraphConverter()
    expected = converter.from_arrays([1, 6], structure.positions)
    actual = converter.from_arrays([1, 6], structure.positions, cell=structure.lattice)
    np.testing.assert_array_equal(actual.edges, expected.edges)
    molecule = CVVEStructure(
        symbols=structure.symbols,
        positions=structure.positions,
        position_unit="angstrom",
    )
    np.testing.assert_array_equal(converter(molecule).edges, expected.edges)
    with pytest.raises(ValueError, match="require a cell"):
        GPWNOGraphConverter(pbc=True)(molecule)
