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

"""Tests for the CrystaLLM CIF text tools."""

import math

import pytest
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.groups import SpaceGroup

from ppmat.models.crystallm.cif import add_atomic_props_block
from ppmat.models.crystallm.cif import bond_length_reasonableness_score
from ppmat.models.crystallm.cif import extract_data_formula
from ppmat.models.crystallm.cif import extract_formula_nonreduced
from ppmat.models.crystallm.cif import extract_formula_units
from ppmat.models.crystallm.cif import extract_numeric_property
from ppmat.models.crystallm.cif import extract_space_group_symbol
from ppmat.models.crystallm.cif import extract_volume
from ppmat.models.crystallm.cif import get_atomic_props_block_for_formula
from ppmat.models.crystallm.cif import get_unit_cell_volume
from ppmat.models.crystallm.cif import is_atom_site_multiplicity_consistent
from ppmat.models.crystallm.cif import is_formula_consistent
from ppmat.models.crystallm.cif import is_sensible
from ppmat.models.crystallm.cif import is_space_group_consistent
from ppmat.models.crystallm.cif import is_valid
from ppmat.models.crystallm.cif import remove_atom_props_block
from ppmat.models.crystallm.cif import replace_data_formula_with_nonreduced_formula
from ppmat.models.crystallm.cif import replace_symmetry_operators
from ppmat.models.crystallm.cif import round_numbers
from ppmat.models.crystallm.cif import semisymmetrize_cif

ATOM_PROPS = """loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Si 1.9000 1.1000 0.5400
"""

# Diamond silicon in its conventional cell, written the way the CrystaLLM data
# is written: every atom is listed with multiplicity 1 and only the identity
# operation is given.
SI_CIF = """data_Si8
_symmetry_space_group_name_H-M Fd-3m
_chemical_formula_structural Si8
_chemical_formula_sum Si8
_cell_length_a 5.4300
_cell_length_b 5.4300
_cell_length_c 5.4300
_cell_angle_alpha 90.0000
_cell_angle_beta 90.0000
_cell_angle_gamma 90.0000
_cell_volume 160.3169
_cell_formula_units_Z 8
loop_
_symmetry_equiv_pos_site_id
_symmetry_equiv_pos_as_xyz
1 'x, y, z'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_symmetry_multiplicity
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si Si0 1 0.0000 0.0000 0.0000
Si Si1 1 0.2500 0.2500 0.2500
Si Si2 1 0.0000 0.5000 0.5000
Si Si3 1 0.2500 0.7500 0.7500
Si Si4 1 0.5000 0.0000 0.5000
Si Si5 1 0.7500 0.2500 0.7500
Si Si6 1 0.5000 0.5000 0.0000
Si Si7 1 0.7500 0.7500 0.2500
"""

# Loops indented the way pymatgen's CifBlock writes them; ``clean_cif``
# removes these lines before tokenizing.
SI_CIF_RAW_SYMMETRY = SI_CIF.replace(
    "1 'x, y, z'\n", "  1  'x, y, z'\n  2  -x, -y, -z\n  3  -x, -y, z\n"
)

# Two different atoms in a triclinic cell: the identity is the only symmetry.
SI_P1_CIF = """data_Si1O1
_symmetry_space_group_name_H-M 'P 1'
_chemical_formula_structural Si1O1
_chemical_formula_sum Si1O1
_cell_length_a 3.1000
_cell_length_b 4.2000
_cell_length_c 5.3000
_cell_angle_alpha 80.0000
_cell_angle_beta 85.0000
_cell_angle_gamma 75.0000
_cell_volume 65.5774
_cell_formula_units_Z 1
loop_
_symmetry_equiv_pos_site_id
_symmetry_equiv_pos_as_xyz
1 'x, y, z'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_symmetry_multiplicity
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si Si0 1 0.1000 0.2000 0.3000
O O1 1 0.3500 0.5000 0.6200
"""


def strip_lines(text):
    return "\n".join(" ".join(line.split()) for line in text.splitlines()) + "\n"


def test_extractors():
    assert extract_space_group_symbol(SI_CIF) == "Fd-3m"
    assert (
        extract_space_group_symbol("_symmetry_space_group_name_H-M 'P m-3 m'\n")
        == "P m-3 m"
    )
    assert extract_volume(SI_CIF) == 160.3169
    assert extract_formula_units(SI_CIF) == 8
    assert extract_data_formula(SI_CIF) == "Si8"
    assert extract_formula_nonreduced(SI_CIF) == "Si8"
    assert extract_formula_nonreduced("_chemical_formula_sum 'Pm1 Co3'\n") == "Pm1 Co3"
    assert extract_numeric_property("_cell_length_a 5.4312", "_cell_length_a") == 5.4312
    assert (
        extract_numeric_property(
            "_cell_formula_units_Z 4", "_cell_formula_units_Z", int
        )
        == 4
    )

    with pytest.raises(ValueError):
        extract_space_group_symbol("data_Si8\n")
    with pytest.raises(ValueError):
        extract_numeric_property(SI_CIF, "_cell_length_d")


def test_get_unit_cell_volume():
    # V = a b c sqrt(1 - cos²a - cos²b - cos²c + 2 cos a cos b cos c)
    assert get_unit_cell_volume(5.43, 5.43, 5.43, 90, 90, 90) == pytest.approx(
        5.43**3
    )
    assert get_unit_cell_volume(1, 2, 3, 90, 90, 120) == pytest.approx(3 * math.sqrt(3))


def test_get_atomic_props_block():
    # Si: Pauling electronegativity 1.90, atomic radius 1.10, Si4+ ionic radius
    # 0.54; rows follow pymatgen's element order
    assert strip_lines(get_atomic_props_block_for_formula("Si8")) == ATOM_PROPS
    na_cl = get_atomic_props_block_for_formula("Na1 Cl1").splitlines()
    assert [line.split()[0] for line in na_cl[5:7]] == ["Na", "Cl"]


def test_add_and_remove_atomic_props_block():
    with_props = add_atomic_props_block(SI_CIF)
    # the block goes right after the block name, ahead of the space group
    assert (
        strip_lines(with_props)
        == "data_Si8\n" + ATOM_PROPS + SI_CIF[len("data_Si8\n") :]
    )
    assert remove_atom_props_block(strip_lines(with_props)) == SI_CIF
    with pytest.raises(ValueError):
        add_atomic_props_block("data_Si8\n")


def test_replace_data_formula_with_nonreduced_formula():
    replaced = replace_data_formula_with_nonreduced_formula(
        SI_CIF.replace("Si8", "Si", 1)
    )
    assert replaced == SI_CIF
    quoted = replace_data_formula_with_nonreduced_formula(
        "data_NaP\n_chemical_formula_sum 'Na1 Cl1'\n"
    )
    assert quoted == "data_Na1Cl1\n_chemical_formula_sum 'Na1 Cl1'\n"
    with pytest.raises(ValueError):
        replace_data_formula_with_nonreduced_formula("data_NaP\n")


def test_semisymmetrize_cif():
    assert semisymmetrize_cif(SI_CIF_RAW_SYMMETRY) == SI_CIF_RAW_SYMMETRY.replace(
        "  2  -x, -y, -z\n  3  -x, -y, z\n", ""
    )


def test_replace_symmetry_operators():
    replaced = replace_symmetry_operators(SI_CIF, "Fd-3m")
    ops = SpaceGroup("Fd-3m").symmetry_ops
    assert len(ops) == 192
    lines = [line.strip() for line in replaced.splitlines()]
    start = lines.index("_symmetry_equiv_pos_site_id")
    end = lines.index("loop_", start)
    assert lines[start + 1] == "_symmetry_equiv_pos_as_xyz"
    assert [" ".join(line.split()) for line in lines[start + 2 : end]] == [
        f"{i} '{op.as_xyz_str()}'" for i, op in enumerate(ops, 1)
    ]
    # everything outside the symmetry loop is untouched
    assert "\n".join(lines[: start + 2] + lines[end:]) + "\n" == SI_CIF.replace(
        "1 'x, y, z'\n", ""
    )
    block = CifParser.from_str(replaced).as_dict()["Si8"]
    assert len(block["_symmetry_equiv_pos_as_xyz"]) == 192


def test_round_numbers():
    text = (
        "_cell_length_a 6.25180000\n_cell_angle_alpha 90.00000\n"
        "x 0.16666667\ny -0.5000\n"
    )
    assert round_numbers(text) == (
        "_cell_length_a 6.2518\n_cell_angle_alpha 90.0000\nx 0.1667\ny -0.5000\n"
    )
    assert round_numbers("a 1.66667", decimal_places=2) == "a 1.67"


def test_is_sensible():
    assert is_sensible(SI_CIF)
    assert not is_sensible(
        SI_CIF.replace("_cell_length_a 5.4300", "_cell_length_a 0.1000")
    )
    assert not is_sensible(
        SI_CIF.replace("_cell_length_c 5.4300", "_cell_length_c 2000.0000")
    )
    assert not is_sensible(
        SI_CIF.replace("_cell_angle_beta 90.0000", "_cell_angle_beta 5.0000")
    )
    assert not is_sensible(
        SI_CIF.replace("_cell_angle_gamma 90.0000", "_cell_angle_gamma 175.0000")
    )


def test_consistency_checks():
    assert is_formula_consistent(SI_CIF)
    assert is_atom_site_multiplicity_consistent(SI_CIF)
    assert is_space_group_consistent(SI_CIF)
    assert not is_formula_consistent(SI_CIF.replace("data_Si8", "data_Ge8"))
    assert not is_atom_site_multiplicity_consistent(
        SI_CIF.replace("Si Si0 1 0.0000", "Si Si0 2 0.0000")
    )
    assert not is_space_group_consistent(SI_CIF.replace("Fd-3m", "Fm-3m"))


def test_space_group_symbol_written_with_a_space():
    # "P 1" in the file is reported as "P1" by the symmetry analyzer.
    assert extract_space_group_symbol(SI_P1_CIF) == "P 1"
    assert is_space_group_consistent(SI_P1_CIF)
    assert not is_space_group_consistent(SI_P1_CIF.replace("'P 1'", "'P -1'"))


def test_bond_length_score():
    # Si-Si in diamond: 2.35 A against 2.20 A of covalent radii
    assert bond_length_reasonableness_score(SI_CIF) == pytest.approx(1.0)
    collapsed = SI_CIF.replace("5.4300", "2.0000")
    assert bond_length_reasonableness_score(collapsed) == pytest.approx(0.0)


def test_is_valid():
    assert is_valid(SI_CIF)
    assert not is_valid(SI_CIF.replace("data_Si8", "data_Ge8"))
    assert not is_valid(SI_CIF.replace("5.4300", "2.0000"))
    assert not is_valid(
        SI_CIF.replace("_cell_angle_alpha 90.0000", "_cell_angle_alpha 5.0000")
    )
