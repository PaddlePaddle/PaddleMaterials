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

# Adapted from https://github.com/lantunes/CrystaLLM

"""Pure-Python helpers for the CIF text that CrystaLLM reads and writes."""

from __future__ import annotations

import math
import re
from typing import Union

from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Composition
from pymatgen.core import Structure
from pymatgen.io.cif import CifBlock
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.symmetry.groups import SpaceGroup

ATOM_TYPE_HEADERS = [
    "_atom_type_symbol",
    "_atom_type_electronegativity",
    "_atom_type_radius",
    "_atom_type_ionic_radius",
]

NOBLE_VDW_RADII = {
    "He": 1.40,
    "Ne": 1.54,
    "Ar": 1.88,
    "Kr": 2.02,
    "Xe": 2.16,
    "Rn": 2.20,
}
ALLEN_ELECTRONEGATIVITY = {"He": 4.16, "Ne": 4.79, "Ar": 3.24}


def get_unit_cell_volume(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> float:
    """Compute the volume of a unit cell from its lengths and angles.

    Args:
        a: First cell length.
        b: Second cell length.
        c: Third cell length.
        alpha_deg: Angle between ``b`` and ``c``, in degrees.
        beta_deg: Angle between ``a`` and ``c``, in degrees.
        gamma_deg: Angle between ``a`` and ``b``, in degrees.

    Returns:
        The cell volume.
    """
    alpha_rad = math.radians(alpha_deg)
    beta_rad = math.radians(beta_deg)
    gamma_rad = math.radians(gamma_deg)

    volume = (
        a
        * b
        * c
        * math.sqrt(
            1
            - math.cos(alpha_rad) ** 2
            - math.cos(beta_rad) ** 2
            - math.cos(gamma_rad) ** 2
            + 2 * math.cos(alpha_rad) * math.cos(beta_rad) * math.cos(gamma_rad)
        )
    )
    return volume


def get_atomic_props_block_for_formula(formula: str, oxi: bool = False) -> str:
    """Build the atom-type properties block of a formula.

    Args:
        formula: The chemical formula.
        oxi: Whether the elements carry oxidation states, in which case the
            oxidation number is added and the ionic radius of that state is
            used.

    Returns:
        The CIF text of the block.
    """
    return get_atomic_props_block(Composition(formula), oxi=oxi)


def get_atomic_props_block(composition: Composition, oxi: bool = False) -> str:
    """Build the atom-type properties block of a composition.

    Args:
        composition: The composition.
        oxi: Whether the elements carry oxidation states, in which case the
            oxidation number is added and the ionic radius of that state is
            used.

    Returns:
        The CIF text of the block.
    """

    def _format(val) -> str:
        return f"{float(val): .4f}"

    def _format_X(elem) -> str:
        if math.isnan(elem.X) and str(elem) in ALLEN_ELECTRONEGATIVITY:
            return ALLEN_ELECTRONEGATIVITY[str(elem)]
        return _format(elem.X)

    def _format_radius(elem) -> str:
        if elem.atomic_radius is None and str(elem) in NOBLE_VDW_RADII:
            return NOBLE_VDW_RADII[str(elem)]
        return _format(elem.atomic_radius)

    props = {
        str(el): (_format_X(el), _format_radius(el), _format(el.average_ionic_radius))
        for el in sorted(composition.elements)
    }

    data = {}
    data["_atom_type_symbol"] = list(props)
    data["_atom_type_electronegativity"] = [v[0] for v in props.values()]
    data["_atom_type_radius"] = [v[1] for v in props.values()]
    # use the average ionic radius
    data["_atom_type_ionic_radius"] = [v[2] for v in props.values()]

    loop_vals = list(ATOM_TYPE_HEADERS)

    if oxi:
        symbol_to_oxinum = {
            str(el): (float(el.oxi_state), _format(el.ionic_radius))
            for el in sorted(composition.elements)
        }
        data["_atom_type_oxidation_number"] = [v[0] for v in symbol_to_oxinum.values()]
        # if we know the oxidation state of the element, use the ionic radius
        # for the given oxidation state
        data["_atom_type_ionic_radius"] = [v[1] for v in symbol_to_oxinum.values()]
        loop_vals.append("_atom_type_oxidation_number")

    loops = [loop_vals]

    return str(CifBlock(data, loops, "")).replace("data_\n", "")


def replace_symmetry_operators(cif_str: str, space_group_symbol: str) -> str:
    """Replace the identity-only symmetry loop with the full operations of a
    space group.

    Args:
        cif_str: The CIF text; its symmetry loop must hold the single
            operation ``1 'x, y, z'``.
        space_group_symbol: The Hermann-Mauguin symbol of the space group.

    Returns:
        The updated CIF text.
    """
    symmops = SpaceGroup(space_group_symbol).symmetry_ops

    ops = [op.as_xyz_str() for op in symmops]
    data = {}
    data["_symmetry_equiv_pos_site_id"] = [f"{i}" for i in range(1, len(ops) + 1)]
    data["_symmetry_equiv_pos_as_xyz"] = ops

    loops = [["_symmetry_equiv_pos_site_id", "_symmetry_equiv_pos_as_xyz"]]
    symm_block = str(CifBlock(data, loops, "")).replace("data_\n", "")

    pattern = (
        r"(loop_\n_symmetry_equiv_pos_site_id\n_symmetry_equiv_pos_as_xyz\n1 'x, y, z')"
    )
    cif_str_updated = re.sub(pattern, symm_block, cif_str)

    return cif_str_updated


def extract_space_group_symbol(cif_str: str) -> str:
    """Extract the value of ``_symmetry_space_group_name_H-M``.

    Args:
        cif_str: The CIF text.

    Returns:
        The space group symbol.

    Raises:
        ValueError: If the tag is not present.
    """
    match = re.search(r"_symmetry_space_group_name_H-M\s+('([^']+)'|(\S+))", cif_str)
    if match:
        return match.group(2) if match.group(2) else match.group(3)
    raise ValueError(f"could not extract space group from:\n{cif_str}")


def extract_numeric_property(
    cif_str: str, prop: str, numeric_type: type = float
) -> Union[float, int]:
    """Extract the value of a numeric CIF tag.

    Args:
        cif_str: The CIF text.
        prop: The tag to look up.
        numeric_type: The type to convert the value to.

    Returns:
        The value.

    Raises:
        ValueError: If the tag is not present.
    """
    match = re.search(rf"{prop}\s+([.0-9]+)", cif_str)
    if match:
        return numeric_type(match.group(1))
    raise ValueError(f"could not find {prop} in:\n{cif_str}")


def extract_volume(cif_str: str) -> float:
    """Extract the value of ``_cell_volume``.

    Args:
        cif_str: The CIF text.

    Returns:
        The cell volume.
    """
    return extract_numeric_property(cif_str, "_cell_volume")


def extract_formula_units(cif_str: str) -> int:
    """Extract the value of ``_cell_formula_units_Z``.

    Args:
        cif_str: The CIF text.

    Returns:
        The number of formula units.
    """
    return extract_numeric_property(cif_str, "_cell_formula_units_Z", numeric_type=int)


def extract_data_formula(cif_str: str) -> str:
    """Extract the formula that follows ``data_``.

    Args:
        cif_str: The CIF text.

    Returns:
        The formula.

    Raises:
        ValueError: If there is no ``data_`` block name.
    """
    match = re.search(r"data_([A-Za-z0-9]+)\n", cif_str)
    if match:
        return match.group(1)
    raise ValueError(f"could not find data_ in:\n{cif_str}")


def extract_formula_nonreduced(cif_str: str) -> str:
    """Extract the value of ``_chemical_formula_sum``.

    Args:
        cif_str: The CIF text.

    Returns:
        The formula.

    Raises:
        ValueError: If the tag is not present.
    """
    match = re.search(r"_chemical_formula_sum\s+('([^']+)'|(\S+))", cif_str)
    if match:
        return match.group(2) if match.group(2) else match.group(3)
    raise ValueError(f"could not extract _chemical_formula_sum value from:\n{cif_str}")


def semisymmetrize_cif(cif_str: str) -> str:
    """Drop every symmetry operation but the identity.

    Args:
        cif_str: The CIF text.

    Returns:
        The CIF text with a single ``1 'x, y, z'`` operation.
    """
    return re.sub(
        r"(_symmetry_equiv_pos_as_xyz\n)(.*?)(?=\n(?:\S| \S))",
        r"\1  1  'x, y, z'",
        cif_str,
        flags=re.DOTALL,
    )


def replace_data_formula_with_nonreduced_formula(cif_str: str) -> str:
    """Rewrite the ``data_`` block name with the non-reduced formula.

    Args:
        cif_str: The CIF text.

    Returns:
        The updated CIF text.

    Raises:
        ValueError: If ``_chemical_formula_sum`` is not present.
    """
    pattern = r"_chemical_formula_sum\s+(.+)\n"
    pattern_2 = r"(data_)(.*?)(\n)"
    match = re.search(pattern, cif_str)
    if match:
        chemical_formula = match.group(1)
        chemical_formula = chemical_formula.replace("'", "").replace(" ", "")

        modified_cif = re.sub(pattern_2, r"\1" + chemical_formula + r"\3", cif_str)

        return modified_cif
    else:
        raise ValueError(f"Chemical formula not found {cif_str}")


def add_atomic_props_block(cif_str: str, oxi: bool = False) -> str:
    """Insert the atom-type properties block before the space group tag.

    The block is put first among the scalar tags because the atomic properties
    are the first thing the model must learn to associate with the
    composition, since they determine so much of what follows in the file.

    Args:
        cif_str: The CIF text, with a ``_chemical_formula_sum`` tag.
        oxi: Whether the elements carry oxidation states.

    Returns:
        The updated CIF text.

    Raises:
        ValueError: If the space group tag is not present.
    """
    comp = Composition(extract_formula_nonreduced(cif_str))

    block = get_atomic_props_block(composition=comp, oxi=oxi)

    match = re.search(r"_symmetry_space_group_name_H-M", cif_str)

    if match:
        start_pos = match.start()
        return cif_str[:start_pos] + block + "\n" + cif_str[start_pos:]
    else:
        raise ValueError(f"Pattern not found: {cif_str}")


def remove_atom_props_block(cif: str) -> str:
    """Remove the atom-type properties block that follows ``data_``.

    Args:
        cif: The CIF text.

    Returns:
        The updated CIF text.
    """
    pattern = re.compile(
        r"(data_[^\n]*\n)loop_[\s\S]*?(_symmetry_space_group_name_H-M)", re.MULTILINE
    )
    return re.sub(pattern, r"\1\2", cif)


def round_numbers(cif_str: str, decimal_places: int = 4) -> str:
    """Round every floating point number to a number of decimal places.

    Numbers that already have at most ``decimal_places`` digits are left as
    they are.

    Args:
        cif_str: The CIF text.
        decimal_places: The number of decimal places to keep.

    Returns:
        The updated CIF text.
    """

    # It also matches numbers in scientific notation
    pattern = r"[-+]?\d*\.\d+([eE][-+]?\d+)?"

    def round_number(match):
        number_str = match.group()
        number = float(number_str)
        # Check if number of digits after decimal point is less than
        # 'decimal_places'
        if len(number_str.split(".")[-1]) <= decimal_places:
            return number_str
        rounded = round(number, decimal_places)
        return format(rounded, ".{}f".format(decimal_places))

    return re.sub(pattern, round_number, cif_str)


def bond_length_reasonableness_score(
    cif_str: str, tolerance: float = 0.32, h_factor: float = 2.5
) -> float:
    """Score how reasonable the bond lengths of a structure are.

    A bond whose length is more than ``tolerance`` shorter or longer than the
    sum of the atomic radii does not count. Bonds involving hydrogen only
    need to be shorter than ``h_factor`` times that sum.

    Args:
        cif_str: The CIF text.
        tolerance: Relative deviation from the expected length that is still
            accepted.
        h_factor: Upper bound on the length ratio for hydrogen bonds.

    Returns:
        The fraction of counted bonds that are reasonable; ``nan`` for a
        structure without bonds.
    """
    structure = Structure.from_str(cif_str, fmt="cif")
    crystal_nn = CrystalNN()

    min_ratio = 1 - tolerance
    max_ratio = 1 + tolerance

    # calculate the score based on bond lengths and covalent radii
    score = 0
    bond_count = 0
    for i, site in enumerate(structure):
        bonded_sites = crystal_nn.get_nn_info(structure, i)
        for connected_site_info in bonded_sites:
            j = connected_site_info["site_index"]
            if i == j:  # skip if they're the same site
                continue
            connected_site = connected_site_info["site"]
            bond_length = site.distance(connected_site)

            is_hydrogen_bond = "H" in [site.specie.symbol, connected_site.specie.symbol]

            electronegativity_diff = abs(site.specie.X - connected_site.specie.X)
            # According to the Pauling scale, a difference below 1.7 means a
            # predominantly covalent bond; 1.7 or above, a significant ionic
            # character.
            if electronegativity_diff >= 1.7:
                # use ionic radii
                if site.specie.X < connected_site.specie.X:
                    expected_length = (
                        site.specie.average_cationic_radius
                        + connected_site.specie.average_anionic_radius
                    )
                else:
                    expected_length = (
                        site.specie.average_anionic_radius
                        + connected_site.specie.average_cationic_radius
                    )
            else:
                expected_length = (
                    site.specie.atomic_radius + connected_site.specie.atomic_radius
                )

            bond_ratio = bond_length / expected_length

            # penalize bond lengths that are too short or too long; check if
            # the bond involves hydrogen and adjust tolerance accordingly
            if is_hydrogen_bond:
                if bond_ratio < h_factor:
                    score += 1
            else:
                if min_ratio < bond_ratio < max_ratio:
                    score += 1

            bond_count += 1

    normalized_score = score / bond_count

    return normalized_score


def is_space_group_consistent(cif_str: str) -> bool:
    """Check the stated space group against the one detected in the structure.

    Args:
        cif_str: The CIF text.

    Returns:
        Whether both space group symbols are equal.
    """
    structure = Structure.from_str(cif_str, fmt="cif")
    cif_data = CifParser.from_str(cif_str).as_dict()

    # Extract the stated space group from the CIF file
    first_key = list(cif_data.keys())[0]
    stated_space_group = cif_data[first_key]["_symmetry_space_group_name_H-M"]

    # Analyze the symmetry of the structure
    spacegroup_analyzer = SpacegroupAnalyzer(structure, symprec=0.1)

    # Check if the detected space group matches the stated space group
    detected_space_group = spacegroup_analyzer.get_space_group_symbol()

    # A symbol may be written with a space ("P 1") and reported without ("P1").
    return stated_space_group.replace(" ", "") == detected_space_group.replace(" ", "")


def is_formula_consistent(cif_str: str) -> bool:
    """Check that the block name, the formula sum and the structural formula
    reduce to the same formula.

    Args:
        cif_str: The CIF text.

    Returns:
        Whether the three formulas agree.
    """
    cif_data = CifParser.from_str(cif_str).as_dict()
    block = cif_data[list(cif_data.keys())[0]]

    formula_data = Composition(extract_data_formula(cif_str))
    formula_sum = Composition(block["_chemical_formula_sum"])
    formula_structural = Composition(block["_chemical_formula_structural"])

    return (
        formula_data.reduced_formula == formula_sum.reduced_formula
        and formula_sum.reduced_formula == formula_structural.reduced_formula
    )


def is_atom_site_multiplicity_consistent(cif_str: str) -> bool:
    """Check the atom counts of the formula sum against the atom sites.

    Args:
        cif_str: The CIF text.

    Returns:
        Whether the atoms counted with their multiplicities equal the
        formula sum.
    """
    cif_data = CifParser.from_str(cif_str).as_dict()
    block = cif_data[list(cif_data.keys())[0]]

    # Convert the formula sum into a dictionary
    expected_atoms = Composition(block["_chemical_formula_sum"]).as_dict()

    # Count the atoms provided in the _atom_site_type_symbol section
    actual_atoms = {}
    has_sites = "_atom_site_type_symbol" in block
    has_multiplicity = "_atom_site_symmetry_multiplicity" in block
    if has_sites and has_multiplicity:
        for atom_type, multiplicity in zip(
            block["_atom_site_type_symbol"], block["_atom_site_symmetry_multiplicity"]
        ):
            actual_atoms[atom_type] = actual_atoms.get(atom_type, 0) + int(multiplicity)

    return expected_atoms == actual_atoms


def is_sensible(
    cif_str: str,
    length_lo: float = 0.5,
    length_hi: float = 1000.0,
    angle_lo: float = 10.0,
    angle_hi: float = 170.0,
) -> bool:
    """Check that the cell lengths and angles lie within plausible ranges.

    Args:
        cif_str: The CIF text.
        length_lo: Smallest accepted cell length.
        length_hi: Largest accepted cell length.
        angle_lo: Smallest accepted cell angle, in degrees.
        angle_hi: Largest accepted cell angle, in degrees.

    Returns:
        Whether every length and angle is in range.
    """
    cell_length_pattern = re.compile(r"_cell_length_[abc]\s+([\d\.]+)")
    cell_angle_pattern = re.compile(r"_cell_angle_(alpha|beta|gamma)\s+([\d\.]+)")

    for length_str in cell_length_pattern.findall(cif_str):
        length = float(length_str)
        if length < length_lo or length > length_hi:
            return False

    for _, angle_str in cell_angle_pattern.findall(cif_str):
        angle = float(angle_str)
        if angle < angle_lo or angle > angle_hi:
            return False

    return True


def is_valid(cif_str: str, bond_length_acceptability_cutoff: float = 1.0) -> bool:
    """Check that a CIF describes a valid, consistent structure.

    The formulas, the atom site multiplicities and the space group must be
    consistent, the cell must be plausible, and the bond length score must
    reach ``bond_length_acceptability_cutoff``.

    Args:
        cif_str: The CIF text.
        bond_length_acceptability_cutoff: Lowest accepted bond length score.

    Returns:
        Whether the CIF is valid.
    """
    if not is_sensible(cif_str):
        return False
    if not is_formula_consistent(cif_str):
        return False
    if not is_atom_site_multiplicity_consistent(cif_str):
        return False
    bond_length_score = bond_length_reasonableness_score(cif_str)
    if bond_length_score < bond_length_acceptability_cutoff:
        return False
    if not is_space_group_consistent(cif_str):
        return False
    return True
