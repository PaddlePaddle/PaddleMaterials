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

"""Combined evaluation metric of CrystaLLM."""

import re
from collections import Counter
from collections import OrderedDict
from typing import Any
from typing import Dict
from typing import List

import numpy as np
import pandas as pd
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition
from pymatgen.core import Element
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ppmat.metrics.utils import smact_validity
from ppmat.metrics.utils import structure_validity
from ppmat.utils import logger
from ppmat.utils.cif import check_material_ids
from ppmat.utils.cif import extract_data_formula
from ppmat.utils.cif import extract_space_group_symbol
from ppmat.utils.cif import replace_symmetry_operators


def _first_cif_block(cif_str: str) -> Dict[str, Any]:
    """Return the first data block of a CIF parsed as a dictionary."""
    cif_data = CifParser.from_str(cif_str).as_dict()
    return cif_data[next(iter(cif_data))]


def is_valid_structure(structure: Structure) -> bool:
    """Check the composition and the structure of a crystal structure.

    Args:
        structure (Structure): The structure.

    Returns:
        bool: Whether the composition is charge balanced and the structure
        has no pair of sites closer than 0.5 A and a volume of at least
        0.1 A^3.
    """
    counter = Counter(str(specie) for specie in structure.species)
    symbols = sorted(counter)
    counts = np.array([counter[symbol] for symbol in symbols])
    # smact's Pauling test depends on the order of the elements: the element
    # symbols are sorted alphabetically.
    comp_valid = smact_validity(
        [Element(symbol).Z for symbol in symbols],
        tuple((counts / np.gcd.reduce(counts)).astype(int).tolist()),
    )
    return comp_valid and structure_validity(structure)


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
    block = _first_cif_block(cif_str)

    # Extract the stated space group from the CIF file
    stated_space_group = block["_symmetry_space_group_name_H-M"]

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
    block = _first_cif_block(cif_str)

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
    block = _first_cif_block(cif_str)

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


class CrystaLLMMetric:
    """Validity rate and CSP match rate of generated CIF text.

    The metric is given the results of the sampler, a list of items with the
    keys ``id`` and ``cif``. The text is evaluated as it is; post-processing
    is the job of the sampler's ``post_transforms``.

    For ``valid_rate``, a file stating a space group other than ``P 1`` gets
    the full operations of that group first; it is valid when ``is_valid``
    holds, i.e. the cell is
    sensible, the formulas agree, the atom site multiplicities agree, the
    bond length score is at least 1 and the stated space group is the one
    detected in the structure. A file that raises on any of these counts as
    invalid.

    For ``match_rate`` and ``rms_dist``, the generations are grouped by
    ``id``, each
    generation must be sensible and pass the composition and structure
    validity checks before it is compared with the ground truth of that id
    taken from the ``cif`` column of the CSV; an id matches when at least one
    of its generations matches, and its RMSD is the smallest among the
    matching ones. ``match_rate`` is the fraction of matching ids and
    ``rms_dist`` the mean RMSD of the matching ids.

    Args:
        gt_file_path (str): Path of the CSV file with the ground truth; it
            needs the columns ``material_id``, holding every id once and none
            of them with ``/`` or ``\\``, and ``cif``. A path that does not
            exist is taken from the registered data package.
        stol (float): Site tolerance of the structure matcher.
        angle_tol (float): Angle tolerance of the structure matcher, in
            degrees.
        ltol (float): Lattice tolerance of the structure matcher.
    """

    def __init__(
        self,
        gt_file_path: str,
        stol: float = 0.5,
        angle_tol: float = 10,
        ltol: float = 0.3,
    ):
        if not gt_file_path.endswith(".csv"):
            raise ValueError("gt_file_path should be a CSV file")
        for name, value in [("stol", stol), ("angle_tol", angle_tol), ("ltol", ltol)]:
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} should be a positive number")
        # Imported here to keep the datasets package out of the metrics import.
        from ppmat.datasets.cif_prompt_dataset import resolve_data_path

        gt_file_path = resolve_data_path(gt_file_path)
        self.gt_file_path = gt_file_path
        self.matcher = StructureMatcher(stol=stol, angle_tol=angle_tol, ltol=ltol)
        table = pd.read_csv(gt_file_path)
        missing = {"material_id", "cif"} - set(table.columns)
        if missing:
            raise ValueError(f"{gt_file_path} is missing the columns {sorted(missing)}")
        ids = check_material_ids(table["material_id"], gt_file_path)
        self.gt_cifs = dict(zip(ids, table["cif"]))

    def _is_valid_cif(self, cif: str) -> bool:
        try:
            space_group_symbol = extract_space_group_symbol(cif)
            if space_group_symbol is not None and space_group_symbol != "P 1":
                cif = replace_symmetry_operators(cif, space_group_symbol)
            return bool(is_valid(cif))
        except Exception:
            return False

    def get_valid_rate(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid_flags = [self._is_valid_cif(item["cif"]) for item in results]
        n_valid = sum(valid_flags)
        return {
            "valid_rate": n_valid / len(results),
            "n_valid": n_valid,
            "n_total": len(results),
        }

    def get_match_rate_and_rms(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        gen_cifs: "OrderedDict[str, List[str]]" = OrderedDict()
        for item in results:
            gen_cifs.setdefault(str(item["id"]), []).append(item["cif"])

        rms_dists = []
        for material_id, cifs in gen_cifs.items():
            gt_structure = Structure.from_str(self.gt_cifs[material_id], fmt="cif")
            id_rms_dists = []
            for cif in cifs:
                try:
                    if not is_sensible(cif):
                        continue
                    structure = Structure.from_str(cif, fmt="cif")
                    if not is_valid_structure(structure):
                        continue
                    rms_dist = self.matcher.get_rms_dist(structure, gt_structure)
                    if rms_dist is not None:
                        id_rms_dists.append(rms_dist[0])
                except Exception:
                    continue
            rms_dists.append(min(id_rms_dists) if id_rms_dists else None)

        matched = [rms for rms in rms_dists if rms is not None]
        return {
            "match_rate": len(matched) / len(rms_dists),
            "n_matched": len(matched),
            "rms_dist": float(np.mean(matched)) if matched else None,
        }

    def __call__(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute the metrics of a list of sampled results.

        Args:
            results (List[Dict[str, Any]]): The items returned by the
                sampler; each needs the keys ``id`` and ``cif``.

        Returns:
            Dict[str, Any]: ``valid_rate``, ``n_valid`` and ``n_total`` over
            the generations; ``match_rate``, ``n_matched`` and ``rms_dist``
            over the ids.
        """
        if not isinstance(results, (list, tuple)) or len(results) == 0:
            raise ValueError("results should be a non-empty list of sampled items")
        unknown_ids = set()
        for item in results:
            if not {"id", "cif"} <= set(item):
                raise ValueError("each result should have the keys `id` and `cif`")
            if str(item["id"]) not in self.gt_cifs:
                unknown_ids.add(str(item["id"]))
        if unknown_ids:
            raise ValueError(
                f"could not find IDs {sorted(unknown_ids)} in ground truth"
            )
        metrics = self.get_valid_rate(results)
        logger.info(f"valid: {metrics['n_valid']}/{metrics['n_total']}")
        metrics.update(self.get_match_rate_and_rms(results))
        return metrics
