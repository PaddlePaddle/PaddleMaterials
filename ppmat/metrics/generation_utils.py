# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The structure matcher, reference dataset format, energy entries, energy above
# hull and relaxation RMSD below follow the MatterGen evaluator at
# https://github.com/microsoft/mattergen/tree/92423660a8bd70e83679086e88f88596d484dc16
# Copyright (c) Microsoft Corporation. Licensed under the MIT License.

"""Helpers for the stable, unique and novel (S.U.N.) generation metrics."""

from __future__ import annotations

import gzip
import os
import pickle
import re
import shutil
import tempfile
import weakref
from collections import defaultdict
from itertools import combinations

import lmdb
import numpy as np
from monty.json import MontyDecoder
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.analysis.structure_analyzer import oxide_type
from pymatgen.analysis.structure_matcher import OrderDisorderElementComparator
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# Largest normalized displacement accepted when aligning a structure with its
# relaxed counterpart.
MAX_RMSD = 0.5


class DisorderedStructureMatcher(StructureMatcher):
    """Match ordered structures, also as approximations of substitutional alloys.

    Two ordered structures match if they match directly, or if they match after
    elements of the first structure that may substitute each other under the
    modified Hume-Rothery rule are replaced by partial occupancies.
    """

    def __init__(
        self,
        ltol=0.2,
        stol=0.3,
        angle_tol=5.0,
        primitive_cell=True,
        scale=True,
        attempt_supercell=True,
        allow_subset=True,
        relative_radius_difference_threshold=0.3,
        electronegativity_difference_threshold=1.0,
        reduced_formula_atol=1e-2,
        reduced_formula_rtol=1e-1,
    ):
        super().__init__(
            ltol=ltol,
            stol=stol,
            angle_tol=angle_tol,
            primitive_cell=primitive_cell,
            allow_subset=allow_subset,
            attempt_supercell=attempt_supercell,
            scale=scale,
            comparator=OrderDisorderElementComparator(),
        )
        self.relative_radius_difference_threshold = relative_radius_difference_threshold
        self.electronegativity_difference_threshold = (
            electronegativity_difference_threshold
        )
        self.ordered_structurematcher = StructureMatcher(
            ltol=ltol,
            stol=stol,
            angle_tol=angle_tol,
            primitive_cell=primitive_cell,
            scale=scale,
        )
        self.reduced_formula_atol = reduced_formula_atol
        self.reduced_formula_rtol = reduced_formula_rtol

    def fit(self, structure_1, structure_2):
        structure_1 = structure_1.copy()
        structure_1.remove_oxidation_states()
        structure_2 = structure_2.copy()
        structure_2.remove_oxidation_states()
        if structure_1 == structure_2:
            return True

        if structure_1.is_ordered and structure_2.is_ordered:
            if (
                structure_1.composition.reduced_formula
                != structure_2.composition.reduced_formula
            ):
                return False
            if self.ordered_structurematcher.fit(structure_1, structure_2):
                return True
            structure_1, can_be_disordered = try_make_structure_disordered(
                structure_1,
                self.relative_radius_difference_threshold,
                self.electronegativity_difference_threshold,
            )
            if can_be_disordered:
                return super().fit(structure_1, structure_2)
            return False

        if not structure_1.composition.fractional_composition.almost_equals(
            structure_2.composition.fractional_composition,
            atol=self.reduced_formula_atol,
            rtol=self.reduced_formula_rtol,
        ):
            return False
        return super().fit(structure_1, structure_2)


def get_cliques_out_of_list_of_pairs(pairs):
    """Merge pairs of mutually substitutable elements into groups."""
    cliques = [[]]
    for pair in pairs:
        previously_appended_to_group = None
        for i, group in enumerate(cliques):
            if pair[0] in group or pair[1] in group:
                if previously_appended_to_group is not None:
                    cliques[previously_appended_to_group].extend(group)
                    cliques[i] = []
                else:
                    cliques[i].extend(pair)
                    previously_appended_to_group = i
        if previously_appended_to_group is None:
            cliques.append(pair)
    return [list(set(group)) for group in cliques if len(group) > 0]


def make_structure_disordered(structure, substitution):
    """Replace each group of substitutable elements by partial occupancies."""
    disordered_structure = structure.copy()
    disordered_structure.remove_oxidation_states()
    atomic_fractions = {
        str(species): disordered_structure.composition.get_atomic_fraction(str(species))
        for species in list(disordered_structure.composition)
    }
    for substitution_clique in substitution:
        clique_fractions = {
            species: atomic_fractions[str(species)] for species in substitution_clique
        }
        total_fraction = sum(clique_fractions.values())
        clique_fractions = {
            species: fraction / total_fraction
            for species, fraction in clique_fractions.items()
        }
        disordered_structure.replace_species(
            {
                str(species): "".join(
                    str(other) + str(clique_fractions[other])
                    for other in substitution_clique
                )
                for species in substitution_clique
            }
        )
    return disordered_structure


def do_elements_substitute(
    element_1,
    element_2,
    relative_radius_difference_threshold=0.3,
    electronegativity_difference_threshold=1.0,
):
    """Modified Hume-Rothery rule used by MatterGen."""
    relative_atomic_radius_difference = abs(
        element_1.atomic_radius - element_2.atomic_radius
    ) / np.mean([element_1.atomic_radius, element_2.atomic_radius])
    electronegativity_difference = abs(element_1.X - element_2.X)
    return (
        relative_atomic_radius_difference <= relative_radius_difference_threshold
        and electronegativity_difference <= electronegativity_difference_threshold
    )


def try_make_structure_disordered(
    structure,
    relative_radius_difference_threshold=0.3,
    electronegativity_difference_threshold=1.0,
):
    """Return the alloy approximation of a structure, if one exists."""
    structure_copy = structure.copy()
    structure_copy.remove_oxidation_states()
    substitutional_pairs = [
        [element_1, element_2]
        for element_1, element_2 in combinations(list(structure_copy.composition), 2)
        if do_elements_substitute(
            element_1,
            element_2,
            relative_radius_difference_threshold,
            electronegativity_difference_threshold,
        )
    ]
    if not substitutional_pairs:
        return structure, False
    substitution = get_cliques_out_of_list_of_pairs(substitutional_pairs)
    return make_structure_disordered(structure, substitution), True


def build_structure_matcher(name):
    if name == "disordered":
        return DisorderedStructureMatcher()
    if name == "ordered":
        return StructureMatcher()
    raise ValueError(
        f"structure_matcher must be 'disordered' or 'ordered', not {name}."
    )


def reduced_formula(structure):
    structure = structure.copy()
    structure.remove_oxidation_states()
    return structure.composition.reduced_formula


def _group_structure_indices_by_reduced_formula(structures):
    """Group indices by reduced formula without modifying the input structures."""
    groups = defaultdict(list)
    for index, structure in enumerate(structures):
        groups[reduced_formula(structure)].append(index)
    return groups


def get_unique_mask(structures, structure_matcher):
    """Mark the first structure of each set of matching structures as unique."""
    groups = _group_structure_indices_by_reduced_formula(structures)

    mask = np.zeros(len(structures), dtype=bool)
    for indices in groups.values():
        unique_indices = []
        for index in indices:
            if not any(
                structure_matcher.fit(structures[index], structures[unique_index])
                for unique_index in unique_indices
            ):
                unique_indices.append(index)
        mask[unique_indices] = True
    return mask


def get_novel_mask(structures, reference, structure_matcher):
    """Mark structures without a match of the same reduced formula in reference."""
    groups = _group_structure_indices_by_reduced_formula(structures)

    mask = np.ones(len(structures), dtype=bool)
    for formula, indices in groups.items():
        reference_structures = [
            entry.structure for entry in reference.entries_by_reduced_formula(formula)
        ]
        for index in indices:
            mask[index] = not any(
                structure_matcher.fit(structures[index], reference_structure)
                for reference_structure in reference_structures
            )
    return mask


def get_computed_entry(structure, energy, energy_correction_scheme):
    """Build a corrected entry from a relaxed structure and its total energy.

    The INCAR and POTCAR settings of ``MPRelaxSet`` stand in for a VASP run, so
    that the corrections of the reference dataset can be applied to MLFF energies.
    """
    from pymatgen.io.vasp.sets import MPRelaxSet

    mp_set = MPRelaxSet(
        structure,
        user_incar_settings={"KSPACING": 0.5},
        user_kpoints_settings=None,
    )
    potcar_symbols = [f"PBE {symbol}" for symbol in mp_set.potcar_symbols]
    incar = mp_set.incar
    hubbards = _get_hubbards(potcar_symbols, incar)
    is_hubbard = len(hubbards) > 0 and sum(hubbards.values()) > 1e-8
    entry = ComputedStructureEntry.from_dict(
        {
            "correction": 0.0,
            "composition": structure.composition,
            "energy": energy,
            "parameters": {
                "is_hubbard": is_hubbard,
                "hubbards": hubbards,
                "run_type": "GGA+U" if is_hubbard else "GGA",
                "potcar_symbols": potcar_symbols,
            },
            "data": {
                "oxide_type": oxide_type(structure),
                "aspherical": incar.get("LASPH", False),
            },
            "structure": structure,
        }
    )
    energy_correction_scheme.process_entry(entry)
    return entry


def _get_hubbards(potcar_symbols, incar):
    if not incar.get("LDAU", False):
        return {}
    symbols = [re.split(r"_", symbol.split()[1])[0] for symbol in potcar_symbols]
    us = incar.get("LDAUU", [])
    js = incar.get("LDAUJ", [])
    if len(js) != len(us):
        js = [0] * len(us)
    if len(us) == len(symbols):
        return {symbol: u - j for symbol, u, j in zip(symbols, us, js)}
    if sum(us) == 0 and sum(js) == 0:
        return {}
    raise ValueError("Length of U value parameters and atomic symbols are mismatched")


def get_energy_above_hull(entries, reference):
    """Energy above the reference convex hull per atom (eV/atom)."""
    groups = defaultdict(list)
    for index, entry in enumerate(entries):
        groups[entry.composition.chemical_system].append(index)

    energy_above_hull = np.zeros(len(entries))
    for chemsys, indices in groups.items():
        elements = chemsys.split("-")
        reference_entries = [
            reference_entry
            for size in range(1, len(elements) + 1)
            for subsystem in combinations(elements, size)
            for reference_entry in reference.entries_by_chemsys(
                "-".join(sorted(subsystem))
            )
            if not np.isnan(reference_entry.energy)
        ]
        if not reference_entries:
            raise ValueError(f"No reference data for {chemsys}.")
        phase_diagram = PhaseDiagram(reference_entries)
        for index in indices:
            energy_above_hull[index] = phase_diagram.get_e_above_hull(
                entries[index], allow_negative=True
            )
    return energy_above_hull


class RMSDStructureMatcher(StructureMatcher):
    """Looser matcher that aligns a structure with its relaxed counterpart."""

    def __init__(self):
        super().__init__(
            ltol=0.5,
            stol=MAX_RMSD,
            angle_tol=10,
            primitive_cell=True,
            scale=False,
            attempt_supercell=True,
            allow_subset=False,
        )


def compute_rmsd_angstrom(relaxed_structure, structure):
    """Root-mean-square atomic displacement (angstrom) during relaxation."""
    structure = (
        SpacegroupAnalyzer(structure)
        .get_refined_structure()
        .get_primitive_structure()
        .get_reduced_structure(reduction_algo="LLL")
    )
    match = RMSDStructureMatcher().get_rms_dist(relaxed_structure, structure)
    params = (
        np.array(relaxed_structure.lattice.parameters)
        + np.array(structure.lattice.parameters)
    ) / 2
    average_lattice = Lattice.from_parameters(*params)
    # StructureMatcher normalizes distances by (V/atom)^(1/3).
    normalization = (len(relaxed_structure) / average_lattice.volume) ** (1 / 3)
    if match is None:
        return MAX_RMSD / normalization
    return match[0] / normalization


class ReferenceDataset:
    """Read-only access to a MatterGen reference dataset in LMDB format.

    ``path`` is a gzip-compressed LMDB file such as the official
    ``reference_MP2020correction.gz``, which is decompressed into a temporary
    directory, or an already decompressed LMDB file. Entries are stored as
    pickles, so only trusted files should be read.
    """

    def __init__(self, path):
        path = os.fspath(path)
        tmpdir = None
        lmdb_path = path
        try:
            if path.endswith(".gz"):
                tmpdir = tempfile.mkdtemp(prefix="ppmat_reference_")
                lmdb_path = os.path.join(tmpdir, os.path.basename(path)[:-3])
                with gzip.open(path, "rb") as source, open(lmdb_path, "wb") as target:
                    shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
            self._env = lmdb.open(
                lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
        except BaseException:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        weakref.finalize(self, _close_reference, self._env, tmpdir)

        with self._env.begin() as txn:
            self.name = _lmdb_get(txn, "name")
            self._lengths = {
                chemsys: {
                    formula: _lmdb_get(txn, f"{chemsys}.{formula}.length")
                    for formula in _lmdb_get(txn, f"{chemsys}.reduced_formulas")
                }
                for chemsys in _lmdb_get(txn, "chemical_systems")
            }
        self._chemsys_by_formula = {
            formula: chemsys
            for chemsys, lengths in self._lengths.items()
            for formula in lengths
        }

    def entries_by_chemsys(self, chemsys):
        return [
            entry
            for formula in self._lengths.get(chemsys, {})
            for entry in self._read(chemsys, formula)
        ]

    def entries_by_reduced_formula(self, formula):
        chemsys = self._chemsys_by_formula.get(formula)
        if chemsys is None:
            return []
        return self._read(chemsys, formula)

    def _read(self, chemsys, formula):
        decoder = MontyDecoder()
        with self._env.begin() as txn:
            return [
                decoder.process_decoded(_lmdb_get(txn, f"{chemsys}.{formula}.{index}"))
                for index in range(self._lengths[chemsys][formula])
            ]


def _lmdb_get(txn, key):
    value = txn.get(key.encode("ascii"))
    if value is None:
        raise KeyError(f"Missing key {key} in reference dataset.")
    return pickle.loads(value)


def _close_reference(env, tmpdir):
    env.close()
    if tmpdir is not None:
        shutil.rmtree(tmpdir, ignore_errors=True)


def supported_elements(reference, elements):
    """Elements with at least one terminal reference entry with finite energy."""
    return {
        element
        for element in elements
        if any(
            not np.isnan(entry.energy)
            for entry in reference.entries_by_chemsys(element)
        )
    }
