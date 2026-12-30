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

import gc
import gzip
import pickle
import shutil
from collections import defaultdict
from pathlib import Path

import lmdb
import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry

from ppmat.metrics.sum_utils import DisorderedStructureMatcher
from ppmat.metrics.sum_utils import ReferenceDataset
from ppmat.metrics.sum_utils import get_novel_mask
from ppmat.metrics.sum_utils import get_unique_mask


def _fcc(element):
    return Structure(
        Lattice.from_parameters(
            3.7 / 2**0.5, 3.7 / 2**0.5, 3.7 / 2**0.5, 60, 60, 60
        ),
        [element],
        [[0, 0, 0]],
    )


def _bcc_cu():
    return Structure(Lattice.cubic(3.0), ["Cu", "Cu"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def _write_reference(path, entries):
    groups = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        chemsys = "-".join(
            sorted(element.symbol for element in entry.composition.elements)
        )
        groups[chemsys][entry.composition.reduced_formula].append(entry.as_dict())

    lmdb_path = path.with_suffix("") if path.suffix == ".gz" else path
    with lmdb.open(str(lmdb_path), subdir=False, map_size=1 << 20, lock=False) as env:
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
    if path.suffix == ".gz":
        with lmdb_path.open("rb") as source, gzip.open(path, "wb") as target:
            shutil.copyfileobj(source, target)


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.lmdb.gz"
    _write_reference(
        path,
        [
            ComputedStructureEntry(_fcc("Cu"), -4.0),
            ComputedStructureEntry(_fcc("Au"), -3.0),
        ],
    )
    return ReferenceDataset(path)


@pytest.fixture
def generated():
    charged_cu = _fcc("Cu")
    charged_cu.add_oxidation_state_by_element({"Cu": 1})
    translated_cu = _fcc("Cu")
    translated_cu.translate_sites([0], [0.25, 0.125, 0.3])
    return [
        _fcc("Cu"),
        _fcc("Au"),
        charged_cu,
        _bcc_cu(),
        translated_cu,
        _bcc_cu(),
        _fcc("Pd"),
    ]


@pytest.mark.parametrize(
    "species, expected",
    [
        (["Cu", "Li", "Au"], True),  # Cu connects Li and Au transitively.
        (["Xe", "Cu", "Au"], True),  # Missing Xe radius still permits Cu/Au.
        (["Cu", "Xe", "Au"], False),
    ],
)
def test_disordered_matcher_only_swaps_substitutable_elements(species, expected):
    lattice = Lattice.cubic(8)
    coords = [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0, 0]]
    first, second, third = species
    candidate = Structure(lattice, species, coords)
    other = Structure(lattice, [first, third, second], coords)

    assert not StructureMatcher().fit(candidate, other)
    assert DisorderedStructureMatcher().fit(candidate, other) == expected
    assert candidate.is_ordered and other.is_ordered


def test_unique_mask_keeps_first_matches_across_interleaved_formula_groups(generated):
    mask = get_unique_mask(generated, DisorderedStructureMatcher())

    np.testing.assert_array_equal(mask, [True, True, False, True, False, False, True])
    assert mask.dtype == np.bool_
    # Formula normalization must not mutate the supplied oxidation states.
    assert generated[2][0].specie.oxi_state == 1


def test_novel_mask_matches_reference_without_deduplicating_generated_polymorphs(
    generated, reference
):
    mask = get_novel_mask(generated, reference, DisorderedStructureMatcher())

    np.testing.assert_array_equal(mask, [False, False, False, True, False, True, True])
    assert mask.dtype == np.bool_
    assert generated[2][0].specie.oxi_state == 1


class _DirectionalMatcher:
    """Use a one-way relation to catch reversed candidate/reference arguments."""

    def fit(self, candidate, other):
        return len(candidate) >= len(other)


@pytest.mark.parametrize(
    ("multipliers", "expected"),
    [
        ([1, 2], [True, False]),
        ([2, 1], [True, True]),
    ],
)
def test_unique_mask_fits_each_candidate_against_earlier_unique_structures(
    multipliers, expected
):
    structures = [_fcc("Cu") * [multiplier, 1, 1] for multiplier in multipliers]

    mask = get_unique_mask(structures, _DirectionalMatcher())

    np.testing.assert_array_equal(mask, expected)


def test_novel_mask_fits_candidates_against_reference_structures(tmp_path):
    path = tmp_path / "reference.lmdb"
    _write_reference(
        path,
        [ComputedStructureEntry(_fcc("Cu") * [2, 1, 1], -8.0)],
    )
    reference = ReferenceDataset(path)

    mask = get_novel_mask(
        [_fcc("Cu"), _fcc("Cu") * [2, 1, 1]], reference, _DirectionalMatcher()
    )

    np.testing.assert_array_equal(mask, [True, False])


def test_empty_generated_set_has_empty_boolean_masks(reference):
    matcher = DisorderedStructureMatcher()

    for mask in (
        get_unique_mask([], matcher),
        get_novel_mask([], reference, matcher),
    ):
        assert mask.shape == (0,)
        assert mask.dtype == np.bool_


@pytest.mark.parametrize("suffix", [".lmdb", ".lmdb.gz"])
def test_reference_dataset_releases_owned_resources_when_discarded(tmp_path, suffix):
    path = tmp_path / f"reference{suffix}"
    copper = _fcc("Cu")
    _write_reference(path, [ComputedStructureEntry(copper, -4.0)])
    reference = ReferenceDataset(path)
    entry = reference.entries_by_reduced_formula("Cu")[0]
    assert entry.structure == copper
    assert entry.energy == -4.0
    env = reference._env
    loaded_path = Path(env.path())

    del reference
    gc.collect()

    with pytest.raises(lmdb.Error, match="closed"):
        env.begin()
    assert path.is_file()
    if suffix == ".lmdb.gz":
        assert not loaded_path.parent.exists()
    else:
        assert loaded_path.is_file()
    # Closing a direct reference must allow the original input to be reopened.
    reloaded = ReferenceDataset(path)
    assert reloaded.entries_by_chemsys("Cu")[0].energy == -4.0
