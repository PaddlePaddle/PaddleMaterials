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

"""Label and cache behaviour of ``MPtrjDataset``.

The default path must keep the MP2020-corrected ``energy_per_atom`` used by
CHGNet; only an explicit ``energy_source`` switches to
``row_data[energy_source] / natoms`` (used by MACE-MP-0).  Both paths must give
the same result on a freshly built cache and on a cache hit.
"""

import json

import numpy as np
import paddle
import pytest
from pymatgen.core import Lattice
from pymatgen.core import Structure

from ppmat.datasets.mptrj_dataset import MPTrjDataset

BUILD_STRUCTURE_CFG = {
    "format": "dict",
    "primitive": False,
    "niggli": False,
    "num_cpus": 1,
}


def _write_dataset(tmp_path):
    structure = Structure(
        Lattice.cubic(4.2),
        ["Mg", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    ).as_dict()
    frames = {}
    for i in range(2):
        frames[f"task-0-{i}"] = {
            "structure": structure,
            "uncorrected_total_energy": -12.0 - i,
            "corrected_total_energy": -11.5 - i,
            "energy_per_atom": -5.75 - 0.5 * i,
            "force": [[0.1 + i, 0.0, 0.0], [0.0, -0.1 - i, 0.0]],
            "stress": [[1.0 + i, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            "magmom": [0.0, 0.0],
        }
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps({"mp-1": frames}))
    return path


def _dataset(path, cache_path, energy_source=None, property_names=None):
    return MPTrjDataset(
        path=str(path),
        property_names=property_names or ["energy_per_atom", "force", "stress"],
        build_structure_cfg=BUILD_STRUCTURE_CFG,
        build_graph_cfg=None,
        cache_path=str(cache_path),
        filter_unvalid=False,
        energy_source=energy_source,
    )


def test_default_energy_label_is_stored_energy_per_atom(tmp_path):
    path = _write_dataset(tmp_path)
    ds = _dataset(path, tmp_path / "cache_default")
    assert len(ds) == 2
    for i in range(2):
        item = ds[i]
        np.testing.assert_allclose(
            item["energy_per_atom"], [-5.75 - 0.5 * i], atol=1e-6
        )
        np.testing.assert_allclose(
            item["force"],
            [[0.1 + i, 0.0, 0.0], [0.0, -0.1 - i, 0.0]],
            atol=1e-6,
        )
        # stress is stored as [1, 3, 3] with the raw kBar values; the -0.1
        # conversion is applied by the dataset transforms in the configs.
        np.testing.assert_allclose(
            np.asarray(item["stress"]).reshape(3, 3),
            [[1.0 + i, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            atol=1e-6,
        )


def test_explicit_energy_source_uses_raw_total_energy_per_atom(tmp_path):
    path = _write_dataset(tmp_path)
    ds = _dataset(
        path,
        tmp_path / "cache_uncorrected",
        energy_source="uncorrected_total_energy",
    )
    for i in range(2):
        item = ds[i]
        np.testing.assert_allclose(
            item["energy_per_atom"], [(-12.0 - i) / 2], atol=1e-6
        )
        np.testing.assert_allclose(
            item["force"],
            [[0.1 + i, 0.0, 0.0], [0.0, -0.1 - i, 0.0]],
            atol=1e-6,
        )


def test_energy_source_and_cache_hit_match_fresh_cache(tmp_path):
    path = _write_dataset(tmp_path)
    cache = tmp_path / "shared_cache"
    fresh = _dataset(
        path, cache, energy_source="uncorrected_total_energy"
    )
    hit = _dataset(path, cache, energy_source="uncorrected_total_energy")
    other_fresh = _dataset(
        path, tmp_path / "other_cache", energy_source="uncorrected_total_energy"
    )
    assert hit.cache_exists is True
    for i in range(2):
        for key in ("energy_per_atom", "force", "stress"):
            a = fresh[i][key]
            b = hit[i][key]
            c = other_fresh[i][key]
            np.testing.assert_allclose(a, b, atol=0)
            np.testing.assert_allclose(a, c, atol=0)


def test_missing_energy_source_raises(tmp_path):
    path = _write_dataset(tmp_path)
    ds = _dataset(
        path,
        tmp_path / "cache_missing_source",
        energy_source="not_a_field",
    )
    with pytest.raises(KeyError):
        ds[0]
