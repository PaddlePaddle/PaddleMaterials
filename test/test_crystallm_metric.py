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

"""Tests for the CrystaLLM post-processing transform and metric."""

import textwrap

import pytest
import yaml
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.symmetry.groups import SpaceGroup

from ppmat.datasets.transform import CIFPostProcess
from ppmat.datasets.transform import build_post_transforms
from ppmat.metrics import CrystaLLMMetric
from ppmat.metrics import build_metric
from ppmat.metrics.crystallm_metric import is_valid_structure

# CsBr in the format the model was trained on: atom-type properties block,
# the identity operation only, four decimals. Stating the full operations of
# P4/mmm instead of the identity gives ``CIF_P4_MMM``, which passes every
# check of ``is_valid``.
CIF_IDENTITY_ONLY = textwrap.dedent(
    """\
    data_Cs1Br1
    loop_
    _atom_type_symbol
    _atom_type_electronegativity
    _atom_type_radius
    _atom_type_ionic_radius
    Cs 0.7900 2.6700 1.8100
    Br 2.9600 1.2000 1.9600
    _symmetry_space_group_name_H-M P4/mmm
    _cell_length_a 4.6000
    _cell_length_b 4.6000
    _cell_length_c 4.8000
    _cell_angle_alpha 90.0000
    _cell_angle_beta 90.0000
    _cell_angle_gamma 90.0000
    _chemical_formula_structural CsBr
    _chemical_formula_sum 'Cs1 Br1'
    _cell_volume 101.5680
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
    Cs Cs0 1 0.0000 0.0000 0.0000
    Br Br1 1 0.5000 0.5000 0.5000
    """
)
SYMMETRY_OPS_P4_MMM = textwrap.dedent(
    """\
    1 'x, y, -z'
    2 '-y, x, -z'
    3 '-x, y, z'
    4 'y, -x, z'
    5 'x, -y, -z'
    6 '-y, x, z'
    7 '-x, -y, z'
    8 'x, y, z'
    9 'y, x, -z'
    10 '-x, y, -z'
    11 '-y, -x, -z'
    12 '-x, -y, -z'
    13 'y, -x, -z'
    14 '-y, -x, z'
    15 'x, -y, z'
    16 'y, x, z'
    """
)
CIF_P4_MMM = CIF_IDENTITY_ONLY.replace("1 'x, y, z'", SYMMETRY_OPS_P4_MMM.rstrip("\n"))
# Another composition in the same structure type: valid, but no match for
# ``CIF_P4_MMM``.
CIF_OTHER_COMPOSITION = CIF_P4_MMM.replace("Cs", "Rb")
WARNING_LINE = "# WARNING: CrystaLLM could not post-process this file properly!"


ATOM_PROPS_BLOCK = textwrap.dedent(
    """\
    loop_
    _atom_type_symbol
    _atom_type_electronegativity
    _atom_type_radius
    _atom_type_ionic_radius
    Cs 0.7900 2.6700 1.8100
    Br 2.9600 1.2000 1.9600
    """
)


def test_post_process_removes_atom_props_of_identity_only_file():
    out = CIFPostProcess()(
        {"result": [{"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY}]}
    )
    assert out["result"][0]["id"] == "mp-1"
    assert out["result"][0]["gen"] == 0
    # Everything outside the atom-type properties block and the symmetry
    # loop is kept as it is.
    cif = out["result"][0]["cif"]
    head, _, tail = CIF_IDENTITY_ONLY.partition("loop_\n_symmetry_equiv_pos_site_id")
    head = head.replace(ATOM_PROPS_BLOCK, "")
    _, _, sites = tail.partition("_atom_site_type_symbol")
    assert cif.startswith(head)
    assert cif.endswith("_atom_site_type_symbol" + sites)


def test_post_process_replaces_symmetry_operators():
    # ``P 1`` is left alone; any other group gets its full operations.
    p1 = CIF_IDENTITY_ONLY.replace("P4/mmm", "'P 1'")
    out = CIFPostProcess()({"result": [{"id": "mp-1", "gen": 0, "cif": p1}]})
    assert out["result"][0]["cif"] == p1.replace(ATOM_PROPS_BLOCK, "")
    out = CIFPostProcess()(
        {"result": [{"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY}]}
    )
    cif = out["result"][0]["cif"]
    symmetry_loop = cif.split("_symmetry_equiv_pos_as_xyz\n")[1].split("loop_")[0]
    stated_ops = [line.split("'")[1] for line in symmetry_loop.split("\n") if line]
    assert stated_ops == [op.as_xyz_str() for op in SpaceGroup("P4/mmm").symmetry_ops]
    assert "Cs Cs0 1 0.0000 0.0000 0.0000" in cif
    assert "_atom_type_symbol" not in cif
    assert "_cell_length_c 4.8000" in cif


def test_post_process_keeps_bad_text_with_warning():
    bad = "this is not a CIF file\n"
    out = CIFPostProcess()(
        {
            "result": [
                {"id": "mp-1", "gen": 0, "cif": bad},
                {"id": "mp-2", "gen": 0, "cif": ""},
            ]
        }
    )
    assert out["result"][0]["cif"] == WARNING_LINE + "\n" + bad
    assert out["result"][1]["cif"] == WARNING_LINE + "\n"


def test_post_process_built_from_config():
    cfg = [{"__class_name__": "CIFPostProcess", "__init_params__": {}}]
    transform = build_post_transforms(cfg)
    out = transform({"result": [{"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY}]})
    assert (
        out["result"][0]["cif"]
        == CIFPostProcess()(
            {"result": [{"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY}]}
        )["result"][0]["cif"]
    )


def _write_truth_csv(path, rows):
    lines = ["material_id,cif"]
    for material_id, cif in rows:
        lines.append(f'{material_id},"{cif}"'.replace("\n", " "))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_valid_rate(tmp_path):
    gt_file_path = _write_truth_csv(tmp_path / "test.csv", [("mp-1", CIF_P4_MMM)])
    metric = CrystaLLMMetric(gt_file_path)
    metrics = metric(
        [
            {"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY},
            {"id": "mp-1", "gen": 1, "cif": "not a CIF"},
        ]
    )
    assert metrics["n_valid"] == 1
    assert metrics["n_total"] == 2
    assert metrics["valid_rate"] == pytest.approx(0.5)


def test_match_rate(tmp_path):
    gt_file_path = _write_truth_csv(
        tmp_path / "test.csv", [("mp-1", CIF_P4_MMM), ("mp-2", CIF_P4_MMM)]
    )
    metric = CrystaLLMMetric(gt_file_path)
    results = [
        {"id": "mp-1", "gen": 0, "cif": CIF_P4_MMM},
        {"id": "mp-1", "gen": 1, "cif": CIF_OTHER_COMPOSITION},
        {"id": "mp-2", "gen": 0, "cif": CIF_OTHER_COMPOSITION},
    ]
    # The same structure matches with RMSD 0; another composition does not.
    metrics = metric(results[:1])
    assert metrics["match_rate"] == pytest.approx(1.0)
    assert metrics["n_matched"] == 1
    assert metrics["rms_dist"] == pytest.approx(0.0, abs=1e-6)
    metrics = metric([results[2]])
    assert metrics["match_rate"] == pytest.approx(0.0)
    assert metrics["n_matched"] == 0
    assert metrics["rms_dist"] is None
    # One match among the generations of an id is enough for that id.
    metrics = metric(results)
    assert metrics["match_rate"] == pytest.approx(0.5)
    assert metrics["n_matched"] == 1
    assert metrics["rms_dist"] == pytest.approx(0.0, abs=1e-6)


def test_is_valid_structure_sorts_elements_alphabetically():
    # smact's Pauling test depends on the order of the elements: sorting the
    # symbols alphabetically accepts BaSnNO2. Ordering the
    # same composition by atomic number rejects it.
    structure = Structure(
        Lattice.cubic(6.0),
        ["Ba", "Sn", "N", "O"],
        [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
    )
    assert is_valid_structure(structure)


def test_metric_built_from_yaml(tmp_path):
    gt_file_path = _write_truth_csv(tmp_path / "test.csv", [("mp-1", CIF_P4_MMM)])
    cfg = yaml.safe_load(
        textwrap.dedent(
            f"""\
            metrics:
              __class_name__: CrystaLLMMetric
              __init_params__:
                gt_file_path: {gt_file_path}
            """
        )
    )["metrics"]
    metric = build_metric(cfg)
    metrics = metric(
        [
            {"id": "mp-1", "gen": 0, "cif": CIF_P4_MMM},
            {"id": "mp-1", "gen": 1, "cif": CIF_P4_MMM},
        ]
    )
    assert metrics["valid_rate"] == pytest.approx(1.0)
    assert metrics["match_rate"] == pytest.approx(1.0)


def test_ground_truth_taken_from_the_data_package(tmp_path, monkeypatch):
    package = tmp_path / "perov_5_tokens" / "perov_5_tokens"
    package.mkdir(parents=True)
    _write_truth_csv(package / "test.csv", [("mp-1", CIF_P4_MMM)])
    monkeypatch.setattr(
        "ppmat.datasets.cif_prompt_dataset.download.get_datasets_path_from_url",
        lambda url, md5sum=None: str(tmp_path / "perov_5_tokens"),
    )

    metric = CrystaLLMMetric("./data/perov_5_tokens/test.csv")

    assert metric.gt_file_path == str(package / "test.csv")


def test_metric_input_validation(tmp_path):
    with pytest.raises(ValueError, match="CSV"):
        CrystaLLMMetric(str(tmp_path / "test.txt"))
    gt_file_path = _write_truth_csv(tmp_path / "test.csv", [("mp-1", CIF_P4_MMM)])
    with pytest.raises(ValueError, match="mp-9"):
        CrystaLLMMetric(gt_file_path)(
            [
                {"id": "mp-1", "gen": 0, "cif": CIF_P4_MMM},
                {"id": "mp-9", "gen": 0, "cif": CIF_P4_MMM},
            ]
        )
    with pytest.raises(ValueError, match="non-empty"):
        CrystaLLMMetric(gt_file_path)([])
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="columns"):
        CrystaLLMMetric(str(bad))
    with pytest.raises(ValueError, match="`id` and `cif`"):
        CrystaLLMMetric(gt_file_path)([{"gen": 0, "cif": CIF_P4_MMM}])
