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

from unittest.mock import patch

import numpy as np
import pytest
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.core.structure import StructureError

from benchmark.cinn.benchmark_config import build_benchmark_sampler
from ppmat import metrics
from ppmat.datasets import build_structure
from ppmat.datasets.build_structure import BuildStructure
from ppmat.metrics.csp_metric import CSPMetric
from ppmat.metrics.utils import Crystal
from ppmat.sampler import structure_sampler


def conventional_fcc(atom_type, length):
    return {
        "atom_types": [atom_type] * 4,
        "frac_coords": [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        "lengths": [length] * 3,
        "angles": [90] * 3,
    }


def primitive_fcc(element):
    return Structure(
        Lattice.from_parameters(2.6, 2.6, 2.6, 60, 60, 60),
        [element],
        [[0, 0, 0]],
    )


class BatchModel:
    """Replace model inference while retaining sampler post-processing."""

    def __init__(self, predictions):
        self.predictions = predictions

    def sample(self, batch, **kwargs):
        return {"result": self.predictions[batch["index"]]}


class GeometrySummary:
    """Expose the structures received at the metric boundary."""

    def __call__(self, structures):
        return {
            "num_generated": len(structures),
            "num_failed": sum(structure is None for structure in structures),
            "formulas": [
                None if structure is None else structure.composition.reduced_formula
                for structure in structures
            ],
            "num_atoms": [
                None if structure is None else len(structure)
                for structure in structures
            ],
            "volumes": [
                None if structure is None else structure.volume
                for structure in structures
            ],
        }


@pytest.fixture
def sampling_case(monkeypatch):
    # The mismatched species/coordinate counts fail in real pymatgen construction.
    invalid = {
        "atom_types": [29, 29],
        "frac_coords": [[0, 0, 0]],
        "lengths": [3.6] * 3,
        "angles": [90] * 3,
    }
    predictions = [
        [conventional_fcc(29, 3.6), invalid],
        [conventional_fcc(79, 4.0)],
    ]
    sampler = structure_sampler.StructureSampler.__new__(
        structure_sampler.StructureSampler
    )
    sampler.model = BatchModel(predictions)
    sampler.post_transforms = None
    sampler.sample_config = {
        "data": {"test_data": True},
        "build_structure_cfg": {
            "format": "array",
            "primitive": True,
            "niggli": False,
            "canocial": False,
            "num_cpus": 1,
        },
        "metrics": {"__class_name__": "GeometrySummary", "__init_params__": {}},
    }
    monkeypatch.setattr(
        structure_sampler,
        "build_dataloader",
        lambda cfg: [{"index": 0}, {"index": 1}],
    )
    monkeypatch.setattr(
        structure_sampler, "build_metric", lambda cfg: GeometrySummary()
    )

    conversions = []
    build_one = BuildStructure.build_one

    def record_conversion(data, format, primitive=False, niggli=True, canocial=True):
        conversions.append((data, format, primitive, niggli, canocial))
        return build_one(data, format, primitive, niggli, canocial)

    monkeypatch.setattr(BuildStructure, "build_one", staticmethod(record_conversion))
    return sampler, predictions, conversions


@pytest.mark.parametrize("save_results", [False, True])
def test_compute_metric_preserves_failed_positions_and_builds_each_output_once(
    sampling_case, tmp_path, save_results
):
    sampler, predictions, conversions = sampling_case
    save_path = tmp_path / "samples" if save_results else None

    result = sampler.compute_metric(save_path=save_path)

    assert result["num_generated"] == 3
    assert result["num_failed"] == 1
    assert result["formulas"] == ["Cu", None, "Au"]
    # The requested primitive conversion reduces the four-site FCC cells to one.
    assert result["num_atoms"] == [1, None, 1]
    assert result["volumes"][0] == pytest.approx(3.6**3 / 4)
    assert result["volumes"][1] is None
    assert result["volumes"][2] == pytest.approx(16.0)
    assert len(conversions) == 3
    assert all(
        format == "array" and primitive and not niggli and not canocial
        for _, format, primitive, niggli, canocial in conversions
    )
    assert [id(call[0]) for call in conversions] == [
        id(predictions[0][0]),
        id(predictions[0][1]),
        id(predictions[1][0]),
    ]

    if save_results:
        assert {path.name for path in save_path.glob("*.cif")} == {
            "Cu1_1_1.cif",
            "Au1_2_1.cif",
        }
        copper = Structure.from_file(save_path / "Cu1_1_1.cif")
        gold = Structure.from_file(save_path / "Au1_2_1.cif")
        assert copper.composition.reduced_formula == "Cu"
        assert gold.composition.reduced_formula == "Au"
        assert len(copper) == len(gold) == 1
        assert copper.volume == pytest.approx(3.6**3 / 4, rel=1e-7)
        assert gold.volume == pytest.approx(16.0, rel=1e-7)
    else:
        assert not (tmp_path / "samples").exists()


@pytest.mark.parametrize("num_cpus", [1, 2])
def test_failed_sample_keeps_its_batch_position(
    sampling_case, monkeypatch, tmp_path, num_cpus
):
    sampler, predictions, _ = sampling_case
    predictions[0].extend(predictions.pop())
    monkeypatch.setattr(
        structure_sampler, "build_dataloader", lambda cfg: [{"index": 0}]
    )
    sampler.sample_config["build_structure_cfg"]["num_cpus"] = num_cpus

    with patch.object(
        build_structure, "p_map", wraps=build_structure.p_map
    ) as parallel:
        result = sampler.compute_metric(save_path=tmp_path)

    if num_cpus > 1:
        parallel.assert_called_once()
        assert parallel.call_args.kwargs["num_cpus"] == num_cpus
    assert result["formulas"] == ["Cu", None, "Au"]
    assert {path.name for path in tmp_path.glob("*.cif")} == {
        "Cu1_1_1.cif",
        "Au1_1_3.cif",
    }
    assert sampler.sample_by_dataloader(save_path=tmp_path) == predictions[0]


def test_build_structure_raises_by_default(sampling_case):
    _, predictions, _ = sampling_case
    invalid = predictions[0][1]
    converter = BuildStructure(format="array")
    for data in (invalid, [invalid]):
        with pytest.raises(StructureError):
            converter(data)


@pytest.mark.parametrize("save_results", [False, True])
def test_sample_by_dataloader_keeps_raw_prediction_contract(
    sampling_case, tmp_path, save_results
):
    sampler, predictions, conversions = sampling_case
    save_path = tmp_path / "raw_samples" if save_results else None

    result = sampler.sample_by_dataloader(save_path=save_path)

    assert len(result) == 3
    assert result[0] is predictions[0][0]
    assert result[1] is predictions[0][1]
    assert result[2] is predictions[1][0]
    if save_results:
        assert len(conversions) == 3
        assert {path.name for path in save_path.glob("*.cif")} == {
            "Cu1_1_1.cif",
            "Au1_2_1.cif",
        }
    else:
        # Returning raw predictions should not require constructing any structures.
        assert conversions == []


def test_crystal_uses_prebuilt_structure_without_reconstructing():
    structure = primitive_fcc("Cu")

    crystal = Crystal(structure)

    assert crystal.structure is structure
    assert crystal.constructed
    assert crystal.valid
    assert crystal.elems == (29,)
    assert crystal.comps == (1,)
    np.testing.assert_allclose(crystal.frac_coords, [[0, 0, 0]])


def test_crystal_rejects_negative_lattice_length():
    raw = conventional_fcc(29, 3.6)
    raw["lengths"][0] = -3.6
    crystal = Crystal(raw)

    assert not crystal.constructed
    assert not crystal.valid
    assert crystal.invalid_reason == "non_positive_lattice"


def test_csp_prebuilt_structures_count_invalid_pairs_in_match_denominator():
    copper = primitive_fcc("Cu")
    gold = primitive_fcc("Au")
    metric = CSPMetric("unused.csv")

    result = metric([copper, None, gold], [copper, copper, None])

    assert result["match_rate"] == pytest.approx(1 / 3)
    assert result["rms_dist"] == pytest.approx(0.0, abs=1e-8)


def test_csp_raw_arrays_keep_matching_semantics():
    metric = CSPMetric("unused.csv")
    copper = {
        "atom_types": [29],
        "frac_coords": [[0, 0, 0]],
        "lengths": [2.6] * 3,
        "angles": [60] * 3,
    }
    gold = {**copper, "atom_types": [79]}

    result = metric([copper, copper], [copper, gold])

    assert result["match_rate"] == pytest.approx(0.5)
    assert result["rms_dist"] == pytest.approx(0.0, abs=1e-8)


def test_benchmark_sampler_preserves_model_runtime_and_postprocessing(monkeypatch):
    model = BatchModel([])
    model.execution_backend = "cinn"
    model.training = True
    model._runtime_cache = {"compiled": object()}
    original_runtime = model._runtime_cache.copy()

    def unexpected(*args, **kwargs):
        pytest.fail("Reusing a model must not reload it or configure its backend")

    monkeypatch.setattr(structure_sampler, "build_model_from_name", unexpected)
    monkeypatch.setattr(structure_sampler, "configure_execution_backend", unexpected)
    transformed = object()
    monkeypatch.setattr(
        structure_sampler, "build_post_transforms", lambda cfg: lambda data: transformed
    )
    config = {"post_transforms": [{"__class_name__": "test"}], "data": {}}

    sampler = build_benchmark_sampler(model, config)

    assert sampler.model is model
    assert sampler.execution_backend == "cinn"
    assert model.training is True
    assert model._runtime_cache == original_runtime
    assert sampler.sample_config is config
    assert sampler.post_process({}) is transformed


def test_provided_loader_preserves_metrics_and_failed_slots(sampling_case, monkeypatch):
    sampler, _, conversions = sampling_case
    expected = sampler.compute_metric()
    conversions.clear()

    def unexpected_loader(*args, **kwargs):
        pytest.fail("A provided cached loader must not be rebuilt")

    monkeypatch.setattr(structure_sampler, "build_dataloader", unexpected_loader)
    cached_loader = [{"index": 0}, {"index": 1}]

    benchmark_sampler = build_benchmark_sampler(
        sampler.model, sampler.sample_config, cached_loader
    )
    actual = benchmark_sampler.compute_metric()

    assert actual == expected
    assert actual["num_generated"] == 3
    assert actual["num_failed"] == 1
    assert len(conversions) == 3


def test_benchmark_reuses_sum_evaluator_but_resamples(sampling_case, monkeypatch):
    sampler, predictions, conversions = sampling_case
    sampler.sample_config["metrics"]["__class_name__"] = "SUMMetric"
    evaluators = []

    def build_metric(cfg):
        evaluator = GeometrySummary()
        evaluators.append(evaluator)
        return evaluator

    monkeypatch.setattr(metrics, "build_metric", build_metric)
    monkeypatch.setattr(structure_sampler, "build_metric", build_metric)
    loader = [{"index": 0}]
    first = build_benchmark_sampler(sampler.model, sampler.sample_config, loader)
    assert first.compute_metric()["formulas"] == ["Cu", None]
    predictions[0][0] = conventional_fcc(79, 4.0)
    assert first.compute_metric()["formulas"] == ["Au", None]
    assert len(conversions) == 4
    assert len(evaluators) == 1

    second = build_benchmark_sampler(sampler.model, sampler.sample_config, loader)
    second.compute_metric()
    assert len(evaluators) == 2


def test_provided_empty_loader_does_not_fall_back(sampling_case, monkeypatch):
    sampler, _, conversions = sampling_case

    def unexpected_loader(*args, **kwargs):
        pytest.fail("An explicitly empty loader must not be replaced")

    monkeypatch.setattr(structure_sampler, "build_dataloader", unexpected_loader)

    benchmark_sampler = build_benchmark_sampler(
        sampler.model, sampler.sample_config, []
    )
    assert benchmark_sampler.sample_by_dataloader() == []
    assert conversions == []
