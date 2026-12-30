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
        "metrics": {"__class_name__": "RawPredictions", "__init_params__": {}},
    }
    monkeypatch.setattr(
        structure_sampler,
        "build_dataloader",
        lambda cfg: [{"index": 0}, {"index": 1}],
    )
    monkeypatch.setattr(
        structure_sampler, "build_metric", lambda cfg: lambda predictions: predictions
    )

    conversions = []
    build_one = BuildStructure.build_one

    def record_conversion(data, format, primitive=False, niggli=True, canocial=True):
        conversions.append((data, format, primitive, niggli, canocial))
        return build_one(data, format, primitive, niggli, canocial)

    monkeypatch.setattr(BuildStructure, "build_one", staticmethod(record_conversion))
    return sampler, predictions, conversions


@pytest.mark.parametrize("save_results", [False, True])
@pytest.mark.parametrize("method", ["compute_metric", "sample_by_dataloader"])
def test_sampler_preserves_raw_predictions_and_builds_only_for_cif(
    sampling_case, tmp_path, save_results, method
):
    sampler, predictions, conversions = sampling_case
    save_path = tmp_path / "samples" if save_results else None

    result = getattr(sampler, method)(save_path=save_path)

    # The metric must see every prediction in order, including the invalid one.
    assert len(result) == 3
    assert result[0] is predictions[0][0]
    assert result[1] is predictions[0][1]
    assert result[2] is predictions[1][0]
    if not save_results:
        assert conversions == []
        assert not (tmp_path / "samples").exists()
        return

    assert [id(call[0]) for call in conversions] == [id(raw) for raw in result]
    assert {path.name for path in save_path.glob("*.cif")} == {
        "Cu1_1_1.cif",
        "Au1_2_1.cif",
    }
    # The requested primitive conversion only applies to the exported CIFs.
    copper = Structure.from_file(save_path / "Cu1_1_1.cif")
    gold = Structure.from_file(save_path / "Au1_2_1.cif")
    assert len(copper) == len(gold) == 1
    assert copper.volume == pytest.approx(3.6**3 / 4, rel=1e-7)
    assert gold.volume == pytest.approx(16.0, rel=1e-7)
    assert len(result[0]["atom_types"]) == 4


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
        structure_sampler, "p_map", wraps=structure_sampler.p_map
    ) as parallel:
        result = sampler.compute_metric(save_path=tmp_path)

    if num_cpus > 1:
        parallel.assert_called_once()
        assert parallel.call_args.kwargs["num_cpus"] == num_cpus
    else:
        parallel.assert_not_called()
    assert result == predictions[0]
    assert {path.name for path in tmp_path.glob("*.cif")} == {
        "Cu1_1_1.cif",
        "Au1_1_3.cif",
    }


def test_build_structure_raises_by_default(sampling_case):
    _, predictions, _ = sampling_case
    invalid = predictions[0][1]
    converter = BuildStructure(format="array")
    for data in (invalid, [invalid]):
        with pytest.raises(StructureError):
            converter(data)


def test_single_sample_save_skips_invalid_structures(sampling_case, tmp_path):
    sampler, predictions, _ = sampling_case
    sampler._save_result({"result": [predictions[0][1], predictions[1][0]]}, tmp_path)
    assert [path.name for path in tmp_path.glob("*.cif")] == ["Au1_2.cif"]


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

    invalid = {**copper, "atom_types": [29, 29]}
    missing_lattice = {"atom_types": [29], "frac_coords": [[0, 0, 0]]}
    result = metric(
        [copper, invalid, missing_lattice, gold, copper],
        [copper, copper, copper, gold, gold],
    )

    assert result["match_rate"] == pytest.approx(2 / 5)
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
        "ppmat.datasets.transform.build_post_transforms",
        lambda cfg: lambda data: transformed,
    )
    config = {"post_transforms": [{"__class_name__": "test"}], "data": {}}

    sampler = build_benchmark_sampler(model, config)

    assert sampler.model is model
    assert sampler.execution_backend == "cinn"
    assert model.training is True
    assert model._runtime_cache == original_runtime
    assert sampler.sample_config is config
    assert sampler.post_process({}) is transformed


def test_provided_loader_preserves_metrics_and_failed_slots(
    sampling_case, monkeypatch, tmp_path
):
    sampler, _, conversions = sampling_case
    expected = sampler.compute_metric()

    def unexpected_loader(*args, **kwargs):
        pytest.fail("A provided cached loader must not be rebuilt")

    monkeypatch.setattr(structure_sampler, "build_dataloader", unexpected_loader)
    cached_loader = [{"index": 0}, {"index": 1}]

    benchmark_sampler = build_benchmark_sampler(
        sampler.model, sampler.sample_config, cached_loader
    )
    actual = benchmark_sampler.compute_metric()

    assert actual == expected
    assert len(actual) == 3
    assert conversions == []
    assert benchmark_sampler.compute_metric(save_path=tmp_path) == expected
    assert {path.name for path in tmp_path.glob("*.cif")} == {
        "Cu1_1_1.cif",
        "Au1_2_1.cif",
    }


def test_benchmark_reuses_sum_evaluator_but_resamples(sampling_case, monkeypatch):
    sampler, predictions, conversions = sampling_case
    sampler.sample_config["metrics"]["__class_name__"] = "SUMMetric"
    evaluators = []

    def build_metric(cfg):
        def evaluator(data):
            return [row["atom_types"][0] for row in data]

        evaluators.append(evaluator)
        return evaluator

    monkeypatch.setattr(metrics, "build_metric", build_metric)
    monkeypatch.setattr(structure_sampler, "build_metric", build_metric)
    loader = [{"index": 0}]
    first = build_benchmark_sampler(sampler.model, sampler.sample_config, loader)
    assert first.compute_metric() == [29, 29]
    predictions[0][0] = conventional_fcc(79, 4.0)
    assert first.compute_metric() == [79, 29]
    assert conversions == []
    assert len(evaluators) == 1

    second = build_benchmark_sampler(sampler.model, sampler.sample_config, loader)
    second.compute_metric()
    assert len(evaluators) == 2


def test_benchmark_without_cached_loader_uses_sampler_data(sampling_case):
    sampler, _, conversions = sampling_case
    benchmark_sampler = build_benchmark_sampler(sampler.model, sampler.sample_config)
    assert benchmark_sampler.compute_metric() == sampler.compute_metric()
    assert conversions == []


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
