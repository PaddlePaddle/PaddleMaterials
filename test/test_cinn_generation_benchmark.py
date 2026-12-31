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

"""CPU contracts for real sampling metrics and inference-only output parity."""

import copy
import csv
import hashlib
import importlib.util
import json
import os
import sys
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from test import test_cinn_registered_worker as registered_worker_tests
from test.test_cinn_coverage_report import load_report
from test.test_cinn_coverage_report import registered_record
from test.test_cinn_registered_worker import SCRIPTS
from threading import Barrier
from unittest.mock import patch


class GenerationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.fixture = registered_worker_tests.RegisteredWorkerTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.temporary.cleanup)
        self.worker = self.fixture.worker

    def prepare_reference(self, params, **request):
        config = {
            "Sample": {
                "data": {
                    "dataset": {
                        "__class_name__": "NumAtomsCrystalDataset",
                        "__init_params__": {"total_num": 1},
                    }
                },
                "metrics": {"__class_name__": "SUMMetric", "__init_params__": params},
            }
        }
        original = copy.deepcopy(config)

        class Loader:
            dataset = [0]
            batch_sampler = types.SimpleNamespace(batch_size=1)

            def __iter__(self):
                return iter([{"structure_array": {"num_atoms": [8]}}])

        provenance = {}
        loader = self.worker.prepare_sampling_loader(
            config,
            {"steps": 1, **request},
            provenance,
            build_loader=lambda cfg: Loader(),
        )
        self.assertEqual(config, original)
        return provenance, loader

    def test_registered_reference_asset_is_resolved_and_hashed_without_config_mutation(
        self,
    ):
        reference = self.fixture.root / "reference.lmdb"
        reference.write_bytes(b"verified uncompressed asset")
        for params in ({"reference_name": "mattergen_mp2020"}, {}):
            with self.subTest(params=params), patch.object(
                self.worker, "resolve_reference_asset", return_value=str(reference)
            ) as resolve:
                provenance, loader = self.prepare_reference(params)
                resolve.assert_called_once_with("mattergen_mp2020")
            self.assertEqual(loader.reference_path, str(reference))
            self.assertEqual(
                provenance["metric_reference_hashes"].get("reference_path"),
                hashlib.sha256(b"verified uncompressed asset").hexdigest(),
            )
            metric = {"__class_name__": "SUMMetric", "__init_params__": params}
            expected = hashlib.sha256(
                json.dumps(metric, sort_keys=True).encode()
            ).hexdigest()
            self.assertEqual(provenance["metric_config_hash"], expected)

    def test_reference_lock_only_serializes_independent_workers(self):
        assets = types.SimpleNamespace(build_assets=lambda name: name)
        dist = types.SimpleNamespace(get_world_size=lambda: 1)
        paddle = types.SimpleNamespace(distributed=dist)
        root = self.fixture.root / "assets"
        with patch.dict(os.environ, PADDLEMATERIALS_ASSET_HOME=str(root)), patch.dict(
            sys.modules, {"paddle": paddle, "ppmat.assets": assets}
        ), patch("filelock.FileLock") as lock:
            self.assertEqual(self.worker.resolve_reference_asset("test"), "test")
            lock.return_value.__enter__.assert_called_once()
            self.assertEqual(lock.call_args.args[0].parent, root)
            lock.reset_mock()
            dist.get_world_size = lambda: 2
            self.assertEqual(self.worker.resolve_reference_asset("test"), "test")
            lock.assert_not_called()

    def test_sum_metric_reuses_prepared_reference_without_mutating_config(self):
        reference = self.fixture.root / "reference.lmdb"
        reference.write_bytes(b"verified reference")
        params = {"reference_name": "custom", "max_steps": 1}
        with patch.object(
            self.worker, "resolve_reference_asset", return_value=str(reference)
        ) as resolve:
            _, loader = self.prepare_reference(params)
            resolve.assert_called_once_with("custom")
        metric = {"__class_name__": "SUMMetric", "__init_params__": params}
        original = copy.deepcopy(metric)
        modules = {
            "ppmat.datasets.transform": types.SimpleNamespace(
                build_post_transforms=lambda cfg: None
            ),
            "ppmat.sampler": types.SimpleNamespace(StructureSampler=object),
            "ppmat.metrics": types.SimpleNamespace(
                build_metric=lambda cfg: lambda data: cfg["__init_params__"]
            ),
        }
        with patch.dict(sys.modules, modules):
            sampler = self.worker.build_benchmark_sampler(
                object(), {"metrics": metric}, loader
            )
            sampler.sample_by_dataloader = lambda path: []
            result = sampler.compute_metric()
        self.assertEqual(metric, original)
        self.assertEqual(result, {**params, "reference_path": str(reference)})

    def test_sampling_only_skips_registered_reference(self):
        with patch.object(self.worker, "resolve_reference_asset") as resolve:
            provenance, _ = self.prepare_reference({}, inference_scope="sampling_only")
            resolve.assert_not_called()
        self.assertNotIn("metric_reference_hashes", provenance)

    def test_invalid_explicit_reference_path_never_falls_back_to_an_asset(self):
        for path in (str(self.fixture.root / "missing.lmdb"), ""):
            with self.subTest(path=path), patch.object(
                self.worker, "resolve_reference_asset"
            ) as resolve:
                with self.assertRaisesRegex(
                    self.worker.BenchmarkUnconfigured, "unavailable"
                ):
                    self.prepare_reference(
                        {"reference_path": path, "reference_name": "mattergen_mp2020"}
                    )
                resolve.assert_not_called()

    def test_sample_metric_fallback_keeps_registered_model_and_sampling_steps(self):
        f = self.fixture
        f.training.pop("Metric")
        f.training["Sample"] = {
            "metrics": {"__class_name__": "SUMMetric", "__init_params__": {}},
            "model_sample_params": {"num_inference_steps": 2},
        }
        f.registered["Sample"] = {"model_sample_params": {"num_inference_steps": 1000}}
        f.training_path.write_text(json.dumps(f.training))
        try:
            config, _, _ = f.load()
        except self.worker.BenchmarkUnconfigured as error:
            self.fail("Production Sample.metrics was rejected: " + str(error))
        self.assertEqual(config["Model"], f.registered["Model"])
        self.assertEqual(config["Sample"]["metrics"]["__class_name__"], "SUMMetric")
        self.assertEqual(
            config["Sample"]["model_sample_params"]["num_inference_steps"], 1000
        )
        self.assertNotIn("Metric", config)

    def test_sampling_only_does_not_require_dataset_or_trainer(self):
        f = self.fixture
        f.registered["Sample"] = {"model_sample_params": {"num_inference_steps": 2}}
        try:
            config, _, _ = f.load(config=None, inference_scope="sampling_only")
        except self.worker.BenchmarkUnconfigured as error:
            self.fail("Configured sampling-only inference was rejected: " + str(error))
        self.assertEqual(config["Model"], f.registered["Model"])
        self.assertNotIn("Trainer", config)

    def test_new_workflow_metric_replaces_the_old_metric_component_completely(self):
        f = self.fixture
        f.registered["Sample"] = {
            "metrics": {
                "__class_name__": "CSPMetric",
                "__init_params__": {"gt_file_path": "old.csv"},
            }
        }
        replacement = {
            "__class_name__": "SUMMetric",
            "__init_params__": {"reference_path": "reference.lmdb"},
        }
        f.training["Sample"] = {"metrics": replacement}
        f.training.pop("Metric")
        f.training_path.write_text(json.dumps(f.training))
        config, _, _ = f.load()
        self.assertEqual(config["Sample"]["metrics"], replacement)
        self.assertEqual(config["Model"], f.registered["Model"])

    def test_sampling_only_can_use_an_explicit_existing_sampler_fixture(self):
        f = self.fixture
        try:
            config, _, _ = f.load(
                config=None,
                inference_scope="sampling_only",
                sampling_fixture={
                    "num_atoms": 8,
                    "conditions": {"spacegroup": 1},
                    "sample_params": {"num_inference_steps": 2},
                },
            )
        except self.worker.BenchmarkUnconfigured as error:
            self.fail("Explicit sampler fixture was rejected: " + str(error))
        self.assertEqual(config["Model"], f.registered["Model"])

    def test_sample_metric_stage_is_outside_loss_timer_and_formal_trajectory(self):
        clock, state = [0.0], [0]

        def run():
            clock[0] += 2
            state[0] += 1
            return {"loss": state[0]}, {}

        def metric():
            clock[0] += 100
            return {"sun_rate": 0.5, "num_evaluated": 1}

        with patch.object(
            self.worker.time, "perf_counter", side_effect=lambda: clock[0]
        ):
            result = self.worker.measure_passes(
                run,
                lambda: None,
                lambda: state.__setitem__(0, 0),
                warmup=1,
                repeats=3,
                require_metric=True,
                sample_metric=metric,
            )
        self.assertEqual(result["loss"]["loss"], [1.0, 2.0, 3.0])
        self.assertEqual(result["warm_seconds"], [2.0, 2.0, 2.0])
        self.assertEqual(result["sample_metric_seconds"], [100.0, 100.0, 100.0])
        self.assertEqual(result["metric"]["sun_rate"], [0.5, 0.5, 0.5])

    def test_all_unevaluated_sample_metrics_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "evaluated"):
            self.worker.validate_sample_metrics({"sun_rate": 0.0, "num_evaluated": 0})

    def test_sampling_replays_fresh_copies_of_cached_inputs(self):
        reference = self.fixture.root / "reference.lmdb"
        reference.write_bytes(b"actual reference bytes")
        config = {
            "Sample": {
                "data": {
                    "dataset": {
                        "__class_name__": "NumAtomsCrystalDataset",
                        "__init_params__": {"total_num": 1},
                    }
                },
                "metrics": {
                    "__class_name__": "SUMMetric",
                    "__init_params__": {"reference_path": str(reference)},
                },
                "model_sample_params": {"num_inference_steps": 1000},
            }
        }

        class Loader:
            dataset = [0, 1]
            batch_sampler = types.SimpleNamespace(batch_size=1)

            def __iter__(self):
                return iter([{"structure_array": {"num_atoms": [8]}}])

        provenance = {}
        loader = self.worker.prepare_sampling_loader(
            config,
            {"steps": 1},
            provenance,
            build_loader=lambda cfg: Loader(),
        )
        batch = next(iter(loader))
        batch["structure_array"]["num_atoms"][0] = 99
        self.assertEqual(next(iter(loader))["structure_array"]["num_atoms"][0], 8)
        self.assertEqual(provenance["sample_size"], 1)
        self.assertEqual(provenance["sample_num_inference_steps"], 1000)
        self.assertEqual(
            len(provenance["metric_reference_hashes"]["reference_path"]), 64
        )

    def test_sampling_only_flattening_retains_all_numeric_geometry(self):
        result = self.worker.flatten_sample_outputs(
            [{"atom_types": [8, 1], "coords": [[0.2, 0.3, 0.4]]}]
        )
        self.assertEqual(
            result,
            {
                "result/0/atom_types/0": 8.0,
                "result/0/atom_types/1": 1.0,
                "result/0/coords/0/0": 0.2,
                "result/0/coords/0/1": 0.3,
                "result/0/coords/0/2": 0.4,
            },
        )
        with self.assertRaises(ValueError):
            self.worker.flatten_sample_outputs([None])

    def test_csp_reference_must_match_the_actual_cached_sample_count(self):
        path = self.fixture.root / "paired.csv"
        path.write_text("cif\nfirst real structure\nsecond real structure\n")
        sample = {
            "data": {
                "dataset": {
                    "__class_name__": "MP20Dataset",
                    "__init_params__": {"path": str(path)},
                }
            },
            "metrics": {
                "__class_name__": "CSPMetric",
                "__init_params__": {"gt_file_path": str(path)},
            },
        }

        class Loader:
            dataset = [0, 1]
            batch_sampler = types.SimpleNamespace(batch_size=1)

            def __iter__(self):
                return iter([{"structure_array": {"num_atoms": [8]}}])

        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "reference"):
            self.worker.prepare_sampling_loader(
                {"Sample": sample},
                {"steps": 1},
                {},
                build_loader=lambda cfg: Loader(),
            )

    def test_private_package_cache_preserves_original_archives(self):
        path = SCRIPTS / "package_cache.py"
        self.assertTrue(
            path.is_file(), "Per-case package cache configuration is missing"
        )
        spec = importlib.util.spec_from_file_location("package_cache_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        root = self.fixture.root
        weights, datasets = root / "old_weights", root / "old_datasets"
        weights.mkdir()
        datasets.mkdir()
        (weights / "model.zip").write_bytes(b"original model archive")
        (weights / "aux.zip").write_bytes(b"original auxiliary archive")
        (datasets / "diffnmr_msdnmr_nless15.json").write_bytes(b"original vocabulary")
        download = types.SimpleNamespace(
            WEIGHTS_HOME=str(weights), DATASETS_HOME=str(datasets)
        )
        module.configure_package_cache(
            root / "new_cache",
            "mattergen_mp20",
            {
                "mattergen_mp20": "https://example/model.zip",
                "mattersim_5M": "https://example/aux.zip",
            },
            download,
        )
        actual = (root / "new_cache/weights/mattergen_mp20").resolve()
        self.assertEqual(download.WEIGHTS_HOME, str(actual))
        self.assertEqual((actual / "model.zip").read_bytes(), b"original model archive")
        self.assertEqual(
            (actual / "aux.zip").read_bytes(), b"original auxiliary archive"
        )
        (actual / "model").mkdir()
        self.assertFalse((weights / "model").exists())
        self.assertEqual(
            (weights / "model.zip").read_bytes(), b"original model archive"
        )

    def test_sampling_only_report_compares_outputs_without_loss_metric_claim(self):
        eager, cinn = (registered_record(b, mode="infer") for b in ("eager", "cinn"))
        for record in (eager, cinn):
            record.update(
                inference_scope="sampling_only",
                comparison_kind="sample_output_parity",
                scientific_metric_status="not_assessed_no_2d_reference",
                sample_outputs={"coords/0": [0.2, 0.3]},
                sample_batch_hash="d" * 64,
                sample_config_hash="e" * 64,
                sample_size=1,
                sample_num_inference_steps=2,
            )
            record.pop("loss")
            record.pop("metric")
        row = load_report().compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "passed")
        self.assertEqual(row["output_accuracy"], "passed")
        self.assertNotEqual(row.get("loss_accuracy"), "passed")
        self.assertNotEqual(row.get("metric_accuracy"), "passed")
        coverage = load_report().registered_coverage(
            [{"case": row["case"], "registered_model": row["case"], "mode": "infer"}],
            [row],
            set(),
        )
        self.assertEqual(coverage.get("sampling_only_pairs"), 1)
        self.assertTrue(coverage["models"][0].get("scientific_metrics_not_assessed"))
        destination = self.fixture.root / "sampling_report"
        for record in (eager, cinn):
            path = (
                destination / record["case"] / "infer" / (record["backend"] + ".json")
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))
        load_report().write_report(destination, [(eager["case"], "infer")], 1e-5, 1e-4)
        with (destination / "comparison.csv").open() as stream:
            exported = next(csv.DictReader(stream))
        self.assertEqual(exported.get("output_accuracy"), "passed")
        self.assertEqual(
            exported.get("scientific_metric_status"), "not_assessed_no_2d_reference"
        )
        self.assertIn(
            "not_assessed_no_2d_reference", (destination / "comparison.md").read_text()
        )
        cinn = copy.deepcopy(cinn)
        cinn["sample_outputs"]["coords/0"][1] = 0.5
        self.assertEqual(
            load_report().compare_pair(eager, cinn, 1e-5, 1e-4)["status"],
            "accuracy_failed",
        )

    def test_sampling_reference_identity_is_compared_even_when_only_cinn_declares_it(
        self,
    ):
        eager, cinn = (registered_record(b, mode="infer") for b in ("eager", "cinn"))
        cinn["metric_source"] = "Sample.metrics"
        row = load_report().compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "invalid")
        self.assertNotIn("speedup", row)

    def test_sampling_metadata_cannot_be_missing_or_malformed_on_both_sides(self):
        for bad in ("bad_hash", "missing_timing", "unevaluated"):
            eager, cinn = (
                registered_record(b, mode="infer") for b in ("eager", "cinn")
            )
            for record in (eager, cinn):
                record.update(
                    metric_source="Sample.metrics",
                    metric_config_hash="a" * 64,
                    metric_reference_hashes={"reference_path": "b" * 64},
                    sample_batch_hash="c" * 64,
                    sample_config_hash="d" * 64,
                    sample_size=1,
                    sample_num_inference_steps=1000,
                    metric_evaluator_backend="eager",
                    metric_evaluator_checkpoint_hash="e" * 64,
                    first_sample_metric_seconds=0.2,
                    sample_metric_seconds=[0.1, 0.2],
                )
                if bad == "bad_hash":
                    record["sample_batch_hash"] = "bad"
                if bad == "missing_timing":
                    record.pop("sample_metric_seconds")
                if bad == "unevaluated":
                    record["metric"] = {"sun_rate": [0.0, 0.0], "num_evaluated": [0, 0]}
            row = load_report().compare_pair(eager, cinn, 1e-5, 1e-4)
            with self.subTest(bad=bad):
                self.assertEqual(row["status"], "invalid")

    def test_cold_parallel_cases_reuse_shared_vocabulary_without_rewriting_source(self):
        spec = importlib.util.spec_from_file_location(
            "parallel_package_cache", SCRIPTS / "package_cache.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        root = self.fixture.root
        weights, data = root / "original_weights", root / "original_data"
        weights.mkdir()
        data.mkdir()
        vocabulary = data / "diffnmr_msdnmr_nless15.json"
        vocabulary.write_bytes(b"original verified vocabulary")
        registry = {
            name: f"https://example/{name}.zip" for name in ("model_a", "model_b")
        }
        for name in registry:
            (weights / (name + ".zip")).write_bytes(name.encode())
        barrier = Barrier(2)
        real_link = module.os.link

        def cold_link(source, destination):
            if destination.name == vocabulary.name:
                barrier.wait(timeout=5)
            return real_link(source, destination)

        def configure(name):
            download = types.SimpleNamespace(
                WEIGHTS_HOME=str(weights), DATASETS_HOME=str(data)
            )
            return module.configure_package_cache(
                root / "parallel_cache", name, registry, download
            )

        with patch.object(module.os, "link", side_effect=cold_link):
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(configure, registry))
        self.assertEqual(len(results), 2)
        self.assertEqual(vocabulary.read_bytes(), b"original verified vocabulary")
        self.assertEqual(
            (root / "parallel_cache/datasets" / vocabulary.name).read_bytes(),
            vocabulary.read_bytes(),
        )

    def test_missing_metric_class_cannot_bypass_sum_evaluation_validation(self):
        eager, cinn = (registered_record(b, mode="infer") for b in ("eager", "cinn"))
        for record in (eager, cinn):
            record.update(
                metric_source="Sample.metrics",
                metric_config_hash="a" * 64,
                metric_reference_hashes={},
                sample_batch_hash="b" * 64,
                sample_config_hash="c" * 64,
                sample_size=1,
                sample_num_inference_steps=1000,
                metric_evaluator_backend=None,
                metric_evaluator_checkpoint_hash=None,
                first_sample_metric_seconds=1.0,
                sample_metric_seconds=[1.0, 1.0],
                metric={"sun_rate": [0.0, 0.0]},
            )
        row = load_report().compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "invalid")
        self.assertNotIn("speedup", row)

    def test_auxiliary_gpu_device_is_observed_and_serialized(self):
        checkpoint = self.fixture.root / "potential.pdparams"
        checkpoint.write_bytes(b"registered evaluator weights")
        model = types.SimpleNamespace(
            execution_backend="eager",
            parameters=lambda: [
                types.SimpleNamespace(
                    place=types.SimpleNamespace(is_gpu_place=lambda: True)
                )
            ],
        )
        save_load = types.SimpleNamespace(
            _load_pretrain_from_path=lambda path, loaded: None
        )
        utils = types.ModuleType("ppmat.utils")
        utils.save_load = save_load
        paddle = types.ModuleType("paddle")
        paddle.get_device = lambda: "gpu:0"
        paddle.device = types.SimpleNamespace(
            cuda=types.SimpleNamespace(get_device_name=lambda: "NVIDIA A100")
        )

        class Sampler:
            def compute_metric(self):
                save_load._load_pretrain_from_path(
                    str(checkpoint.with_suffix("")), model
                )
                return {"sun_rate": 0.0, "num_evaluated": 1}

        provenance = {}
        with patch.dict(sys.modules, {"ppmat.utils": utils, "paddle": paddle}):
            self.worker.sampling_metric_pass(
                Sampler(),
                {"Sample": {"metrics": {"__class_name__": "SUMMetric"}}},
                provenance,
            )
        self.assertEqual(provenance.get("metric_evaluator_device"), "gpu:0")
        self.assertEqual(provenance.get("metric_evaluator_gpu_name"), "NVIDIA A100")

    def test_sum_report_requires_matching_serialized_gpu_evaluator_identity(self):
        eager, cinn = (registered_record(b, mode="infer") for b in ("eager", "cinn"))
        for record in (eager, cinn):
            record.update(
                metric_source="Sample.metrics",
                sample_metric_class="SUMMetric",
                metric_config_hash="a" * 64,
                metric_reference_hashes={"reference_path": "b" * 64},
                sample_batch_hash="c" * 64,
                sample_config_hash="d" * 64,
                sample_size=1,
                sample_num_inference_steps=1000,
                metric_evaluator_backend="eager",
                metric_evaluator_checkpoint_hash="e" * 64,
                first_sample_metric_seconds=1,
                sample_metric_seconds=[1, 1],
                metric={"sun_rate": [0, 0], "num_evaluated": [1, 1]},
            )
        self.assertEqual(
            load_report().compare_pair(eager, cinn, 1e-5, 1e-4)["status"], "invalid"
        )
        for record in (eager, cinn):
            record.update(
                metric_evaluator_device="gpu:0", metric_evaluator_gpu_name="NVIDIA A100"
            )
        self.assertEqual(
            load_report().compare_pair(eager, cinn, 1e-5, 1e-4)["status"], "passed"
        )
        cinn["metric_evaluator_gpu_name"] = "Different GPU"
        self.assertEqual(
            load_report().compare_pair(eager, cinn, 1e-5, 1e-4)["status"], "invalid"
        )


if __name__ == "__main__":
    unittest.main()
