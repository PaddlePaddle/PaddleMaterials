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

"""CPU-only registered-package tests for the labelled benchmark worker."""

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmark/cinn"
sys.path.insert(0, str(SCRIPTS))


def worker_module():
    spec = importlib.util.spec_from_file_location(
        "registered_worker_under_test", SCRIPTS / "benchmark_config.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RegisteredWorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker = worker_module()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / "package"
        self.package.mkdir()
        self.package_config = self.package / "chgnet_mptrj.yaml"
        self.package_config.write_text("registered package config\n")
        self.registered = {
            "Model": {
                "__class_name__": "CHGNet",
                "__init_params__": {"width": 64, "data_mean": 123.0},
            },
            "Global": {"package_marker": "authoritative"},
            "Vocabulary": {"elements": ["H", "O"]},
            "Predict": {"eval_with_no_grad": False},
        }
        self.training = {
            "Model": {
                "__class_name__": "WrongTrainingArchitecture",
                "__init_params__": {"width": 999},
            },
            "Vocabulary": {"elements": ["Xe"]},
            "Dataset": {"train": {"source": "train"}, "val": {"source": "val"}},
            "Trainer": {"max_epochs": 4, "eval_with_no_grad": True},
            "Optimizer": {"__class_name__": "Adam"},
            "Metric": {"energy": {"__class_name__": "L1Loss"}},
        }
        self.training_path = self.root / "train.json"
        self.training_path.write_text(json.dumps(self.training))
        self.request = {
            "case": "chgnet_mptrj",
            "registered_model": "chgnet_mptrj",
            "config": str(self.training_path),
            "mode": "infer",
            "backend": "cinn",
            "overrides": [],
        }

    def resolve(self, name):
        self.assertEqual(name, "chgnet_mptrj")
        return copy.deepcopy(self.registered), self.package, self.package_config

    def load(self, **changes):
        request = dict(self.request, **changes)
        provenance = {}
        config, directory = self.worker.load_benchmark_config(
            request, provenance, package_resolver=self.resolve
        )
        return config, directory, provenance

    def test_package_model_and_vocabulary_win_over_training_fallback(self):
        config, directory, provenance = self.load()
        self.assertEqual(config["Model"], self.registered["Model"])
        self.assertEqual(config["Vocabulary"], self.registered["Vocabulary"])
        self.assertEqual(config["Dataset"], self.training["Dataset"])
        self.assertEqual(config["Metric"], self.training["Metric"])
        self.assertFalse(config["Trainer"]["eval_with_no_grad"])
        self.assertEqual(directory, self.package)
        self.assertEqual(provenance["registered_model"], "chgnet_mptrj")
        self.assertEqual(
            provenance["package_config_hash"],
            hashlib.sha256(self.package_config.read_bytes()).hexdigest(),
        )

    def test_gegnn_uses_presplit_dataset_with_packaged_model(self):
        self.registered["Model"] = {"__class_name__": "GEGNNBinary"}
        self.registered["Dataset"] = {"train": {"split_cfg": {}}}
        request = dict(self.request, registered_model="gegnn_binary_activity_1edge")
        config, _ = self.worker.load_benchmark_config(
            request,
            package_resolver=lambda name: (
                self.registered,
                self.package,
                self.package_config,
            ),
        )
        self.assertEqual(config["Dataset"], self.training["Dataset"])
        self.assertEqual(config["Model"], self.registered["Model"])

    def test_package_training_sections_override_fallback_without_model_changes(self):
        self.registered["Trainer"] = {"max_epochs": 9}
        self.registered["Dataset"] = {"val": {"source": "package_val"}}
        config, _, _ = self.load()
        self.assertEqual(config["Trainer"]["max_epochs"], 9)
        self.assertEqual(config["Dataset"]["val"]["source"], "package_val")
        self.assertEqual(config["Dataset"]["train"]["source"], "train")
        self.assertEqual(config["Model"], self.registered["Model"])

    def test_fallback_does_not_mix_arguments_from_a_different_component(self):
        self.training["Optimizer"] = {
            "__class_name__": "Adam",
            "__init_params__": {"beta1": 0.9},
        }
        self.training_path.write_text(json.dumps(self.training))
        self.registered["Optimizer"] = {
            "__class_name__": "SGD",
            "__init_params__": {"momentum": 0.8},
        }
        config, _, _ = self.load(mode="train")
        self.assertEqual(config["Optimizer"], self.registered["Optimizer"])

    def test_production_package_resolution_uses_registry_url_and_package_helpers(self):
        self.package_config.write_text(json.dumps(self.registered))
        calls = []
        models = types.ModuleType("ppmat.models")
        models.MODEL_REGISTRY = {"chgnet_mptrj": "https://example/package.zip"}
        utils = types.ModuleType("ppmat.utils")
        utils.download = types.SimpleNamespace(
            get_weights_path_from_url=lambda url: calls.append(("download", url))
            or "/download/extracted"
        )
        packages = types.ModuleType("ppmat.utils.model_package")
        packages.resolve_model_package_dir = lambda name, path: calls.append(
            ("directory", name, path)
        ) or str(self.package)
        packages.get_model_config_path = lambda name, path: calls.append(
            ("config", name, path)
        ) or str(self.package_config)
        with patch.dict(
            sys.modules,
            {
                "ppmat.models": models,
                "ppmat.utils": utils,
                "ppmat.utils.model_package": packages,
            },
        ):
            config, directory, path = self.worker.resolve_registered_package(
                "chgnet_mptrj"
            )
        self.assertEqual(config, self.registered)
        self.assertEqual(directory, self.package)
        self.assertEqual(path, self.package_config)
        self.assertEqual(calls[0], ("download", "https://example/package.zip"))
        self.assertEqual(calls[1], ("directory", "chgnet_mptrj", "/download/extracted"))
        self.assertEqual(calls[2], ("config", "chgnet_mptrj", str(self.package)))

    def test_only_existing_dependency_file_paths_can_be_remapped(self):
        self.registered["Model"]["__init_params__"]["encoder_cfg"] = {
            "pretrained_path": "old.pdparams",
            "width": 128,
        }
        config, _, _ = self.load(
            overrides=["Model.__init_params__.encoder_cfg.pretrained_path=new.pdparams"]
        )
        self.assertEqual(
            config["Model"]["__init_params__"]["encoder_cfg"],
            {"pretrained_path": "new.pdparams", "width": 128},
        )
        with self.assertRaisesRegex(ValueError, "absent from registered package"):
            self.load(overrides=["Model.__init_params__.extra.pretrained_path=x"])

    def test_registered_architecture_and_checkpoint_overrides_are_rejected(self):
        for options in (
            {"overrides": ["Model.__init_params__.width=128"]},
            {"overrides": ["Model.__class_name__=AnotherModel"]},
            {"overrides": ["Vocabulary.elements=[Xe]"]},
            {"checkpoint": "/tmp/another.pdparams"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(**options)

    def test_explicit_execution_and_dataset_overrides_are_preserved(self):
        config, _, _ = self.load(
            overrides=[
                "Execution.__init_params__.full_graph=false",
                "Dataset.val.source=custom_val",
            ]
        )
        self.assertFalse(config["Execution"]["__init_params__"]["full_graph"])
        self.assertEqual(config["Dataset"]["val"]["source"], "custom_val")
        self.assertEqual(config["Model"], self.registered["Model"])

    def test_sot_evidence_excludes_unexecuted_phi_and_old_programs(self):
        obj = types.SimpleNamespace

        def wrapper(names, *, first=False, cinn=True):
            ops = [obj(name=lambda name=name: name) for name in names]
            forward = obj(global_block=lambda: obj(ops=ops))
            partial = obj(
                _backend=obj(is_cinn=lambda: cinn), program=obj(forward_program=forward)
            )
            return obj(is_first_call=first, is_training=True, partial_program=partial)

        jit = ["cinn_runtime.jit_kernel", "pd_kernel.phi_kernel"]
        cache = {
            1: wrapper(jit),
            2: wrapper(jit, first=True),
            3: wrapper(jit, cinn=False),
            4: wrapper(jit),
            5: wrapper(["pd_op.add"]),
        }
        self.assertEqual(self.worker.sot_training_evidence(cache, {1}), (2, 1))

    def test_missing_sot_observer_preserves_training_failure(self):
        key = "paddle.jit.sot.symbolic.compile_cache"
        provenance = {}
        with patch.dict(sys.modules, {key: None}):
            with self.assertRaisesRegex(RuntimeError, "unsupported gradient"):
                with self.worker.verify_mlip_sot_training(provenance, True):
                    raise RuntimeError("unsupported gradient")
            with self.assertRaisesRegex(RuntimeError, "Cannot verify SOT"):
                with self.worker.verify_mlip_sot_training({}, True):
                    pass
            with self.worker.verify_mlip_sot_training({}, False):
                pass
        self.assertIn("sot_evidence_error", provenance)

    def test_default_ast_options_are_the_same_for_both_backend_configs(self):
        eager, _, _ = self.load(backend="eager")
        cinn, _, _ = self.load(backend="cinn")
        self.assertEqual(eager, cinn)
        self.assertTrue(cinn["Execution"]["__init_params__"]["full_graph"])

    def test_package_without_local_training_yaml_can_be_used_if_self_contained(self):
        self.registered.update(
            {
                key: value
                for key, value in self.training.items()
                if key in {"Dataset", "Trainer", "Optimizer", "Metric"}
            }
        )
        config, _, _ = self.load(config=None)
        self.assertEqual(config["Model"], self.registered["Model"])

    def test_registered_default_caches_are_private_to_each_case_and_backend_pair(self):
        config = {
            "Model": copy.deepcopy(self.registered["Model"]),
            "Dataset": {
                split: {
                    "dataset": {
                        "__class_name__": "QM9Dataset",
                        "__init_params__": {
                            "path": "/original/qm9/" + split + ".csv",
                            "cache_path": "/shared/default-cache",
                            "statistics_cache_path": "/original/full-statistics",
                        },
                    }
                }
                for split in ("train", "val")
            },
        }
        config["Dataset"]["val"]["dataset"]["__init_params__"].pop("cache_path")
        eager, cinn, other = (copy.deepcopy(config) for _ in range(3))
        base = self.root / "case_a/train"
        self.worker.isolate_registered_dataset_caches(
            eager, dict(self.request, backend="eager"), base / "eager.json"
        )
        self.worker.isolate_registered_dataset_caches(
            cinn, self.request, base / "cinn.json"
        )
        self.worker.isolate_registered_dataset_caches(
            other,
            dict(self.request, case="case_b", registered_model="case_b"),
            self.root / "case_b/train/eager.json",
        )
        self.assertEqual(eager, cinn)
        for split in ("train", "val"):
            params = eager["Dataset"][split]["dataset"]["__init_params__"]
            self.assertEqual(
                params["cache_path"],
                str(base / "dataset_cache/Dataset" / split / "dataset"),
            )
            self.assertNotEqual(
                params["cache_path"],
                other["Dataset"][split]["dataset"]["__init_params__"]["cache_path"],
            )
            self.assertEqual(
                params["statistics_cache_path"], "/original/full-statistics"
            )
        self.assertEqual(eager["Model"], config["Model"])
        self.assertEqual(
            config["Dataset"]["train"]["dataset"]["__init_params__"]["cache_path"],
            "/shared/default-cache",
        )

    def test_explicit_cache_overrides_are_respected_including_parent_mappings(self):
        self.registered["Dataset"] = {
            "dataset": {
                "__class_name__": "JarvisDataset",
                "__init_params__": {"path": "/original/jarvis"},
            },
            "split_dataset_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
        }
        for override, expected in (
            (
                "Dataset.dataset.__init_params__.cache_path=/explicit/cache",
                "/explicit/cache",
            ),
            (
                "Dataset.dataset.__init_params__={cache_path: /explicit/cache}",
                "/explicit/cache",
            ),
            (
                "Dataset.dataset={__init_params__: {cache_path: /explicit/cache}}",
                "/explicit/cache",
            ),
            (
                "Dataset={dataset: {__init_params__: {cache_path: /explicit/cache}}}",
                "/explicit/cache",
            ),
            ("Dataset.dataset.__init_params__.cache_path=null", None),
        ):
            with self.subTest(override=override):
                config, _, _ = self.load(overrides=[override])
                self.worker.isolate_registered_dataset_caches(
                    config,
                    dict(self.request, overrides=[override]),
                    self.root / "registered/infer/eager.json",
                )
                self.assertEqual(
                    config["Dataset"]["dataset"]["__init_params__"]["cache_path"],
                    expected,
                )

    def test_legacy_dataset_cache_configuration_remains_unchanged(self):
        config = {
            "Dataset": {
                "dataset": {
                    "__class_name__": "QM9Dataset",
                    "__init_params__": {"cache_path": "/legacy/cache"},
                }
            }
        }
        original = copy.deepcopy(config)
        request = dict(self.request)
        request.pop("registered_model")
        self.worker.isolate_registered_dataset_caches(
            config, request, self.root / "legacy/eager.json"
        )
        self.assertEqual(config, original)

    def test_labelled_dataset_must_contain_the_registered_target(self):
        model = {"__init_params__": {"property_name": "band_gap"}}
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "band_gap"):
            self.worker.validate_labelled_batches(
                model, [{"formation_energy_per_atom": 1.2}]
            )
        self.worker.validate_labelled_batches(model, [{"band_gap": 2.3}])
        self.worker.validate_labelled_batches(
            {"__init_params__": {"property_names": ["energy", "force"]}},
            [{"energy": 1.0, "force": [0.0]}],
        )

    def test_missing_registered_local_input_does_not_construct_any_loader(self):
        for path in (None, str(self.root / "missing.csv")):
            config = {
                "val": {
                    "dataset": {
                        "__class_name__": "QM9Dataset",
                        "__init_params__": {"path": path},
                    }
                }
            }
            calls = []
            with self.subTest(path=path), self.assertRaises(
                self.worker.BenchmarkUnconfigured
            ):
                self.worker.build_benchmark_loaders(
                    config,
                    "val",
                    registered=True,
                    build_loader=lambda *args, **kwargs: calls.append(args),
                )
            self.assertEqual(calls, [])

    def test_preflight_ignores_cache_outputs_and_unselected_split(self):
        source = self.root / "present.csv"
        source.write_text("label\n1\n")
        config = {
            "val": {
                "dataset": {
                    "__class_name__": "QM9Dataset",
                    "__init_params__": {
                        "path": str(source),
                        "cache_path": str(self.root / "not-yet-created-cache"),
                    },
                }
            },
            "train": {"dataset": {"__init_params__": {"path": None}}},
        }
        received = []
        result = self.worker.build_benchmark_loaders(
            config,
            "val",
            registered=True,
            build_loader=lambda cfg, **kwargs: received.append(cfg) or "loader",
        )
        self.assertEqual(result, {"val": "loader"})
        self.assertEqual(received, [config["val"]])

    def test_statistics_input_preflight_happens_before_any_loader(self):
        source = self.root / "present.csv"
        source.touch()
        config = {
            "val": {"dataset": {"__init_params__": {"path": str(source)}}},
            "train": {"dataset": {"__init_params__": {"path": None}}},
        }
        calls = []
        with self.assertRaises(self.worker.BenchmarkUnconfigured):
            self.worker.build_benchmark_loaders(
                config,
                "val",
                registered=True,
                require_train=True,
                build_loader=lambda *args, **kwargs: calls.append(args),
            )
        self.assertEqual(calls, [])

    def test_shared_split_preflight_and_legacy_loader_behavior(self):
        config = {
            "dataset": {"__init_params__": {"path": None}},
            "split_dataset_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
        }
        calls = []

        def loader(cfg, **kwargs):
            calls.append(cfg)
            return {"train": "loader"}

        with self.assertRaises(self.worker.BenchmarkUnconfigured):
            self.worker.build_benchmark_loaders(
                config,
                "train",
                registered=True,
                build_loader=loader,
            )
        self.assertEqual(calls, [])
        self.assertEqual(
            self.worker.build_benchmark_loaders(
                config,
                "train",
                registered=False,
                build_loader=loader,
            ),
            {"train": "loader"},
        )
        self.assertEqual(calls, [config])

    def test_mattersim_uses_configured_energy_force_and_stress_targets(self):
        config = {
            "__class_name__": "M3GNet",
            "__init_params__": {
                "energy_key": "E",
                "force_key": "F",
                "stress_key": None,
            },
        }
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "F"):
            self.worker.validate_labelled_batches(config, [{"E": 1.0}])
        self.worker.validate_labelled_batches(config, [{"E": 1.0, "F": [0.0]}])
        default = {"__class_name__": "M3GNet", "__init_params__": {}}
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "stress"):
            self.worker.validate_labelled_batches(
                default, [{"energy": 1.0, "force": []}]
            )

    def test_spherenet_requires_force_label_only_for_force_derivatives(self):
        config = {
            "__class_name__": "SphereNet",
            "__init_params__": {"property_name": "E", "derivative_properties": "force"},
        }
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "force"):
            self.worker.validate_labelled_batches(config, [{"E": 1.0}])
        config["__init_params__"]["force_key"] = "F"
        self.worker.validate_labelled_batches(config, [{"E": 1.0, "F": []}])
        config["__init_params__"]["derivative_properties"] = None
        self.worker.validate_labelled_batches(config, [{"E": 1.0}])

    def test_sfin_uses_default_or_overridden_target_name(self):
        config = {"__class_name__": "SFIN", "__init_params__": {}}
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "gt_enhance"):
            self.worker.validate_labelled_batches(config, [{"noisy": []}])
        config["__init_params__"]["target_name"] = "gt_detect"
        with self.assertRaisesRegex(self.worker.BenchmarkUnconfigured, "gt_detect"):
            self.worker.validate_labelled_batches(config, [{"gt_enhance": []}])
        self.worker.validate_labelled_batches(config, [{"gt_detect": []}])

    def test_missing_required_sections_are_unconfigured_instead_of_skipped(self):
        for mode, missing in (("infer", "Metric"), ("train", "Optimizer")):
            fallback = copy.deepcopy(self.training)
            fallback.pop(missing)
            self.training_path.write_text(json.dumps(fallback))
            with self.subTest(mode=mode), self.assertRaises(
                self.worker.BenchmarkUnconfigured
            ) as raised:
                self.load(mode=mode)
            self.assertIn(missing, str(raised.exception))
        with self.assertRaises(self.worker.BenchmarkUnconfigured):
            self.load(config=None)

    def test_production_checkpoint_selection_is_used_and_observed(self):
        best = self.package / "best.pdparams"
        latest = self.package / "latest.pdparams"
        best.write_bytes(b"actual best checkpoint")
        latest.write_bytes(b"different latest checkpoint")
        received = []

        def terminal_loader(path, model):
            received.append((path, model))

        module = types.SimpleNamespace(_load_pretrain_from_path=terminal_loader)

        def production_load(model, path, weights_name=None):
            self.assertEqual(path, str(self.package))
            self.assertIsNone(weights_name)
            module._load_pretrain_from_path(str(best.with_suffix("")), model)

        module.load_pretrain = production_load
        model = object()
        result = self.worker.load_registered_checkpoint(
            model, self.package, None, save_load_module=module
        )
        self.assertEqual(received, [(str(best.with_suffix("")), model)])
        self.assertIs(module._load_pretrain_from_path, terminal_loader)
        self.assertEqual(result["checkpoint_path"], str(best))
        self.assertEqual(
            result["checkpoint_hash"], hashlib.sha256(best.read_bytes()).hexdigest()
        )

    def test_checkpoint_observer_is_restored_after_load_failure(self):
        def terminal_loader(path, model):
            raise RuntimeError("original loader failed")

        module = types.SimpleNamespace(_load_pretrain_from_path=terminal_loader)
        module.load_pretrain = (
            lambda model, path, name: module._load_pretrain_from_path(
                "not-a-checkpoint", model
            )
        )
        with self.assertRaisesRegex(RuntimeError, "original loader failed"):
            self.worker.load_registered_checkpoint(
                object(), self.package, None, save_load_module=module
            )
        self.assertIs(module._load_pretrain_from_path, terminal_loader)

    def test_legacy_explicit_yaml_remains_supported(self):
        request = dict(self.request)
        request.pop("registered_model")
        request["overrides"] = ["Model.__init_params__.width=55"]
        config, directory = self.worker.load_benchmark_config(request)
        self.assertIsNone(directory)
        self.assertEqual(config["Model"]["__init_params__"]["width"], 55)

    def test_unconfigured_worker_record_retains_request_and_partial_provenance(self):
        request = self.root / "request.json"
        output = self.root / "output.json"
        request.write_text(json.dumps(self.request))
        paddle = types.ModuleType("paddle")
        paddle.set_device = lambda device: None
        paddle.is_compiled_with_cuda = lambda: True
        paddle.base = types.SimpleNamespace(is_compiled_with_cinn=lambda: True)

        def unavailable(job, destination, provenance):
            provenance["package_config_hash"] = "registered-config-fingerprint"
            raise self.worker.BenchmarkUnconfigured("No labelled Metric")

        with patch.dict(sys.modules, {"paddle": paddle}), patch(
            "builtins.print"
        ), patch.object(
            self.worker, "build_workflow", side_effect=unavailable
        ), patch.object(
            sys, "argv", ["worker", "--request", str(request), "--output", str(output)]
        ), self.assertRaises(
            SystemExit
        ) as raised:
            self.worker.main()
        self.assertEqual(raised.exception.code, 1)
        record = json.loads(output.read_text())
        self.assertEqual(record["status"], "unconfigured")
        self.assertEqual(record["registered_model"], "chgnet_mptrj")
        self.assertEqual(record["package_config_hash"], "registered-config-fingerprint")
        self.assertEqual(record["error"], "No labelled Metric")


if __name__ == "__main__":
    unittest.main()
