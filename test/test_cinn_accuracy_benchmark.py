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

"""CPU-only regression tests for CINN accuracy/performance orchestration.

Run with python -m unittest discover -s test -p test_cinn_accuracy_benchmark.py.
No Paddle installation or downloaded model/data is needed.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmark" / "cinn"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parents[1])]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(backend, mode="infer"):
    return {
        "schema_version": 1,
        "case": "tiny",
        "mode": mode,
        "backend": backend,
        "run_id": "same-settings",
        "status": "passed",
        "config_hash": "same-config",
        "initial_state_hash": "same-weights",
        "batch_hash": "same-batches",
        "cuda_visible_devices": "0",
        "paddle_version": "3.2",
        "source_revision": "revision",
        "steps": 2,
        "repeats": 2,
        "warmup": 1,
        "seed": 42,
        "first_seconds": 4.0,
        "warm_seconds": [0.04, 0.04] if backend == "eager" else [0.02, 0.02],
        "loss": {"loss": [1.0, 0.5]},
        "metric": {"energy": [0.2, 0.2]} if mode == "infer" else {},
        "runtime_keys": [f"cinn:{'eval' if mode == 'infer' else 'train'}:forward"],
    }


class SyntheticInferenceTests(unittest.TestCase):
    def test_summary_uses_workflow_names_and_counts_only_reported_cases(self):
        runner = load_script("run_synthetic")
        cases = [
            {"case": "dimenetpp", "status": "PASS"},
            {"case": "dimenetpp_molecule", "status": "CASE_ERROR", "error": "skip"},
            {"case": "spherenet", "status": "PASS"},
            {"case": "spherenet_force", "status": "CINN_ERROR", "error": "failed"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner.write_summary(cases, root, Namespace(stages=["infer"]))
            text = (root / "summary.md").read_text(encoding="utf-8")
            data = json.loads((root / "summary.json").read_text(encoding="utf-8"))

        self.assertEqual(
            [item["case"] for item in data["cases"]],
            ["dimenetpp", "spherenet_qm9", "spherenet_md17"],
        )
        self.assertNotIn("dimenetpp_molecule", text)
        self.assertIn("| spherenet_qm9 | PASS |", text)
        self.assertIn("spherenet_md17 (CINN_ERROR): failed", text)
        self.assertIn("Totals: CINN_ERROR=1, PASS=2", text)
        self.assertEqual(cases[-1]["case"], "spherenet_force")

    def test_nonfinite_output_on_either_backend_fails(self):
        runner = load_script("run_synthetic")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dynamic, cinn in ((np.nan, 5.0), (5.0, np.inf), (-np.inf, -np.inf)):
                with self.subTest(dynamic=dynamic, cinn=cinn):
                    np.savez(root / "infer_dynamic.npz", pred=[dynamic, 1.0])
                    np.savez(root / "infer_cinn.npz", pred=[cinn, 1.0])
                    self.assertIn("error", runner.compare_infer(root))


class AccuracyReportTests(unittest.TestCase):
    def setUp(self):
        self.report = load_script("accuracy_report")

    def test_full_epoch_reports_cold_time_and_catches_diverging_batches(self):
        eager, cinn = (record(backend, "train") for backend in ("eager", "cinn"))
        for item, seconds in ((eager, 4.0), (cinn, 2.0)):
            item.update(
                full_train_epoch=True,
                comparison_kind="full_train_epoch",
                samples_seen=3,
                train_samples=3,
                sample_order_hash="a" * 64,
                optimizer_steps=2,
                warmup=0,
                repeats=1,
                epoch_seconds=seconds,
                batch_loss={"loss": [0.2, 0.4]},
                loss={"loss": [0.3]},
            )
            del item["warm_seconds"], item["first_seconds"]
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(
            (row["status"], row["speedup"], row["samples_seen"]), ("passed", 2.0, 3)
        )
        eager["train_split_indices_hash"] = "c" * 64
        cinn["train_split_indices_hash"] = "d" * 64
        invalid = self.report.compare_pair(eager, cinn, 0, 0)
        self.assertIn(
            "Incomparable full-epoch train_split_indices_hash", invalid["error"]
        )
        cinn["train_split_indices_hash"] = eager["train_split_indices_hash"]
        cinn["batch_loss"]["loss"] = [0.25, 0.35]
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "accuracy_failed")
        self.assertEqual(row["batch_loss_summary"]["loss"]["violations"], 2)
        self.assertNotIn("speedup", row)
        cinn["sample_order_hash"] = "b" * 64
        self.assertEqual(
            self.report.compare_pair(eager, cinn, 0, 0)["status"], "invalid"
        )
        cinn["samples_seen"] = 2
        with self.assertRaisesRegex(ValueError, "Incomplete training sample coverage"):
            self.report.validate_record(cinn)

    def test_optional_label_masks_and_optimizer_batch_aggregates(self):
        eager, cinn = (record(backend, "train") for backend in ("eager", "cinn"))
        for item in (eager, cinn):
            item.update(
                full_train_epoch=True,
                comparison_kind="full_train_epoch",
                steps=5,
                repeats=1,
                warmup=0,
                train_samples=5,
                samples_seen=5,
                optimizer_steps=3,
                gradient_accumulation_steps=2,
                sample_order_hash="a" * 64,
                epoch_seconds=1.0,
                label_masked_loss_keys=["magmom", "stress"],
                loss={"loss": [1.0]},
                batch_loss={
                    "loss": [1.0] * 5,
                    "magmom": [None, None, 2.0, None, None],
                    "stress": [None] * 5,
                },
            )
        row = self.report.compare_pair(eager, cinn, 0, 0)
        self.assertEqual(row["status"], "passed")
        magmom = row["batch_loss_summary"]["magmom"]
        self.assertEqual(
            (magmom["compared_batches"], magmom["missing_both"], magmom["worst_batch"]),
            (1, 4, 3),
        )
        self.assertIsNone(row["batch_loss_summary"]["stress"]["max_abs_diff"])
        cinn["batch_loss"]["magmom"] = [None, 2.0, None, None, None]
        cinn["loss"]["magmom"] = [2.0]
        row = self.report.compare_pair(eager, cinn, 0, 0)
        self.assertEqual(row["status"], "accuracy_failed")
        stats = row["batch_loss_summary"]["magmom"]
        self.assertEqual(
            (stats["compared_batches"], stats["missing_eager"], stats["missing_cinn"]),
            (0, 1, 1),
        )
        self.assertNotIn("speedup", row)
        eager["batch_loss"]["loss"][0] = None
        with self.assertRaisesRegex(ValueError, "Incomplete or nonfinite"):
            self.report.validate_record(eager)

    def test_mlip_sot_training_requires_evidence_of_a_jit_forward(self):
        cinn = record("cinn", "train")
        cinn.update(registered_model="chgnet_mptrj", capture_method="sot")
        cinn.update({key: "a" * 64 for key in self.report.REGISTERED_HASH_FIELDS})
        for graphs, kernels in ((None, None), (0, 0), (3, 0), (0, 1), (True, 1)):
            cinn.update(sot_train_graphs=graphs, sot_forward_jit_kernels=kernels)
            with self.assertRaisesRegex(ValueError, "No verified SOT"):
                self.report.validate_record(cinn)
        cinn.update(sot_train_graphs=3, sot_forward_jit_kernels=1)
        self.report.validate_record(cinn)

    def test_inference_checks_loss_and_metric_and_reports_speedup(self):
        row = self.report.compare_pair(record("eager"), record("cinn"), 1e-5, 1e-4)
        self.assertEqual(row["status"], "passed")
        self.assertEqual(row["speedup"], 2.0)
        self.assertEqual(row["eager_ms_per_step"], 20.0)
        self.assertEqual(row["cinn_ms_per_step"], 10.0)
        self.assertEqual(row["loss_accuracy"], "passed")
        self.assertEqual(row["metric_accuracy"], "passed")
        self.assertEqual(row["eager_loss"], 0.75)
        self.assertEqual(row["cinn_loss"], 0.75)
        self.assertEqual(row["eager_metric"], {"energy": 0.2})
        self.assertEqual(row["cinn_metric"], {"energy": 0.2})

    def test_training_uses_loss_only_and_checks_every_repeat(self):
        eager, cinn = record("eager", "train"), record("cinn", "train")
        cinn["loss"]["loss"] = [1.2, 0.3]  # Same mean; different trajectory.
        cinn["metric"] = {"ignored": [999]}
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "accuracy_failed")
        self.assertEqual(row["metric_accuracy"], "not_required")
        self.assertAlmostEqual(row["loss_max_abs_diff"], 0.2)

    def test_matching_mean_cannot_hide_per_batch_loss_errors(self):
        eager, cinn = record("eager", "train"), record("cinn", "train")
        eager["loss"].update(
            {"loss/batch_000000": [1.0, 1.0], "loss/batch_000001": [3.0, 3.0]}
        )
        cinn["loss"].update(
            {"loss/batch_000000": [2.0, 2.0], "loss/batch_000001": [2.0, 2.0]}
        )
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "accuracy_failed")
        self.assertEqual(row["loss_max_abs_diff"], 1.0)

    def test_accuracy_failures_keep_timings_without_qualifying_speedup(self):
        for group in ("loss", "metric"):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                eager, cinn = record("eager"), record("cinn")
                cinn[group] = {key: [99.0, 99.0] for key in cinn[group]}
                for backend, data in (("eager", eager), ("cinn", cinn)):
                    path = root / "tiny/infer" / f"{backend}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(data))
                summary = self.report.write_report(root, [("tiny", "infer")], 0, 0)
                row = summary["results"][0]
                self.assertEqual(row["status"], "accuracy_failed")
                self.assertEqual(row["eager_ms_per_step"], 20.0)
                self.assertEqual(row["cinn_ms_per_step"], 10.0)
                self.assertNotIn("speedup", row)

    def test_training_never_depends_on_metric_payload(self):
        eager, cinn = record("eager", "train"), record("cinn", "train")
        cinn["metric"] = None
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "passed")

    def test_renamed_result_cannot_masquerade_as_another_case(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend in ("eager", "cinn"):
                path = root / "different_case/train" / f"{backend}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record(backend, "train")))
            summary = self.report.write_report(
                root, [("different_case", "train")], 1e-5, 1e-4
            )
            self.assertEqual(summary["failed"], 1)

    def test_metric_mismatch_missing_nonfinite_and_length_mismatch_fail(self):
        for metric in (
            {},
            {"energy": [0.9, 0.9]},
            {"energy": [float("nan"), 0.2]},
            {"energy": [0.2]},
        ):
            with self.subTest(metric=metric):
                cinn = record("cinn")
                cinn["metric"] = metric
                row = self.report.compare_pair(record("eager"), cinn, 1e-5, 1e-4)
                self.assertEqual(row["status"], "accuracy_failed")

    def test_missing_loss_on_both_sides_never_passes(self):
        eager, cinn = record("eager", "train"), record("cinn", "train")
        eager["loss"] = cinn["loss"] = {}
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "accuracy_failed")

    def test_mismatched_inputs_or_gpu_and_invalid_timing_are_not_comparable(self):
        for field, value in (
            ("initial_state_hash", "other"),
            ("batch_hash", "other"),
            ("cuda_visible_devices", "1"),
            ("run_id", "old"),
            ("warm_seconds", [0.0, 0.0]),
            ("runtime_keys", []),
        ):
            with self.subTest(field=field):
                cinn = record("cinn")
                cinn[field] = value
                row = self.report.compare_pair(record("eager"), cinn, 1e-5, 1e-4)
                self.assertEqual(row["status"], "invalid")
                self.assertNotIn("speedup", row)

    def test_reports_include_failed_pairs_and_return_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend in ("eager", "cinn"):
                path = root / "tiny" / "infer" / f"{backend}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                data = record(backend)
                if backend == "cinn":
                    data["metric"]["energy"] = [1.0, 1.0]
                path.write_text(json.dumps(data))
            process = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "accuracy_report.py"),
                    "--root",
                    str(root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(process.returncode, 1, process.stderr)
            summary = json.loads((root / "comparison.json").read_text())
            self.assertEqual(summary["failed"], 1)
            self.assertTrue((root / "comparison.csv").is_file())
            self.assertIn("accuracy_failed", (root / "comparison.md").read_text())


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.runner = load_script("run_accuracy_matrix")

    def test_dry_run_selects_cases_without_paddle(self):
        process = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "run_accuracy_matrix.py"),
                "--manifest",
                str(SCRIPTS / "cases.json"),
                "--cases",
                "megnet",
                "--modes",
                "train",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        plan = json.loads(process.stdout)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["case"], "megnet")
        self.assertEqual(plan[0]["mode"], "train")
        self.assertEqual(plan[0]["backends"], ["eager", "cinn"])

    def test_full_epoch_rejects_fixed_subset_and_batch_limit(self):
        command = [
            sys.executable,
            str(SCRIPTS / "run_accuracy_matrix.py"),
            "--manifest",
            str(SCRIPTS / "cases.json"),
            "--full-train-epoch",
            "--dry-run",
        ]
        for args, error in (([], "train_samples"), (["--steps", "1"], "fixed-batch")):
            with self.subTest(args=args):
                result = subprocess.run(
                    command + args, capture_output=True, text=True, check=False
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)

    def test_partial_preparation_cannot_shrink_epoch_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full_epoch_cases.json"
            path.write_text(
                json.dumps(
                    {
                        "requested_models": ["first", "second"],
                        "cases": [{"name": "first"}],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "missing: second"):
                self.runner.load_cases(path)

    def test_resume_rejects_old_settings_and_incomplete_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            data = record("eager")
            path.write_text(json.dumps(data))
            self.assertTrue(
                self.runner.valid_result(
                    path, "tiny", "infer", "eager", "same-settings"
                )
            )
            self.assertFalse(
                self.runner.valid_result(
                    path, "tiny", "infer", "eager", "changed-settings"
                )
            )
            data["metric"] = {}
            path.write_text(json.dumps(data))
            self.assertFalse(
                self.runner.valid_result(
                    path, "tiny", "infer", "eager", "same-settings"
                )
            )

    def test_invalid_case_names_and_duplicates_fail_before_launching(self):
        for cases in (
            [{"name": "../escape", "config": "README.md"}],
            [{"name": "x", "config": "README.md"}] * 2,
        ):
            with tempfile.TemporaryDirectory() as directory:
                manifest = Path(directory) / "cases.json"
                manifest.write_text(json.dumps({"cases": cases}))
                with self.assertRaises(ValueError):
                    self.runner.load_cases(manifest)

    def test_real_child_processes_produce_a_paired_report(self):
        # Only GPU computation is substituted. Launching, GPU assignment,
        # request/result files, validation and report generation are real.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / "worker.py"
            fixture = record("eager")
            worker.write_text(
                "import argparse, json, os\n"
                "from pathlib import Path\n"
                "p=argparse.ArgumentParser(); p.add_argument('--request'); "
                "p.add_argument('--output'); a=p.parse_args()\n"
                "r=json.loads(Path(a.request).read_text())\n"
                f"result={fixture!r}\n"
                "result.update(r, "
                "cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])\n"
                "result['warm_seconds']="
                "[0.04,0.04] if r['backend']=='eager' else [0.02,0.02]\n"
                "Path(a.output).write_text(json.dumps(result))\n"
            )
            job = {
                "case": "tiny",
                "mode": "infer",
                "run_id": "same-settings",
                "seed": 42,
            }
            with patch.object(self.runner, "WORKER", worker):
                self.runner.run_pair(job, root, "7", False, 10)
            summary = self.runner.write_report(root, [("tiny", "infer")], 1e-5, 1e-4)
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["results"][0]["speedup"], 2.0)
            self.assertTrue((root / "tiny/infer/cinn.log").exists())

    def test_timeout_cannot_reuse_a_stale_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / "worker.py"
            worker.write_text("import time; time.sleep(30)\n")
            result_path = root / "result.json"
            result_path.write_text(json.dumps(record("eager")))
            request = {
                "case": "tiny",
                "mode": "infer",
                "backend": "eager",
                "run_id": "same-settings",
                "seed": 42,
            }
            with patch.object(self.runner, "WORKER", worker):
                self.runner.run_worker(request, result_path, "0", 0.05)
            data = json.loads(result_path.read_text())
            self.assertEqual(data["status"], "failed")
            self.assertNotIn("warm_seconds", data)
            self.assertIn("timed out", data["error"])


class MeasurementTests(unittest.TestCase):
    def test_graph_numpy_conversion_cannot_recurse_into_itself(self):
        worker = load_script("benchmark_config")

        class Graph:
            def __init__(self):
                self.num_nodes = 2
                self.edges = [[0, 1]]
                self.node_feat = {"z": [1, 8]}
                self.edge_feat = {"distance": [1.0]}
                self.graph_node_index = [0, 2]

            def numpy(self):
                # PGL Graph.numpy() converts in place and returns self.
                return self

        graph = Graph()
        first = worker.fingerprint([{"graph": graph, "label": [0.25]}])
        self.assertEqual(
            first, worker.fingerprint([{"graph": Graph(), "label": [0.25]}])
        )
        graph.graph_node_index = [0, 1, 2]
        self.assertNotEqual(
            first, worker.fingerprint([{"graph": graph, "label": [0.25]}])
        )

    def test_warmup_state_is_reset_before_accuracy_and_timing(self):
        worker = load_script("benchmark_config")
        value = [0]

        def run():
            value[0] += 1
            return {"loss": float(value[0])}, {}

        def reset():
            value[0] = 0

        result = worker.measure_passes(run, lambda: None, reset, warmup=2, repeats=3)
        self.assertEqual(result["loss"], {"loss": [1.0, 2.0, 3.0]})
        self.assertEqual(len(result["warm_seconds"]), 3)
        self.assertGreater(result["first_seconds"], 0)

    def test_missing_metric_and_nonfinite_loss_fail_in_worker(self):
        worker = load_script("benchmark_config")
        for loss, metric in (
            ({"loss": float("nan")}, {"mae": 0.1}),
            ({"loss": 1.0}, {}),
        ):
            with self.subTest(loss=loss, metric=metric), self.assertRaises(ValueError):
                worker.measure_passes(
                    lambda loss=loss, metric=metric: (loss, metric),
                    lambda: None,
                    lambda: None,
                    warmup=0,
                    repeats=1,
                    require_metric=True,
                )


@unittest.skipUnless(
    importlib.util.find_spec("omegaconf"),
    "Optional YAML schema check requires OmegaConf",
)
class DefaultConfigTests(unittest.TestCase):
    def test_default_cases_have_complete_training_and_evaluation_configs(self):
        from omegaconf import OmegaConf

        cases = json.loads((SCRIPTS / "cases.json").read_text())["cases"]
        for case in cases:
            with self.subTest(case=case["name"]):
                cfg = OmegaConf.to_container(
                    OmegaConf.load(SCRIPTS.parents[1] / case["config"]), resolve=True
                )
                self.assertTrue({"Trainer", "Model", "Dataset"} <= cfg.keys())
                if "infer" in case.get("modes", ["train", "infer"]):
                    self.assertTrue(cfg.get("Metric"))


if __name__ == "__main__":
    unittest.main()
