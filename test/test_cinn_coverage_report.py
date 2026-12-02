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

"""CPU regressions for complete registered-weight coverage accounting."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmark/cinn"


def load_report():
    spec = importlib.util.spec_from_file_location(
        "coverage_accuracy_report", SCRIPTS / "accuracy_report.py"
    )
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    return report


def registered_record(backend, case="model_00", mode="train"):
    return {
        "schema_version": 1,
        "case": case,
        "registered_model": case,
        "mode": mode,
        "backend": backend,
        "run_id": "same-settings",
        "status": "passed",
        "config_hash": "same-config",
        "initial_state_hash": "same-weights",
        "batch_hash": "same-batches",
        "cuda_visible_devices": "0",
        "paddle_version": "3.3.1",
        "source_revision": "revision",
        "steps": 1,
        "repeats": 2,
        "warmup": 1,
        "seed": 2026,
        "first_seconds": 1.0,
        "warm_seconds": [0.04, 0.04] if backend == "eager" else [0.02, 0.02],
        "loss": {"loss": [1.0, 0.5]},
        "metric": {"energy": [0.2, 0.2]} if mode == "infer" else {},
        "runtime_keys": [f"cinn:{'train' if mode == 'train' else 'eval'}:forward"],
        "package_config_hash": "a" * 64,
        "checkpoint_hash": "b" * 64,
        "model_config_hash": "c" * 64,
    }


def write_backend(root, record):
    path = root / record["case"] / record["mode"] / (record["backend"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


class RegisteredCoverageReportTests(unittest.TestCase):
    def setUp(self):
        self.report = load_report()

    def test_registered_pair_requires_the_same_package_checkpoint_and_model(self):
        eager, cinn = registered_record("eager"), registered_record("cinn")
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row.get("registered_model"), "model_00")
        self.assertEqual(row["status"], "passed")
        for field in (
            "registered_model",
            "package_config_hash",
            "checkpoint_hash",
            "model_config_hash",
        ):
            with self.subTest(field=field):
                other = dict(cinn, **{field: "d" * 64})
                row = self.report.compare_pair(eager, other, 1e-5, 1e-4)
                self.assertEqual(row["status"], "invalid")
                self.assertNotIn("speedup", row)
                self.assertIn(field, row["error"])

    def test_missing_or_empty_registered_provenance_never_qualifies(self):
        for field in ("package_config_hash", "checkpoint_hash", "model_config_hash"):
            for value in (None, "", "not-a-checkpoint-hash"):
                with self.subTest(field=field, value=value):
                    eager, cinn = registered_record("eager"), registered_record("cinn")
                    eager[field] = cinn[field] = value
                    row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
                    self.assertEqual(row["status"], "invalid")
                    self.assertNotIn("speedup", row)

    def test_empty_registered_model_identity_never_qualifies(self):
        for value in (None, "", ["model_00"]):
            with self.subTest(value=value):
                eager, cinn = registered_record("eager"), registered_record("cinn")
                eager["registered_model"] = cinn["registered_model"] = value
                row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
                self.assertEqual(row["status"], "invalid")
                self.assertIn("registered_model", row["error"])

    def test_unconfigured_is_distinct_from_accuracy_or_execution_failure(self):
        eager, cinn = registered_record("eager"), registered_record("cinn")
        for record in (eager, cinn):
            record.update(status="unconfigured", error="Metric is not configured")
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "unconfigured")
        self.assertEqual(row.get("registered_model"), "model_00")
        self.assertIn("Metric", row["error"])
        self.assertNotIn("speedup", row)
        eager["status"] = "passed"
        self.assertEqual(
            self.report.compare_pair(eager, cinn, 1e-5, 1e-4)["status"],
            "unconfigured",
        )
        eager.update(status="failed", error="CUDA compiler crashed")
        row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
        self.assertEqual(row["status"], "invalid")
        self.assertIn("CUDA compiler crashed", row["error"])

    def test_unconfigured_cannot_mask_a_missing_backend_or_wrong_identity(self):
        cinn = registered_record("cinn")
        cinn.update(status="unconfigured", error="Missing labels")
        self.assertEqual(
            self.report.compare_pair(None, cinn, 1e-5, 1e-4)["status"], "invalid"
        )
        eager = registered_record("eager", case="wrong_model")
        self.assertEqual(
            self.report.compare_pair(eager, cinn, 1e-5, 1e-4)["status"], "invalid"
        )

    def test_unconfigured_requires_request_identity_and_a_reason(self):
        for key in ("case", "mode", "run_id", "error"):
            with self.subTest(key=key):
                eager, cinn = registered_record("eager"), registered_record("cinn")
                for rec in (eager, cinn):
                    rec.update(status="unconfigured", error="Missing Metric")
                    rec.pop(key)
                row = self.report.compare_pair(eager, cinn, 1e-5, 1e-4)
                self.assertEqual(row["status"], "invalid")
                self.assertNotIn("speedup", row)

    def test_all_79_models_remain_in_158_pair_coverage_when_results_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = [
                {
                    "case": f"model_{i:02d}",
                    "registered_model": f"model_{i:02d}",
                    "mode": mode,
                }
                for i in range(79)
                for mode in ("train", "infer")
            ]
            (root / "selection.json").write_text(json.dumps(jobs))
            for backend in ("eager", "cinn"):
                write_backend(root, registered_record(backend))
                missing_metric = registered_record(backend, mode="infer")
                missing_metric.update(status="unconfigured", error="Missing Metric")
                write_backend(root, missing_metric)
            summary = self.report.write_report(
                root, [("model_00", "train")], 1e-5, 1e-4
            )
            self.assertEqual(summary["pairs"], 158)
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["failed"], 157)
            coverage = summary["coverage"]
            self.assertEqual(coverage["registered_models"], 79)
            self.assertEqual(coverage["requested_pairs"], 158)
            self.assertEqual(coverage["reported_pairs"], 158)
            self.assertEqual(
                coverage["status_counts"],
                {
                    "passed": 1,
                    "accuracy_failed": 0,
                    "execution_failed": 156,
                    "unconfigured": 1,
                },
            )
            self.assertEqual(len(coverage["missing_pairs"]), 156)
            self.assertEqual(len(coverage["models"]), 79)
            self.assertEqual(coverage["models_with_successful_execution"], 1)
            self.assertEqual(coverage["models_fully_passed"], 0)
            self.assertFalse(coverage["all_pairs_passed"])
            by_pair = {(x["case"], x["mode"]): x for x in summary["results"]}
            self.assertEqual(
                by_pair[("model_78", "infer")]["registered_model"], "model_78"
            )
            self.assertIn("unconfigured", (root / "comparison.md").read_text())
            self.assertIn(
                "registered_model",
                (root / "comparison.csv").read_text().splitlines()[0],
            )

    def test_cli_rebuilds_missing_pairs_from_the_registered_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = [
                {"case": "model_00", "registered_model": "model_00", "mode": mode}
                for mode in ("train", "infer")
            ]
            (root / "selection.json").write_text(json.dumps(jobs))
            for backend in ("eager", "cinn"):
                rec = registered_record(backend)
                rec.update(status="unconfigured", error="Dataset is not configured")
                write_backend(root, rec)
                write_backend(root, registered_record(backend, case="stale_model"))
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
            self.assertEqual(summary["pairs"], 2)
            self.assertEqual(summary["results"][0]["status"], "unconfigured")
            self.assertEqual(summary["results"][1]["status"], "invalid")

    def test_renamed_unconfigured_record_is_not_accepted_for_another_case(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend in ("eager", "cinn"):
                rec = registered_record(backend)
                rec.update(status="unconfigured", error="Missing Metric")
                path = root / "different_case/train" / (backend + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec))
            summary = self.report.write_report(
                root, [("different_case", "train")], 1e-5, 1e-4
            )
            self.assertEqual(summary["results"][0]["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
