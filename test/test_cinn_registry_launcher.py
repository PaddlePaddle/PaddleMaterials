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

"""CLI coverage tests that require neither Paddle nor model downloads."""

import importlib.util
import json
import queue
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "benchmark/cinn/run_accuracy_matrix.py"


class RegistryLauncherTests(unittest.TestCase):
    def load_runner(self):
        sys.path.insert(0, str(RUNNER.parent))
        spec = importlib.util.spec_from_file_location("registry_launcher", RUNNER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(RUNNER), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_default_keeps_all_weights_with_ml2ddb_inference_only(self):
        result = self.run_cli("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)
        self.assertEqual(len(jobs), 155)
        self.assertEqual(len({j["registered_model"] for j in jobs}), 79)
        for name in {j["registered_model"] for j in jobs}:
            modes = {j["mode"] for j in jobs if j["registered_model"] == name}
            self.assertEqual(
                modes,
                {"infer"}
                if name.startswith("mattergen_ml2ddb")
                else {"train", "infer"},
            )
        self.assertTrue(any(j["config"] is None for j in jobs))
        self.assertTrue(all(j["case"] == j["registered_model"] for j in jobs))

    def test_cache_root_is_part_of_every_backend_request_identity(self):
        result = self.run_cli("--dry-run", "--cache-root", "/tmp/cinn-private-cache")
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)
        self.assertTrue(
            all(
                job.get("cache_root") == str(Path("/tmp/cinn-private-cache").resolve())
                for job in jobs
            )
        )

    def test_timeout_retains_the_last_active_sampling_stage(self):
        module = self.load_runner()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / "child.py"
            child.write_text(
                "import argparse,json,time\nfrom pathlib import Path\n"
                "p=argparse.ArgumentParser();p.add_argument('--request');"
                "p.add_argument('--output');a=p.parse_args()\n"
                "Path(a.output).with_suffix('.stage.json').write_text("
                "json.dumps({'stage':'sample_metric_repeat_1'}))\ntime.sleep(10)\n"
            )
            module.WORKER = child
            path = root / "eager.json"
            module.run_worker(
                {
                    "case": "generation",
                    "mode": "infer",
                    "backend": "eager",
                    "run_id": "run",
                    "seed": 2026,
                },
                path,
                "0",
                0.3,
            )
            record = json.loads(path.read_text())
            self.assertEqual(record.get("failed_stage"), "sample_metric_repeat_1")
            self.assertIn("timed out", record["error"])

    def test_source_identity_includes_model_code_without_git_metadata(self):
        module = self.load_runner()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "ppmat/models/model.py"
            model.parent.mkdir(parents=True)
            model.write_text("original model code")
            module.ROOT = root
            with patch.object(
                module.subprocess, "run", return_value=types.SimpleNamespace(stdout=b"")
            ):
                before = module.source_identity()
                model.write_text("changed metric or model implementation")
                after = module.source_identity()
            self.assertNotEqual(before, after)

    def test_registered_selection_uses_shared_ast_before_pairing(self):
        result = self.run_cli(
            "--models",
            "chgnet_mptrj",
            "spherenet_md17_aspirin",
            "--modes",
            "infer",
            "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)
        self.assertEqual(len(jobs), 2)
        for job in jobs:
            self.assertIn("Execution.__init_params__.full_graph=true", job["overrides"])
            self.assertEqual(job["backends"], ["eager", "cinn"])

    def test_explicit_capture_override_is_not_replaced_by_default(self):
        result = self.run_cli(
            "--models",
            "chgnet_mptrj",
            "--modes",
            "infer",
            "--override",
            "Execution.__init_params__.full_graph=false",
            "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        values = json.loads(result.stdout)[0]["overrides"]
        self.assertIn("Execution.__init_params__.full_graph=false", values)
        self.assertNotIn("Execution.__init_params__.full_graph=true", values)

    def test_representative_preset_is_explicit(self):
        result = self.run_cli("--preset", "representative", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)
        self.assertEqual(len(jobs), 18)
        self.assertTrue(all(not j.get("registered_model") for j in jobs))

    def test_parent_execution_override_keeps_same_shared_policy(self):
        value = "Execution.__init_params__={full_graph: false}"
        result = self.run_cli(
            "--models",
            "chgnet_mptrj",
            "--modes",
            "infer",
            "--override",
            value,
            "--dry-run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        overrides = json.loads(result.stdout)[0]["overrides"]
        self.assertIn(value, overrides)
        self.assertNotIn("Execution.__init_params__.full_graph=true", overrides)

    def test_manifest_can_retain_registered_case_without_local_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "name": "ml2ddb",
                                "registered_model": "mattergen_ml2ddb",
                                "config": None,
                            }
                        ]
                    }
                )
            )
            result = self.run_cli("--manifest", str(path), "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0]["registered_model"], "mattergen_ml2ddb")
        self.assertIsNone(jobs[0]["config_file_hash"])

    def _run_unconfigured_child(self, delay, timeout):
        from unittest.mock import patch

        module = self.load_runner()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / "worker.py"
            worker.write_text(
                "import sys,json\nfrom pathlib import Path\n"
                "r=json.loads(Path(sys.argv[2]).read_text())\n"
                "r.update(status='unconfigured',error='Missing Metric')\n"
                "Path(sys.argv[4]).write_text(json.dumps(r))\n"
                f"import time; time.sleep({delay})\n"
                "sys.exit(2)\n"
            )
            request = dict(
                case="x",
                mode="infer",
                backend="cinn",
                seed=2026,
                run_id="same-settings",
            )
            result = root / "result.json"
            with patch.object(module, "WORKER", worker):
                module.run_worker(request, result, "1", timeout)
            return json.loads(result.read_text())

    def test_structured_unconfigured_exit_is_preserved(self):
        self.assertEqual(self._run_unconfigured_child(0, 10)["status"], "unconfigured")

    def test_timeout_overrides_an_unconfigured_record(self):
        self.assertEqual(self._run_unconfigured_child(1, 0.1)["status"], "failed")

    def test_registered_modes_are_serialized_on_one_gpu(self):
        from unittest.mock import patch

        module = self.load_runner()
        jobs = [dict(case="x", mode=mode) for mode in ("train", "infer")]
        for fail in (False, True):
            with self.subTest(fail=fail):
                gpus = queue.Queue()
                gpus.put("3")
                seen = []

                def fake_pair(job, output, gpu, resume, timeout):
                    seen.append((job["mode"], gpu))
                    self.assertTrue(gpus.empty())
                    if fail and job["mode"] == "infer":
                        raise RuntimeError("pair failed")

                with patch.object(module, "run_pair", side_effect=fake_pair):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "pair failed"):
                            module.run_group(jobs, Path("unused"), gpus, False, 10)
                    else:
                        module.run_group(jobs, Path("unused"), gpus, False, 10)
                self.assertEqual(seen, [("train", "3"), ("infer", "3")])
                self.assertEqual(gpus.get_nowait(), "3")
                self.assertTrue(gpus.empty())


if __name__ == "__main__":
    unittest.main()
