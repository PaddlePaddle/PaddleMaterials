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

"""Coverage and original-data regressions for full training epochs."""

import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from benchmark.cinn import prepare_epoch


class EpochInputsTests(unittest.TestCase):
    def test_checked_in_workflows_have_complete_training_sources(self):
        specs = prepare_epoch.source_specs()
        registered = prepare_epoch.enumerate_registered_cases()
        cases = [c for c in registered if "train" in c["modes"]]
        self.assertEqual(len(cases), 76)
        self.assertEqual(len(registered) - len(cases), 3)
        for case in cases:
            cfg = OmegaConf.to_container(OmegaConf.load(case["config"]), resolve=True)[
                "Dataset"
            ]
            node = cfg.get("train", cfg)["dataset"]
            key = prepare_epoch.source_key(case["name"], node)
            spec = specs[key]
            self.assertRegex(spec["checksum"], "^[0-9a-f]{64}$")
            count = spec["train_samples"]
            if isinstance(count, dict):
                names = node["__init_params__"].get("property_names") or []
                count = count["+".join(names)]
            self.assertTrue(count == "from_loader" or type(count) is int and count > 0)
        self.assertEqual(specs["high_level_water"]["train_samples"], 10)
        self.assertEqual(specs["mptrj"]["train_samples"], 1263476)
        self.assertEqual(specs["mp20cs"]["train_samples"]["dft_bulk_modulus"], 3418)

    def test_md17_generates_the_registered_training_split_from_full_trajectories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "md17_benzene2017.npz"
            np.savez(file, E=np.arange(2400))
            archive = root / "original.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(file, arcname="md17/" + file.name)
            new = root / "full"
            new.mkdir()
            prepare_epoch.prepare_md17(archive, new)
            expected = np.random.RandomState(42).permutation(2400)[:1000]
            actual = np.load(new / "splits/benzene_old_train_idx.npy")
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual((new / file.name).read_bytes(), file.read_bytes())

    def test_failed_offline_source_is_reported_under_its_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(prepare_epoch.__file__)),
                    "--models",
                    "mattersim_1M",
                    "--work-dir",
                    str(root),
                    "--offline",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            report = json.loads((root / "full_epoch_cases.json").read_text())
            self.assertEqual(report["cases"], [])
            self.assertEqual(report["requested_models"], ["mattersim_1M"])
            self.assertIn("high_level_water.zip", report["unprepared"]["mattersim_1M"])
