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

import importlib.util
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
    @unittest.skipUnless(
        importlib.util.find_spec("ijson") and importlib.util.find_spec("paddle"),
        "requires benchmark stream and Paddle dependencies",
    )
    def test_mptrj_native_parity_reuse_resume_and_corrupt_cache(self):
        from unittest.mock import patch

        from pymatgen.core import Lattice
        from pymatgen.core import Structure

        from benchmark.cinn import mptrj_cache as cache
        from benchmark.cinn.benchmark_config import fingerprint
        from ppmat.datasets.mptrj_dataset import MPTrjDataset

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "train.json"
            rows = {"mp-1": {}, "mp-2": {}}
            for i in range(3):
                structure = Structure(
                    Lattice.cubic(4 + i / 10),
                    ["Si", "Si"],
                    [[0, 0, 0], [0.25, 0.25, 0.25]],
                )
                rows["mp-1" if i < 2 else "mp-2"][str(i)] = {
                    "structure": structure.as_dict(),
                    "energy_per_atom": -1 - i,
                }
            source.write_text(json.dumps(rows))
            params = dict(
                path=str(source),
                cache_path=str(work / "native"),
                build_structure_cfg={"format": "dict", "num_cpus": 1},
                build_graph_cfg={
                    "__class_name__": "CHGNetGraphConverter",
                    "__init_params__": {"num_cpus": 1},
                },
                property_names=["energy_per_atom"],
                filter_unvalid=False,
            )
            original = MPTrjDataset(**params)
            params["cache_path"] = str(work / "streamed")
            source_sha = cache.file_hash(source)

            def prepare(**kwargs):
                return cache.prepare_cache(
                    params, 3, source_sha, workers=1, block_size=1, **kwargs
                )

            actual_writer = cache.write_json

            def interrupt_receipt(path, data):
                if path.name == "000001.json":
                    raise RuntimeError("interrupted")
                actual_writer(path, data)

            with patch.object(
                cache, "write_json", interrupt_receipt
            ), self.assertRaisesRegex(RuntimeError, "interrupted"):
                prepare()
            self.assertFalse((work / "streamed").exists())
            first = work / "streamed.building" / "graphs" / "mp-1_0.pkl"
            first_time = first.stat().st_mtime_ns
            prepare()
            self.assertEqual(
                (work / "streamed" / "graphs" / first.name).stat().st_mtime_ns,
                first_time,
            )
            streamed = MPTrjDataset(**params)
            self.assertEqual(original.keys, streamed.keys)
            for i in range(3):
                self.assertEqual(
                    fingerprint(original[i]["graph"]), fingerprint(streamed[i]["graph"])
                )
                self.assertEqual(
                    original[i]["energy_per_atom"], streamed[i]["energy_per_atom"]
                )
            params["cache_path"] = str(work / "reused")
            prepare(reuse=work / "native")
            reused = MPTrjDataset(**params)
            for i in range(3):
                self.assertEqual(
                    fingerprint(original[i]["graph"]), fingerprint(reused[i]["graph"])
                )
            graph = work / "reused" / "graphs" / first.name
            blob = graph.read_bytes()
            graph.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "Incomplete MPtrj cache block"):
                prepare(reuse=work / "native")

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
