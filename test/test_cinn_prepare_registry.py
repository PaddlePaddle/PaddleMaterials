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

"""Check the relocatable training and inference profile without importing Paddle."""

import json
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from benchmark.cinn import prepare_registry


class RegistryProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.gettempdir(), "inputs #1: run").resolve()
        manifest = prepare_registry.build_manifest(cls.work)
        cls.cases = {case["name"]: case for case in manifest["cases"]}

    def options(self, name):
        result = {}
        for item in self.cases[name]["overrides"]:
            key, value = item.split("=", 1)
            result[key] = json.loads(value) if value.startswith('"') else value
        return result

    def test_live_registry_uses_repository_relative_workflows(self):
        self.assertEqual(len(self.cases), 81)
        self.assertEqual(sum(len(case["modes"]) for case in self.cases.values()), 159)
        for case in self.cases.values():
            if case["config"]:
                self.assertFalse(Path(case["config"]).is_absolute())
                self.assertTrue((prepare_registry.ROOT / case["config"]).is_file())
            for item in case["overrides"]:
                self.assertIn(item.split(".", 1)[0], {"Dataset", "Sample"})

    def test_gegnn_uses_fold_validation_and_independent_test(self):
        one = "gegnn_binary_activity_1edge"
        three = "gegnn_binary_activity_3edge"
        root = self.work / "inputs/binary_activity"
        for name, split, filename in (
            (one, "train", "fold_0/train.csv"),
            (one, "val", "fold_0/val.csv"),
            (three, "train", "all.csv"),
            (three, "test", "test.csv"),
        ):
            key = f"Dataset.{split}.dataset.__init_params__.path"
            self.assertEqual(Path(self.options(name)[key]), root / filename)
        self.assertEqual(self.cases[three]["eval_split"], "test")

    def test_exact_inputs_for_subset_and_shared_loaders(self):
        label = "Dataset.train.dataset.__init_params__."
        mp = self.options("megnet_mp2024_train_130k_e_form")
        self.assertEqual(
            Path(mp[label + "path"]),
            self.work / "inputs/mp2024_formation_energy_per_atom/mp2024_train.txt",
        )
        parsed = OmegaConf.from_dotlist(
            self.cases["megnet_mp2024_train_130k_e_form"]["overrides"]
        )
        self.assertEqual(OmegaConf.select(parsed, label + "path"), mp[label + "path"])
        nmr = self.options("diffnmr_msdnmr_nless15")
        self.assertEqual(
            Path(nmr[label + "statistics_cache_path"]),
            self.work / "inputs/diffnmr/statistics_no_h.pdparams",
        )
        self.assertEqual(
            self.options("spherenet_md17_aspirin")[label + "split"], "null"
        )
        jarvis = "comformer_jarvis_dft_3d_e_form"
        self.assertEqual(
            Path(self.options(jarvis)["Dataset.dataset.__init_params__.path"]),
            self.work / "inputs" / ("jarvis_" + jarvis),
        )
        sfin = self.options("sfin_bf_detect")
        self.assertEqual(
            Path(sfin[label + "path"]), self.work / "datasets/sfin_bf/sfin_bf"
        )
        self.assertEqual(sfin[label + "data_count"], "8")

    def test_scientific_sampling_and_sampling_only_scopes(self):
        scientific = [
            name
            for name in self.cases
            if name.startswith(("diffcsp_", "mattergen_")) and "ml2ddb" not in name
        ]
        self.assertEqual(len(scientific), 16)
        for name in scientific:
            overrides = self.options(name)
            self.assertEqual(
                overrides["Sample.model_sample_params.num_inference_steps"], "1000"
            )
            self.assertEqual(
                overrides["Sample.data.sampler.__init_params__.batch_size"], "8"
            )
            if name in {"diffcsp_mp20", "mattergen_mp20_csp"}:
                self.assertEqual(
                    overrides["Sample.data.dataset.__init_params__.path"],
                    overrides["Sample.metrics.__init_params__.gt_file_path"],
                )
            else:
                self.assertEqual(
                    overrides["Sample.data.dataset.__init_params__.total_num"], "8"
                )
        for suffix, conditions in (
            ("", {}),
            ("_chemical_system", {"chemical_system": "O"}),
            ("_space_group", {"spacegroup": 1}),
        ):
            case = self.cases["mattergen_ml2ddb" + suffix]
            self.assertEqual(case["modes"], ["infer"])
            self.assertEqual(case["inference_scope"], "sampling_only")
            self.assertEqual(case["sampling_fixture"]["conditions"], conditions)
            self.assertEqual(
                self.options(case["name"])[
                    "Sample.model_sample_params.num_inference_steps"
                ],
                "2",
            )

    def test_model_selection_only_checks_requested_inputs(self):
        model = "megnet_mp2024_train_130k_e_form"
        ml2ddb = "mattergen_ml2ddb"
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            inputs = work / "inputs/mp2024_formation_energy_per_atom"
            inputs.mkdir(parents=True)
            for split in ("train", "val"):
                (inputs / f"mp2024_{split}.txt").touch()
            manifest = prepare_registry.write_manifest(
                work, models=[model, ml2ddb, model]
            )
            cases = json.loads(manifest.read_text())["cases"]
            self.assertEqual([case["name"] for case in cases], [ml2ddb, model])
            with self.assertRaisesRegex(ValueError, "unknown_example"):
                prepare_registry.write_manifest(work, models=["unknown_example"])
            self.assertEqual(json.loads(manifest.read_text())["cases"], cases)

    def test_unprepared_data_identifies_missing_paths_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "mp2024_train.txt"):
                prepare_registry.write_manifest(work)
            self.assertFalse((work / "registered_accuracy_cases.json").exists())
