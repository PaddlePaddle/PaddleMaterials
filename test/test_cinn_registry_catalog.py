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

"""CPU-only coverage and policy tests for both CINN benchmark entry points."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmark" / "cinn"


def load_common():
    spec = importlib.util.spec_from_file_location("cinn_common", SCRIPTS / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RegistryCatalogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = load_common()

    def test_all_weights_are_retained_with_ml2ddb_inference_only(self):
        registry = self.common.load_model_registry()
        cases = self.common.enumerate_registered_cases(registry)
        expected = self.common.supported_models(registry)
        self.assertEqual(len(registry), 98)
        self.assertEqual(len(expected), 81)
        self.assertEqual([case["name"] for case in cases], expected)
        self.assertEqual(
            set(registry) - set(expected),
            {
                name
                for name in registry
                if name.startswith(("infgcn_", "gpwno_", "mace_", "uma_"))
            },
        )
        for case in cases:
            self.assertEqual(case["registered_model"], case["name"])
            if case["name"].startswith("mattergen_ml2ddb"):
                self.assertEqual(case["modes"], ["infer"])
                self.assertEqual(case["inference_scope"], "sampling_only")
            else:
                self.assertEqual(case["modes"], ["train", "infer"])
            self.assertEqual(case["overrides"], [])
            if case["name"] == "diffnmr_msdnmr_nless15":
                self.assertEqual(case["weights_name"], "best.pdparams")
            else:
                self.assertIsNone(case["weights_name"])

    def test_missing_local_configs_remain_explicit_catalogue_entries(self):
        cases = self.common.enumerate_registered_cases()
        missing = {case["name"] for case in cases if case["config"] is None}
        self.assertEqual(
            missing,
            {
                "mattergen_ml2ddb",
                "mattergen_ml2ddb_chemical_system",
                "mattergen_ml2ddb_space_group",
            },
        )
        for case in cases:
            if case["config"]:
                self.assertTrue(Path(case["config"]).is_file())

    def test_model_specific_config_aliases_choose_the_exact_variant(self):
        cases = {
            case["name"]: case for case in self.common.enumerate_registered_cases()
        }
        aliases = {
            "comformer_jarvis_dft_2d_e_form": (
                "comformer_jarvis_dft_2d_train_e_form.yaml"
            ),
            "comformer_jarvis_dft_3d_e_form": (
                "comformer_jarvis_dft_3d_train_e_form.yaml"
            ),
            "comformer_jarvis_alex_pbe_2d_all_e_form": (
                "comformer_jarvis_alex_pbe_2d_train_e_form.yaml"
            ),
            "dimenetpp_qm9_Cv": "dimenet++_qm9_Cv.yaml",
            "diffnmr_msdnmr_nless15": "DiffNMR.yaml",
            "mattersim_1M": "mattersim_1M_high_level_water.yaml",
            "mattersim_5M": "mattersim_5M_high_level_water.yaml",
        }
        for name, filename in aliases.items():
            with self.subTest(name=name):
                self.assertEqual(Path(cases[name]["config"]).name, filename)

    def test_unknown_variants_do_not_borrow_another_weights_config(self):
        cases = self.common.enumerate_registered_cases(
            {"megnet_unconfigured_variant": "https://example.invalid/model.zip"}
        )
        self.assertEqual(len(cases), 1)
        self.assertIsNone(cases[0]["config"])

    def test_diffnmr_requires_the_same_explicit_best_checkpoint_as_legacy(self):
        self.assertEqual(
            self.common.default_weights_name("diffnmr_msdnmr_nless15"),
            "best.pdparams",
        )
        self.assertIsNone(self.common.default_weights_name("chgnet_mptrj"))

    def test_registry_loader_reads_actual_source_without_importing_paddle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "ppmat/models/__init__.py"
            path.parent.mkdir(parents=True)
            path.write_text(
                "raise RuntimeError('must not execute registry module')\n"
                "MODEL_REGISTRY = {'megnet_custom': 'https://example.invalid/x.zip'}\n"
            )
            registry = self.common.load_model_registry(root)
            self.assertEqual(list(registry), ["megnet_custom"])
            cases = self.common.enumerate_registered_cases(root=root)
            self.assertEqual(len(cases), 1)
            self.assertIsNone(cases[0]["config"])

    def test_nonliteral_registry_fails_instead_of_silently_omitting_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "ppmat/models/__init__.py"
            path.parent.mkdir(parents=True)
            path.write_text("MODEL_REGISTRY = dict(megnet_custom='url')\n")
            with self.assertRaisesRegex(ValueError, "literal"):
                self.common.load_model_registry(root)

    def test_derivative_models_share_ast_defaults(self):
        for name in (
            "chgnet_mptrj",
            "mattersim_1M",
            "mattersim_5M",
            "spherenet_md17_aspirin",
            "spherenet_md17_uracil",
            "gegnn_binary_activity_1edge",
            "gegnn_binary_activity_3edge",
        ):
            with self.subTest(name=name):
                self.assertTrue(self.common.requires_full_graph(name))
                self.assertIn(
                    "Execution.__init_params__.full_graph=true",
                    self.common.execution_overrides(name, "cinn"),
                )
        for name in ("spherenet_qm9_mu", "dimenetpp_qm9_mu", "megnet_example"):
            with self.subTest(name=name):
                self.assertFalse(self.common.requires_full_graph(name))
                self.assertEqual(
                    self.common.execution_overrides(name, "cinn"),
                    ["Execution.backend=cinn"],
                )

    def test_mlip_train_capture_is_scoped_to_registered_training(self):
        choose = self.common.mlip_train_overrides
        key = self.common.FULL_GRAPH_OPTION
        for name in ("chgnet_mptrj", "mattersim_5M", "spherenet_md17_aspirin"):
            self.assertEqual(choose(name, "train", "sot", []), [key + "=false"])
            self.assertEqual(choose(name, "train", "ast", []), [key + "=true"])
            self.assertEqual(choose(name, "infer", "sot", []), [])
            self.assertEqual(choose(name, "train", None, []), [])
        for name in (None, "megnet_mp2018_train_60k_G"):
            self.assertEqual(choose(name, "train", "sot", []), [])
        self.assertEqual(
            choose("chgnet_mptrj", "train", None, [key + "=true"]), [key + "=true"]
        )
        with self.assertRaisesRegex(ValueError, "full_graph"):
            choose("chgnet_mptrj", "train", "sot", [key + "=true"])

    def test_explicit_capture_override_is_preserved_but_backend_is_authoritative(self):
        supplied = [
            "Execution.__init_params__.full_graph=false",
            "Execution.__init_params__.dynamic_shape=false",
            "Execution.backend=eager",
        ]
        result = self.common.execution_overrides("chgnet_mptrj", "cinn", supplied)
        self.assertIn(supplied[0], result)
        self.assertIn(supplied[1], result)
        self.assertNotIn("Execution.__init_params__.full_graph=true", result)
        self.assertEqual(result[-1], "Execution.backend=cinn")
        self.assertEqual(supplied[-1], "Execution.backend=eager")

    def test_eager_keeps_legacy_no_ast_injection_and_unknown_backend_fails(self):
        self.assertEqual(
            self.common.execution_overrides("chgnet_mptrj", "eager"),
            ["Execution.backend=eager"],
        )
        with self.assertRaises(ValueError):
            self.common.execution_overrides("chgnet_mptrj", "invalid")

    def test_existing_full_registry_cli_lists_the_identical_model_set(self):
        process = subprocess.run(
            [sys.executable, str(SCRIPTS / "run_registry_matrix.py"), "--list-models"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        lines = process.stdout.splitlines()
        self.assertEqual(lines[:-1], self.common.supported_models())
        self.assertEqual(lines[-1], "total: 81")


if __name__ == "__main__":
    unittest.main()
