import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import paddle
import pandas as pd
from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from ppmat.datasets.binarymixture_dataset import BinaryMixtureDataset
from ppmat.datasets.build_mixture import BuildMixture
from ppmat.datasets.collate_fn import DefaultCollator
from ppmat.models import build_graph_converter
from ppmat.models import build_model
from ppmat.models.gegnn import GEGNNBinary
from ppmat.predictor.property_predictor import PropertyPredictor
from ppmat.vocab import build_vocab
from property_prediction.train import read_independent_dataloader_config

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(
    BASE_DIR, "property_prediction/configs/gegnn/gegnn_binary_activity.yaml"
)


def mixture_builder():
    config = OmegaConf.to_container(
        OmegaConf.load(CONFIG_PATH),
        resolve=True,
    )
    return BuildMixture(
        build_graph_converter(
            config["Predict"]["graph_converter"],
            vocab=build_vocab(config["Vocabulary"]),
        )
    )


class TestGEGNNBinary(unittest.TestCase):
    @staticmethod
    def _synthetic_sample(composition, gamma=None):
        builder = mixture_builder()
        sample = builder("CCO", "O", composition)
        if gamma is not None:
            sample["gamma"] = np.asarray(gamma, dtype=np.float32)
        return sample

    @classmethod
    def _synthetic_batch(cls):
        samples = [
            cls._synthetic_sample(composition, gamma)
            for composition, gamma in ((0.25, [0.10, -0.05]), (0.75, [0.20, 0.15]))
        ]
        return DefaultCollator()(samples)

    @staticmethod
    def _new_model():
        return GEGNNBinary(in_dim=74, hidden_dim=8)

    def test_evaluation_with_and_without_gradients(self):
        batch = self._synthetic_batch()
        for filename, edge_features in (
            ("gegnn_binary_activity.yaml", 1),
            ("gegnn_binary_activity_3edge.yaml", 3),
        ):
            config = OmegaConf.load(
                os.path.join(os.path.dirname(CONFIG_PATH), filename)
            )
            model = build_model(OmegaConf.to_container(config, resolve=True)["Model"])
            self.assertEqual(model.edge_in_feats, edge_features)
            model.eval()
            expected = model(batch, return_loss=False)["pred_dict"]["gamma"]
            with paddle.no_grad():
                actual = model(batch, return_loss=False)["pred_dict"]["gamma"]
            self.assertEqual(actual.shape, [2, 2])
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)

    def test_forward_output_flags(self):
        model = self._new_model()
        batch = self._synthetic_batch()
        result = model(batch, return_prediction=False)
        self.assertEqual(result["pred_dict"], {})
        self.assertIn("loss", result["loss_dict"])
        with self.assertRaises(AssertionError):
            model(batch, return_loss=False, return_prediction=False)

    def test_excess_gibbs_formula(self):
        excess_gibbs_energy = paddle.to_tensor([[0.5], [1.0]], dtype="float32")
        x1 = paddle.to_tensor([[0.25], [0.75]], dtype="float32")
        derivative = paddle.to_tensor([[2.0], [-0.5]], dtype="float32")

        gamma = GEGNNBinary.activity_coefficients(excess_gibbs_energy, x1, derivative)

        np.testing.assert_allclose(
            gamma.numpy(),
            np.array([[2.0, 0.0], [0.875, 1.375]], dtype=np.float32),
            rtol=0.0,
            atol=1e-6,
        )

    def test_prediction_accepts_an_unbatched_sample(self):
        sample = self._synthetic_sample(0.5)

        self.assertNotIn("gamma", sample)
        prediction = self._new_model().predict(sample)
        self.assertEqual(prediction["gamma"].shape, (2,))

    def test_forward_loss_and_predict_on_synthetic_batch(self):
        batch = self._synthetic_batch()
        model = self._new_model()

        output = model(batch)
        gamma = output["pred_dict"]["gamma"]
        loss = output["loss_dict"]["loss"]
        model.eval()
        prediction = model(batch, return_loss=False)["pred_dict"]

        self.assertEqual(gamma.shape, [2, 2])
        self.assertEqual(set(output["loss_dict"]), {"loss"})
        self.assertTrue(np.isfinite(loss.numpy()).all())
        self.assertEqual(set(output["pred_dict"]), {"gamma"})
        self.assertIn("gamma", prediction)
        self.assertEqual(prediction["gamma"].shape, [2, 2])
        self.assertTrue(np.isfinite(prediction["gamma"].numpy()).all())

    def test_optimized_prediction_matches_full_autograd(self):
        batch = self._synthetic_batch()
        model = self._new_model()
        model.eval()

        reference = model._forward(batch, create_graph=True)
        optimized = model._forward(batch)
        np.testing.assert_allclose(
            optimized.numpy(), reference.numpy(), rtol=3e-5, atol=3e-6
        )

    def test_two_step_adam_training_is_deterministic(self):
        batch = self._synthetic_batch()
        paddle.seed(2025)
        first_model = self._new_model()
        paddle.seed(2025)
        second_model = self._new_model()
        first_optimizer = paddle.optimizer.Adam(
            learning_rate=1e-3, parameters=first_model.parameters()
        )
        second_optimizer = paddle.optimizer.Adam(
            learning_rate=1e-3, parameters=second_model.parameters()
        )

        for _ in range(2):
            first_result = first_model(batch)
            second_result = second_model(batch)
            np.testing.assert_allclose(
                first_result["pred_dict"]["gamma"].numpy(),
                second_result["pred_dict"]["gamma"].numpy(),
                rtol=0.0,
                atol=1e-4,
            )

            first_loss = first_result["loss_dict"]["loss"]
            first_loss.backward()
            self.assertTrue(
                any(
                    parameter.grad is not None for parameter in first_model.parameters()
                )
            )
            first_optimizer.step()
            first_optimizer.clear_grad()

            second_loss = second_result["loss_dict"]["loss"]
            second_loss.backward()
            second_optimizer.step()
            second_optimizer.clear_grad()

            np.testing.assert_allclose(
                first_loss.numpy(), second_loss.numpy(), rtol=0.0, atol=1e-6
            )
            for first_parameter, second_parameter in zip(
                first_model.parameters(), second_model.parameters()
            ):
                np.testing.assert_allclose(
                    first_parameter.numpy(),
                    second_parameter.numpy(),
                    rtol=0.0,
                    atol=1e-6,
                )

    def test_predictions_are_independent_of_batch_companions(self):
        for hidden_dim in (8, 256):
            paddle.seed(2021)
            model = GEGNNBinary(hidden_dim=hidden_dim, mlp_activation="softplus")
            model.eval()
            builder = mixture_builder()

            def predict(inputs):
                samples = [builder(a, b, x) for a, b, x in inputs]
                batch = DefaultCollator()(samples)
                return model(batch, return_loss=False)["pred_dict"]["gamma"].numpy()

            target = ("CCO", "O", 0.35)
            companion = ("CC(=O)C", "c1ccncc1", 0.6)
            replacement = ("CCN", "CC(=O)O", 0.2)
            alone = predict([target])[0]
            for inputs, index in [
                ([target, companion], 0),
                ([target, replacement], 0),
                ([companion, target], 1),
            ]:
                np.testing.assert_allclose(
                    predict(inputs)[index],
                    alone,
                    rtol=0.0,
                    atol=1e-6 if hidden_dim == 8 else 1e-4,
                )

    def test_build_model_from_config(self):
        config = OmegaConf.to_container(OmegaConf.load(CONFIG_PATH), resolve=True)
        self.assertIsInstance(build_model(config["Model"]), GEGNNBinary)

    def test_gegnn_config_contract(self):
        config = OmegaConf.load(CONFIG_PATH)
        init_params = config.Model["__init_params__"]

        self.assertEqual(config.Model["__class_name__"], "GEGNNBinary")
        self.assertNotIn("Loss", config)
        self.assertEqual(init_params["in_dim"], 74)
        scheduler = config.Optimizer["__init_params__"]["lr"]
        self.assertEqual(scheduler["__class_name__"], "ReduceOnPlateau")
        scheduler_params = scheduler["__init_params__"]
        self.assertEqual(scheduler_params["learning_rate"], 1e-3)
        self.assertEqual(scheduler_params["factor"], 0.8)
        self.assertEqual(scheduler_params["patience"], 3)
        self.assertEqual(scheduler_params["min_lr"], 1e-7)
        self.assertEqual(scheduler_params["indicator"], "train_loss")
        self.assertEqual(scheduler_params["indicator_name"], "loss")
        self.assertNotIn("pinn_lambda", init_params)
        self.assertNotIn("finite_difference_step", init_params)
        self.assertFalse(config.Trainer["eval_with_no_grad"])
        self.assertEqual(
            config.Dataset.train.dataset["__init_params__"].path,
            "./data/binary_activity/fold_0/train.csv",
        )
        self.assertIn("val", config.Dataset)
        self.assertEqual(config.Model["__init_params__"].edge_in_feats, 1)
        self.assertEqual(config.Trainer.best_metric_indicator, "eval_metric")
        self.assertNotIn("collate_params", config.Dataset["train"]["loader"])


class TestAtomFeaturization(unittest.TestCase):
    def test_molecular_graph_converter(self):
        graph = mixture_builder().build_solvent("CCO")["graph"]
        self.assertIsNotNone(graph)
        self.assertEqual(graph.num_nodes, 3)
        self.assertEqual(set(graph.node_feat), {"feat"})
        self.assertEqual(graph.node_feat["feat"].shape[1], 43)

    def test_reference_feature_values(self):
        builder = mixture_builder()
        vocab = builder.graph_converter.vocab

        def one_hot(value, tokens):
            return [int(value == token) for token in tokens]

        for smiles in [
            "CCO",
            "O",
            "N",
            "c1ccncc1",
            "[NH4+]",
            "[CH3]",
            "P(F)(F)(F)(F)F",
        ]:
            with self.subTest(smiles=smiles):
                molecule = Chem.MolFromSmiles(smiles)
                expected = []
                for atom in molecule.GetAtoms():
                    expected.append(
                        one_hot(atom.GetSymbol(), vocab["atom"]["tokens"])
                        + one_hot(atom.GetDegree(), list(range(11)))
                        + one_hot(atom.GetImplicitValence(), list(range(7)))
                        + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
                        + one_hot(
                            atom.GetHybridization(),
                            [
                                Chem.HybridizationType.SP,
                                Chem.HybridizationType.SP2,
                                Chem.HybridizationType.SP3,
                                Chem.HybridizationType.SP3D,
                                Chem.HybridizationType.SP3D2,
                            ],
                        )
                        + [int(atom.GetIsAromatic())]
                        + one_hot(atom.GetTotalNumHs(), list(range(5)))
                    )
                entry = builder.build_solvent(smiles)
                np.testing.assert_array_equal(
                    GEGNNBinary._atom_features(
                        paddle.to_tensor(entry["graph"].node_feat["feat"]),
                        entry["atom_properties"],
                    ).numpy(),
                    np.asarray(expected, dtype="float32"),
                )
                self.assertEqual(entry["hba"], rdMolDescriptors.CalcNumHBA(molecule))
                self.assertEqual(entry["hbd"], rdMolDescriptors.CalcNumHBD(molecule))

    def test_default_converter_feature_key(self):
        builder = mixture_builder()
        graph = build_graph_converter(
            {
                "__class_name__": "MolecularGraphConverter",
                "__init_params__": {"vocab": builder.graph_converter.vocab},
            }
        )(Chem.MolFromSmiles("CCO"))
        self.assertIn("feat", graph.node_feat)
        self.assertNotIn("h", graph.node_feat)


class TestBinaryActivityPipeline(unittest.TestCase):
    def test_predictor_uses_shared_mixture_pipeline(self):
        builder = mixture_builder()
        predictor = object.__new__(PropertyPredictor)
        predictor._run_model = lambda data: data
        data = predictor.from_mixture(
            builder.build_solvent("CCO"), builder.build_solvent("O"), 0.5
        )
        self.assertEqual(data["x1"].shape, (1,))
        self.assertEqual(data["g1"].num_graph, 1)
        self.assertNotIn("gamma", data)

    def test_interaction_batch_keeps_samples_separate(self):
        batch = TestGEGNNBinary._synthetic_batch()
        batch["hba1"] = np.asarray([[7], [16]], dtype="float32")
        batch["hbd1"] = np.asarray([[1], [2]], dtype="float32")
        batch["hba2"] = np.asarray([[3], [4]], dtype="float32")
        batch["hbd2"] = np.asarray([[9], [20]], dtype="float32")
        hg1 = paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]])
        hg2 = paddle.to_tensor([[5.0, 6.0], [7.0, 8.0]])

        def capture(edges, num_nodes, node_features, edge_features):
            np.testing.assert_array_equal(
                edges.numpy(),
                [[0, 1], [1, 0], [0, 0], [1, 1], [2, 3], [3, 2], [2, 2], [3, 3]],
            )
            np.testing.assert_array_equal(
                node_features.numpy(), [[1, 2], [5, 6], [3, 4], [7, 8]]
            )
            np.testing.assert_array_equal(
                edge_features.numpy(),
                [
                    [8, 1, 3],
                    [8, 3, 1],
                    [8, 1, 1],
                    [8, 3, 3],
                    [18, 2, 4],
                    [18, 4, 2],
                    [18, 2, 2],
                    [18, 4, 4],
                ],
            )
            return node_features

        model = SimpleNamespace(
            edge_in_feats=3,
            conv1=lambda graph, features: features,
            conv2=lambda graph, features: features,
            global_conv1=capture,
            _atom_features=GEGNNBinary._atom_features,
        )
        with patch("ppmat.models.gegnn.scatter_mean", side_effect=[hg1, hg2]):
            output = GEGNNBinary._component_features(
                model, GEGNNBinary._tensor_inputs(batch), 2
            )
        np.testing.assert_array_equal(output.numpy(), paddle.concat([hg1, hg2]).numpy())

    def test_mixture_matches_cached_solvents(self):
        builder = mixture_builder()
        direct = builder("CCO", "O", 0.25)
        cached = builder.build_mixture(
            builder.build_solvent("CCO"), builder.build_solvent("O"), 0.25
        )
        self.assertEqual(direct.keys(), cached.keys())
        for key in direct:
            if key in ("g1", "g2"):
                np.testing.assert_array_equal(direct[key].edges, cached[key].edges)
                np.testing.assert_array_equal(
                    direct[key].node_feat["feat"], cached[key].node_feat["feat"]
                )
            else:
                np.testing.assert_array_equal(direct[key], cached[key])

    def test_mixture_invalid_composition(self):
        builder = mixture_builder()
        first, second = builder.build_solvent("CCO"), builder.build_solvent("O")
        self.assertEqual(builder.build_mixture(first, second, 0.25)["x1"].shape, (1,))
        for composition in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                builder.build_mixture(first, second, composition)

    def test_dataset_reads_prepared_train_and_validation_files(self):
        config = OmegaConf.to_container(
            OmegaConf.load(CONFIG_PATH),
            resolve=True,
        )
        vocab = build_vocab(config["Vocabulary"])
        with tempfile.TemporaryDirectory() as root:
            splits = os.path.join(root, "fold_0")
            solvent_list = os.path.join(root, "solvent_list.csv")
            records = pd.DataFrame(
                {
                    "solv1": ["s7", "s2"] * 5,
                    "solv2": ["s2", "s7"] * 5,
                    "solv1_x": np.linspace(0.1, 0.9, 10),
                    "tpsa_binary_avg": [0] * 5 + [1] * 5,
                    "solv1_gamma": np.arange(10, dtype=np.float32),
                    "solv2_gamma": -np.arange(10, dtype=np.float32),
                }
            )
            pd.DataFrame(
                {"solvent_id": ["s2", "s7"], "smiles_can": ["CCO", "O"]}
            ).to_csv(solvent_list, index=False)

            os.makedirs(splits)
            for role, rows in (("train", records.iloc[:8]), ("val", records.iloc[8:])):
                params = config["Dataset"][role]["dataset"]["__init_params__"]
                params["path"] = os.path.join(splits, role + ".csv")
                params["cache_path"] = os.path.join(root, "cache", role)
                rows.to_csv(params["path"], index=False)
                self.assertNotIn("vocab", params)
            train, val, _ = read_independent_dataloader_config(config, vocab=vocab)
            datasets = {"train": train.dataset, "val": val.dataset}

            for dataset in datasets.values():
                self.assertIs(dataset.vocab, vocab)
                self.assertNotIn("vocab", dataset.build_graph_cfg["__init_params__"])
                np.testing.assert_array_equal(
                    np.asarray(dataset.solvent_ids)[dataset.mixture_indices],
                    dataset.row_data[["solv1", "solv2"]].to_numpy(),
                )
            self.assertEqual(len(datasets["train"]), 8)
            self.assertEqual(len(datasets["val"]), 2)
            train_labels = set(datasets["train"].property_data["solv1_gamma"])
            val_labels = set(datasets["val"].property_data["solv1_gamma"])
            self.assertFalse(train_labels & val_labels)
            self.assertEqual(train_labels | val_labels, set(range(10)))

    def test_dataset_cache_reuse_and_invalidation(self):
        config = OmegaConf.to_container(
            OmegaConf.load(CONFIG_PATH),
            resolve=True,
        )
        params = config["Dataset"]["train"]["dataset"]["__init_params__"]
        params["vocab"] = build_vocab(config["Vocabulary"])
        with tempfile.TemporaryDirectory() as root:
            params["path"] = os.path.join(root, "train.csv")
            params["cache_path"] = os.path.join(root, "cache")
            params["solvent_list_path"] = os.path.join(root, "solvent_list.csv")
            pd.DataFrame(
                {
                    "solv1": [1],
                    "solv2": [2],
                    "solv1_x": [0.25],
                    "solv1_gamma": [0.1],
                    "solv2_gamma": [-0.2],
                }
            ).to_csv(params["path"], index=False)
            pd.DataFrame({"solvent_id": [1, 2], "smiles_can": ["CCO", "O"]}).to_csv(
                os.path.join(root, "solvent_list.csv"), index=False
            )
            first = BinaryMixtureDataset(**params)
            original_nodes = first[0]["g1"].num_nodes
            original_edges = first[0]["g1"].num_edges
            with patch(
                "ppmat.datasets.binarymixture_dataset.BuildMixture",
                side_effect=AssertionError("cache should be reused"),
            ):
                with patch(
                    "ppmat.utils.misc.dist.get_world_size", return_value=2
                ), patch("ppmat.utils.misc.dist.barrier") as barrier:
                    cached = BinaryMixtureDataset(**params)
                    barrier.assert_called_once()
            np.testing.assert_array_equal(
                first[0]["g1"].node_feat["feat"], cached[0]["g1"].node_feat["feat"]
            )
            with patch.object(
                BinaryMixtureDataset, "save_to_cache", wraps=first.save_to_cache
            ) as save:
                BinaryMixtureDataset(**params, overwrite=True)
                self.assertTrue(save.called)
            params["build_graph_cfg"]["__init_params__"]["add_self_loops"] = False
            changed = BinaryMixtureDataset(**params)
            self.assertLess(changed[0]["g1"].num_edges, original_edges)
            params["build_molecule_cfg"] = {"format": "smiles", "add_hs": True}
            rebuilt = BinaryMixtureDataset(**params)
            self.assertGreater(rebuilt[0]["g1"].num_nodes, original_nodes)
            os.remove(rebuilt.graphs[0])
            repaired = BinaryMixtureDataset(**params)
            self.assertTrue(os.path.exists(repaired.graphs[0]))

            with open(params["path"], "a", encoding="utf-8") as csv_file:
                csv_file.write("1,2,0.75,,0.3\n")
            params["property_names"] = ["solv1_gamma"]
            params["transforms"] = lambda sample: dict(sample, transformed=True)
            filtered = BinaryMixtureDataset(**params)
            self.assertEqual(len(filtered), 1)
            self.assertTrue(filtered[0]["transformed"])
            self.assertIn("solv1_gamma", filtered[0])
            self.assertNotIn("solv2_gamma", filtered[0])
            self.assertNotIn("gamma", filtered[0])
            params["property_names"] = []
            unlabeled = BinaryMixtureDataset(**params)
            self.assertEqual(len(unlabeled), 2)
            self.assertNotIn("gamma", unlabeled[1])


class TestMixtureCSVPrediction(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.config_path = os.path.join(self.root.name, "gegnn.yaml")
        self.checkpoint_path = os.path.join(self.root.name, "best.pdparams")
        self.csv_path = os.path.join(self.root.name, "mixtures.csv")
        config = OmegaConf.load(CONFIG_PATH)
        config.Model["__init_params__"].hidden_dim = 8
        OmegaConf.save(config, self.config_path)
        model = build_model(OmegaConf.to_container(config, resolve=True)["Model"])
        paddle.save(model.state_dict(), self.checkpoint_path)
        self.predictor = PropertyPredictor(
            config_path=self.config_path,
            checkpoint_path=self.checkpoint_path,
            device="cpu",
        )

    def test_csv_predictions_match_shared_pipeline(self):
        records = pd.DataFrame(
            {"smiles1": ["CCO", "CCO"], "smiles2": ["O", "CC(=O)C"], "x1": [0.5, 0.25]}
        )
        records.to_csv(self.csv_path, index=False)
        output_path = os.path.join(self.root.name, "result.csv")
        with patch.object(
            self.predictor, "from_mixture", wraps=self.predictor.from_mixture
        ) as predict_mixture:
            results = self.predictor.from_mixture_csv(self.csv_path, output_path)
        self.assertEqual(predict_mixture.call_count, len(records))
        self.assertEqual(
            list(results.columns), list(records.columns) + ["ln_gamma1", "ln_gamma2"]
        )
        builder = mixture_builder()
        for index, row in records.iterrows():
            expected = self.predictor.from_mixture(
                builder.build_solvent(row.smiles1),
                builder.build_solvent(row.smiles2),
                row.x1,
            )["gamma"]
            np.testing.assert_allclose(
                results.loc[index, ["ln_gamma1", "ln_gamma2"]].to_numpy(dtype=float),
                expected,
                rtol=0.0,
                atol=1e-6,
            )
        np.testing.assert_allclose(
            pd.read_csv(output_path)[["ln_gamma1", "ln_gamma2"]],
            results[["ln_gamma1", "ln_gamma2"]],
            rtol=1e-6,
        )

    def test_csv_rejects_invalid_composition(self):
        pd.DataFrame({"smiles1": ["CCO"], "smiles2": ["O"], "x1": [1.5]}).to_csv(
            self.csv_path, index=False
        )
        with self.assertRaisesRegex(ValueError, "Mole fraction"):
            self.predictor.from_mixture_csv(self.csv_path)

    def test_cli_loads_checkpoint_directory(self):
        pd.DataFrame({"smiles1": ["CCO"], "smiles2": ["O"], "x1": [0.5]}).to_csv(
            self.csv_path, index=False
        )
        output_path = os.path.join(self.root.name, "cli_results")
        checkpoint_dir = os.path.join(self.root.name, "package", "checkpoints")
        os.makedirs(checkpoint_dir)
        shutil.copyfile(
            self.checkpoint_path, os.path.join(checkpoint_dir, "best.pdparams")
        )
        completed = subprocess.run(
            [
                sys.executable,
                "property_prediction/predict.py",
                "--config_path",
                self.config_path,
                "--checkpoint_path",
                os.path.join(self.root.name, "package"),
                "--input_format",
                "mixture_csv",
                "--input_path",
                self.csv_path,
                "--output_path",
                output_path,
                "--device",
                "cpu",
            ],
            cwd=BASE_DIR,
            env={**os.environ, "PYTHONPATH": BASE_DIR},
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        results = pd.read_csv(os.path.join(output_path, "result.csv"))
        self.assertEqual(len(results), 1)
        self.assertTrue(np.isfinite(results[["ln_gamma1", "ln_gamma2"]]).all().all())


if __name__ == "__main__":
    unittest.main()
