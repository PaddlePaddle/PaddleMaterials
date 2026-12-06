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

"""Tests for the LiFlow molecular dynamics integrator."""

from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

import ppmat.models as models_mod
import ppmat.models.common.cinn as cinn_module
from ppmat.datasets import build_dataloader
from ppmat.datasets.collate_fn import LiFlowCollator
from ppmat.datasets.geometric_data_type.data import Data
from ppmat.datasets.liflow_dataset import LiFlowDataset
from ppmat.datasets.liflow_dataset import NoisedFrameDataset
from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.models.liflow.liflow import LiFlow
from ppmat.predictor import IntegratorPredictor
from ppmat.utils import download as download_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CLASSES = [LiFlowDataset, NoisedFrameDataset]
N_ATOMS = 4
MODEL_NAME = "liflow_universal"
PROPAGATOR_CONFIG = (
    REPO_ROOT
    / "molecular_dynamics_integrator"
    / "configs"
    / "liflow"
    / "liflow_universal_propagator.yaml"
)
EXAMPLE_INPUT = (
    REPO_ROOT
    / "molecular_dynamics_integrator"
    / "example_data"
    / "initial_structure.npz"
)
TINY_INIT_PARAMS = {
    "num_features": 8,
    "num_radial_basis": 4,
    "num_layers": 2,
    "num_elements": 18,
    "r_max": 5.0,
    "r_offset": 0.5,
    "ref_temp": 1000.0,
    "prediction_mode": "velocity",
}


@pytest.fixture(scope="session")
def mini_dataset_path(tmp_path_factory) -> Path:
    """Write a minimal dataset that mirrors the released archive layout."""
    root = tmp_path_factory.mktemp("liflow_mini")
    rng = np.random.default_rng(0)
    specs = {
        "train": [("train_a", 4), ("train_b", 4), ("train_c", 5)],
        "val": [("val_a", 3), ("val_b", 3)],
        "test": [("test_a", 3)],
    }
    positions, atomic_numbers, lattices = {}, {}, {}
    for split, rows in specs.items():
        lines = ["name,temp,t_start,t_end,prior_Li,prior_frame,comp"]
        for name, num_atoms in rows:
            base = rng.normal(scale=0.5, size=(num_atoms, 3))
            walk = np.cumsum(rng.normal(scale=0.02, size=(120, num_atoms, 3)), axis=0)
            positions[name] = (walk + base).astype(np.float32)
            atomic_numbers[name] = np.resize(
                np.array([3, 8], dtype=np.int64), num_atoms
            )
            lattices[name] = np.eye(3, dtype=np.float64) * 10.0
            lines.append(f"{name},800,0,119,1,0,mini")
        (root / f"{split}.csv").write_text("\n".join(lines) + "\n")

    np.savez(root / "positions_800K.npz", **positions)
    np.save(root / "atomic_numbers.npy", np.array(atomic_numbers, dtype=object))
    np.save(root / "lattice.npy", np.array(lattices, dtype=object))
    element_index = np.zeros(18, dtype=np.int64)
    element_index[[1, 3, 6, 8]] = [0, 1, 2, 3]
    np.save(root / "element_index.npy", element_index)
    return root


def _as_numpy(value):
    return value.numpy() if isinstance(value, paddle.Tensor) else np.asarray(value)


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
def test_dataset_returns_flow_matching_sample(mini_dataset_path, dataset_cls):
    sample = dataset_cls(path=mini_dataset_path, split="train", time_delay_steps=100)[0]
    assert isinstance(sample, Data)
    num_atoms = int(sample["start_positions"].shape[0])
    assert sample["prior"].shape == [num_atoms, 3]
    assert sample["velocity"].shape == [num_atoms, 3]
    assert sample["elements"].dtype == paddle.int64
    assert sample["edge_index"].dtype == paddle.int64
    assert sample["shifts"].shape == [sample["edge_index"].shape[1], 3]
    assert sample["temperature"].ndim == 0
    assert sample["flow_time"].ndim == 0

    expected = sample["end_positions"] - (
        sample["start_positions"] + sample["prior"]
    )
    np.testing.assert_allclose(
        _as_numpy(sample["velocity"]), _as_numpy(expected), atol=1e-6
    )


def test_corrector_uses_clean_frame_and_noise(mini_dataset_path):
    dataset = NoisedFrameDataset(path=mini_dataset_path, split="train", seed=3)
    sample = dataset[0]
    row = dataset._df.iloc[0]
    trajectory = np.asarray(
        dataset._get_positions(str(row["name"]), float(row["temp"]))[str(row["name"])]
    )
    clean = _as_numpy(sample["end_positions"])
    noise = _as_numpy(sample["start_positions"]) - clean

    # ``end`` is an unused trajectory frame, and the input is that frame + noise.
    frame_idx = int(np.argmin(np.abs(trajectory - clean).sum(axis=(1, 2))))
    np.testing.assert_allclose(trajectory[frame_idx], clean, atol=1e-5)
    assert (
        int(row["t_start"]) + dataset.time_delay_steps
        <= frame_idx
        < int(row["t_end"])
    )
    assert np.abs(noise).max() > 0.0
    np.testing.assert_allclose(
        _as_numpy(sample["velocity"]),
        -(noise + _as_numpy(sample["prior"])),
        atol=1e-5,
    )


def test_training_sampling_is_dynamic_and_seeded(mini_dataset_path):
    dataset = LiFlowDataset(path=mini_dataset_path, split="train")
    flow_times = {float(dataset[0]["flow_time"]) for _ in range(20)}
    starts = {float(dataset[0]["start_positions"].sum()) for _ in range(20)}
    assert len(flow_times) > 1
    assert len(starts) > 1

    def draw():
        return _as_numpy(
            LiFlowDataset(path=mini_dataset_path, split="train")[0]["start_positions"]
        )

    np.random.seed(0)
    first = draw()
    np.random.seed(0)
    np.testing.assert_array_equal(first, draw())


def test_zero_edge_graph_batches_through_liflow_collator(mini_dataset_path):
    dataset = LiFlowDataset(path=mini_dataset_path, split="train", seed=0)
    samples = [dataset[0], dataset[1]]
    empty_edges = [
        Data(
            num_nodes=int(s["start_positions"].shape[0]),
            start_positions=s["start_positions"],
            end_positions=s["end_positions"],
            prior=s["prior"],
            velocity=s["velocity"],
            elements=s["elements"],
            atomic_numbers=s["atomic_numbers"],
            edge_index=paddle.zeros([2, 0], dtype="int64"),
            shifts=paddle.zeros([0, 3], dtype="float32"),
            temperature=s["temperature"],
            flow_time=s["flow_time"],
        )
        for s in samples
    ]
    batch = LiFlowCollator()(empty_edges)
    assert list(batch["edge_index"].shape) == [2, 0]
    assert list(batch["shifts"].shape) == [0, 3]
    assert int(batch["batch"].max()) == 1


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
@pytest.mark.parametrize("num_workers", [0, 2])
def test_build_dataloader_transports_collated_graphs(
    mini_dataset_path, dataset_cls, num_workers
):
    cfg = OmegaConf.create(
        {
            "dataset": {
                "__class_name__": dataset_cls.__name__,
                "__init_params__": {
                    "path": str(mini_dataset_path),
                    "split": "train",
                    "seed": 0,
                },
            },
            "loader": {
                "num_workers": num_workers,
                "use_shared_memory": True,
                "collate_fn": "LiFlowCollator",
            },
            "sampler": {
                "__class_name__": "BatchSampler",
                "__init_params__": {
                    "batch_size": 2,
                    "shuffle": False,
                    "drop_last": False,
                },
            },
        }
    )
    batches = list(build_dataloader(cfg))
    assert len(batches) == 2
    first = batches[0]
    for key in ("start_positions", "end_positions", "prior", "velocity", "batch"):
        assert key in first
    assert int(first["batch"].max()) == 1


def test_build_dataloader_keeps_default_collator_for_other_datasets(tmp_path):
    data_dir = tmp_path / "md17"
    data_dir.mkdir(parents=True)
    (data_dir / "splits").mkdir()
    np.savez(
        data_dir / "md17_aspirin.npz",
        z=np.array([6, 1, 8, 1], dtype=np.int32),
        R=np.stack(
            [
                np.arange(12, dtype=np.float64).reshape(4, 3) * 0.01 + i * 0.01
                for i in range(4)
            ]
        ),
        E=np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float64),
        F=np.zeros((4, 4, 3), dtype=np.float64),
    )
    np.save(data_dir / "splits" / "aspirin_train_idx.npy", np.array([3, 1]))

    cfg = OmegaConf.create(
        {
            "dataset": {
                "__class_name__": "MD17Dataset",
                "__init_params__": {
                    "path": str(data_dir / "md17_aspirin.npz"),
                    "name": "aspirin",
                    "split": "train",
                    "cache_path": str(tmp_path / "cache"),
                    "build_molecule_cfg": {
                        "format": "dict",
                        "sanitize": False,
                        "add_hs": False,
                        "remove_hs": False,
                        "kekulize": False,
                        "num_cpus": 1,
                    },
                    "build_graph_cfg": {
                        "__class_name__": "RadiusGraphConverter",
                        "__init_params__": {
                            "cutoff": 5.0,
                            "return_triplet_indices": True,
                            "num_cpus": 1,
                        },
                    },
                },
            },
            "loader": {
                "num_workers": 0,
                "use_shared_memory": True,
                "collate_fn": "DefaultCollator",
            },
            "sampler": {
                "__class_name__": "BatchSampler",
                "__init_params__": {
                    "batch_size": 2,
                    "shuffle": False,
                    "drop_last": False,
                },
            },
        }
    )
    batches = list(build_dataloader(cfg))
    assert isinstance(batches[0], dict)
    for key in ("graph", "energy", "id"):
        assert key in batches[0]
    assert len(batches[0]["id"]) == 2


def _make_training_batch():
    start = paddle.to_tensor(
        np.random.RandomState(0).uniform(2.0, 5.0, size=(N_ATOMS, 3)),
        dtype="float32",
    )
    end = start + paddle.to_tensor(
        np.random.RandomState(1).uniform(-0.5, 0.5, size=(N_ATOMS, 3)),
        dtype="float32",
    )
    prior = paddle.zeros([N_ATOMS, 3], dtype="float32")
    return {
        "start_positions": start,
        "end_positions": end,
        "prior": prior,
        "velocity": end - (start + prior),
        "flow_time": paddle.to_tensor([0.5], dtype="float32"),
        "temperature": paddle.to_tensor([800.0], dtype="float32"),
        "elements": paddle.to_tensor([3, 8, 1, 6], dtype="int64"),
        "edge_index": paddle.to_tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype="int64"),
        "shifts": paddle.zeros([4, 3], dtype="float32"),
        "batch": paddle.zeros([N_ATOMS], dtype="int64"),
    }


def _make_inference_batch():
    return {
        "condition_positions": paddle.to_tensor(
            np.random.RandomState(2).uniform(2.0, 5.0, size=(N_ATOMS, 3)),
            dtype="float32",
        ),
        "flow_positions": paddle.to_tensor(
            np.random.RandomState(3).uniform(2.0, 5.0, size=(N_ATOMS, 3)),
            dtype="float32",
        ),
        "edge_index": paddle.to_tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype="int64"),
        "shifts": paddle.zeros([4, 3], dtype="float32"),
        "elements": paddle.to_tensor([3, 8, 1, 6], dtype="int64"),
        "node_time": paddle.to_tensor([0.2, 0.2, 0.2, 0.2], dtype="float32"),
        "node_temperature": paddle.to_tensor(
            [800.0, 800.0, 800.0, 800.0], dtype="float32"
        ),
    }


@pytest.fixture(scope="module")
def model():
    return LiFlow(
        num_features=16,
        num_radial_basis=8,
        num_layers=2,
        num_elements=77,
        r_max=5.0,
        r_offset=0.5,
        ref_temp=1000.0,
        prediction_mode="velocity",
        execution_backend="eager",
    )


@pytest.fixture
def training_batch():
    return _make_training_batch()


@pytest.fixture
def inference_batch():
    return _make_inference_batch()


def test_liflow_forward_and_loss(model, training_batch):
    output = model(training_batch)
    assert set(output) == {"loss_dict", "pred_dict"}
    pred = output["pred_dict"]["velocity"]
    expected = paddle.mean(
        paddle.sum((pred - training_batch["velocity"]) ** 2, axis=-1)
    )
    np.testing.assert_allclose(
        output["loss_dict"]["loss"].numpy(), expected.numpy(), rtol=1e-6, atol=1e-7
    )
    output["loss_dict"]["loss"].backward()


def test_predict_does_not_require_future_endpoint(model, inference_batch):
    prediction = model.predict(inference_batch)
    assert set(prediction) == {"velocity"}
    assert prediction["velocity"].shape == [N_ATOMS, 3]


class _ZeroVelocityModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()

    @paddle.no_grad()
    def predict(self, batch_data):
        num_atoms = batch_data["flow_positions"].shape[0]
        return {"velocity": paddle.zeros([num_atoms, 3], dtype="float32")}


def make_predictor() -> IntegratorPredictor:
    element_index = np.zeros(100, dtype=np.int64)
    element_index[[1, 3, 6, 8]] = [0, 1, 2, 3]
    return IntegratorPredictor(
        propagator_model=_ZeroVelocityModel(),
        corrector_model=_ZeroVelocityModel(),
        cutoff=5.0,
        periodic=True,
        element_index=element_index,
    )


@pytest.fixture()
def initial_sample():
    rng = np.random.default_rng(0)
    return {
        "positions": rng.normal(size=(N_ATOMS, 3)).astype(np.float32),
        "atomic_numbers": np.array([3, 8, 3, 8], dtype=np.int64),
        "lattice": np.eye(3, dtype=np.float32) * 10.0,
        "temperature": 800.0,
    }


def test_predictor_runs_and_validates_solver(initial_sample):
    predictor = make_predictor()
    for solver in ("euler", "heun"):
        trajectory = predictor.run(
            **initial_sample, steps=2, flow_steps=3, solver=solver, seed=42
        )
        assert trajectory.shape == (3, N_ATOMS, 3)
        assert trajectory.dtype == np.float32
        assert np.isfinite(trajectory).all()
    with pytest.raises(ValueError, match="solver"):
        predictor.run(**initial_sample, steps=1, flow_steps=2, solver="midpoint")
    assert "end_positions" not in inspect.signature(IntegratorPredictor.run).parameters


def test_metrics_are_consistent():
    trajectory = np.array([[[0.0, 0.0, 0.0]], [[1.0, 2.0, 2.0]]])
    assert IntegratorPredictor.calculate_msd(trajectory) == pytest.approx(9.0)

    rng = np.random.default_rng(0)
    positions = rng.normal(size=(12, N_ATOMS, 3))
    distance, rdf = IntegratorPredictor.calculate_average_rdf(
        positions, np.eye(3) * 10.0, rmax=5.0, nbins=50
    )
    assert distance.shape == (50,)
    assert rdf.shape == (50,)

    reference = np.stack([rng.normal(scale=0.1, size=(N_ATOMS, 3)) for _ in range(600)])
    metrics = IntegratorPredictor.evaluate_trajectory(
        reference[:30] + 1e-4, reference, np.array([3, 8, 3, 8]), np.eye(3) * 10.0
    )
    assert metrics["final_step"] == 29
    assert np.isfinite(metrics["rdf_mae"])


def _load_predict_module():
    path = REPO_ROOT / "molecular_dynamics_integrator" / "predict.py"
    spec = importlib.util.spec_from_file_location("liflow_predict_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tiny_checkpoint(directory: Path) -> Path:
    paddle.save(
        LiFlow(**TINY_INIT_PARAMS).state_dict(), str(directory / "best.pdparams")
    )
    config = {
        "Model": {"__class_name__": "LiFlow", "__init_params__": TINY_INIT_PARAMS},
        "Predict": {
            "propagator_model": None,
            "propagator_config": str(directory / "model.yaml"),
            "propagator_checkpoint": str(directory / "best.pdparams"),
            "corrector_model": None,
            "corrector_config": None,
            "corrector_checkpoint": None,
            "cutoff": 5.0,
            "periodic": True,
            "element_index": None,
            "temperature": 800.0,
            "steps": 2,
            "flow_steps": 2,
            "solver": "euler",
            "seed": 42,
        },
    }
    OmegaConf.save(OmegaConf.create(config), directory / "train.yaml")
    OmegaConf.save(
        OmegaConf.create({"Model": config["Model"]}), directory / "model.yaml"
    )
    return directory / "train.yaml"


def _run_predict(config: Path, output_dir: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    return subprocess.run(
        [
            sys.executable,
            "molecular_dynamics_integrator/predict.py",
            "-c",
            str(config),
            "-i",
            str(EXAMPLE_INPUT),
            "-o",
            str(output_dir),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )


def test_predict_entrypoint_writes_trajectory(tmp_path):
    result = _run_predict(_write_tiny_checkpoint(tmp_path), tmp_path / "output")
    assert result.returncode == 0, result.stdout + result.stderr

    trajectory = np.load(tmp_path / "output" / "trajectory.npy")
    assert trajectory.shape == (3, 4, 3)
    assert np.isfinite(trajectory).all()
    with open(tmp_path / "output" / "trajectory.xyz") as handle:
        frame_counts = [int(line.strip()) for line in handle if line.strip().isdigit()]
    assert frame_counts == [4, 4, 4]


@pytest.fixture(scope="module")
def offline_package(tmp_path_factory) -> Path:
    config = OmegaConf.to_container(
        OmegaConf.load(PROPAGATOR_CONFIG)["Model"], resolve=True
    )
    package = tmp_path_factory.mktemp("liflow_package")
    (package / "checkpoints").mkdir()
    paddle.save(
        build_model(config).state_dict(),
        str(package / "checkpoints" / "best.pdparams"),
    )
    OmegaConf.save({"Model": config}, package / f"{MODEL_NAME}.yaml")
    return package


@pytest.fixture
def local_package(monkeypatch, offline_package: Path) -> Path:
    monkeypatch.setattr(
        models_mod.download, "get_weights_path_from_url", lambda _: str(offline_package)
    )
    return offline_package


def test_liflow_package_loads_locally(local_package: Path):
    model, config = build_model_from_name(MODEL_NAME)
    params = config["Model"]["__init_params__"]
    assert type(model).__name__ == "LiFlow"
    assert model.num_features == params["num_features"]
    assert model.num_layers == params["num_layers"]
    state = paddle.load(str(local_package / "checkpoints" / "best.pdparams"))
    assert set(model.state_dict()) == set(state)
    for name, expected in model.state_dict().items():
        assert tuple(state[name].shape) == tuple(expected.shape)

    url = models_mod.MODEL_REGISTRY[MODEL_NAME]
    assert url.startswith("https://paddle-org.bj.bcebos.com/paddlematerials/")
    assert url.endswith(f"/{MODEL_NAME}.zip")


def test_liflow_offline_install_with_isolated_home(
    tmp_path, monkeypatch, offline_package: Path
):
    home = tmp_path / "home"
    weights = home / ".paddlemat" / "weights"
    weights.mkdir(parents=True)
    with zipfile.ZipFile(weights / f"{MODEL_NAME}.zip", "w") as archive:
        for relative in (f"{MODEL_NAME}.yaml", "checkpoints/best.pdparams"):
            archive.write(offline_package / relative, f"{MODEL_NAME}/{relative}")

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted by an offline test")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(download_mod, "WEIGHTS_HOME", str(weights))
    monkeypatch.setattr(download_mod.requests, "get", no_network)

    model, _ = build_model_from_name(MODEL_NAME)
    assert type(model).__name__ == "LiFlow"
    found = sorted(weights.rglob("best.pdparams"))
    assert len(found) == 1
    assert found[0].parent.name == "checkpoints"


def _make_runtime_model(execution_backend="eager"):
    with paddle.utils.unique_name.guard():
        paddle.seed(2026)
        return LiFlow(
            num_features=16,
            num_radial_basis=8,
            num_layers=2,
            num_elements=77,
            r_max=5.0,
            r_offset=0.5,
            ref_temp=1000.0,
            prediction_mode="velocity",
            execution_backend=execution_backend,
            runtime_options={"cinn": {"full_graph": False}},
        )


def patch_cinn_compile(monkeypatch):
    def fake_compile(function, **kwargs):
        del kwargs
        return function

    monkeypatch.setattr(cinn_module, "compile_cinn", fake_compile)
    monkeypatch.setattr(
        LiFlow, "validate_execution_backend", lambda self, **kwargs: None
    )


def test_runtime_uses_single_forward_boundary(monkeypatch, inference_batch):
    model = _make_runtime_model(execution_backend="cinn")
    model.eval()
    boundary_names = []
    monkeypatch.setattr(
        LiFlow,
        "_run_runtime",
        lambda self, name, function, *args, **kwargs: boundary_names.append(name)
        or function(*args, **kwargs),
    )

    prediction = model.predict(inference_batch)

    assert boundary_names == ["forward"]
    assert prediction["velocity"].shape == [N_ATOMS, 3]
    assert model.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }


def test_config_propagates_to_trainer_and_predictor(monkeypatch, tmp_path):
    patch_cinn_compile(monkeypatch)
    from ppmat.trainer.base_trainer import BaseTrainer

    model = _make_runtime_model(execution_backend="eager")
    optimizer = paddle.optimizer.Adam(learning_rate=1e-4, parameters=model.parameters())

    class _EmptyLoader:
        def __iter__(self):
            return iter([])

    trainer = BaseTrainer(
        {
            "max_epochs": 1,
            "output_dir": str(tmp_path),
            "save_freq": 0,
            "log_freq": 100,
            "start_eval_epoch": 1,
            "eval_freq": 1,
            "seed": 2026,
            "compute_metric_during_train": False,
            "use_amp": False,
            "eval_with_no_grad": True,
            "gradient_accumulation_steps": 1,
        },
        model,
        train_dataloader=_EmptyLoader(),
        val_dataloader=_EmptyLoader(),
        optimizer=optimizer,
        execution_config={
            "backend": "cinn",
            "__init_params__": {"full_graph": False},
        },
    )
    assert trainer.execution_backend == "cinn"
    assert trainer.model.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }

    predictor = IntegratorPredictor(
        propagator_model=_make_runtime_model(execution_backend="cinn"),
        corrector_model=_make_runtime_model(execution_backend="cinn"),
        cutoff=5.0,
        periodic=True,
    )
    assert predictor.propagator.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }
