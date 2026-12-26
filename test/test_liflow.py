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
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import paddle
import pgl
import pytest
from omegaconf import OmegaConf

import ppmat.models as models_mod
import ppmat.models.common.cinn as cinn_module
from ppmat.datasets import build_dataloader
from ppmat.datasets.collate_fn import DefaultCollator
from ppmat.datasets.mdtrajectory_dataset import MDTrajectoryDataset
from ppmat.datasets.mdtrajectory_dataset import NoisedFrameDataset
from ppmat.metrics.liflow_metric import calculate_average_rdf
from ppmat.metrics.liflow_metric import calculate_msd
from ppmat.metrics.liflow_metric import evaluate_trajectory
from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.models.common.graph_converter import LiFlowGraphConverter
from ppmat.models.common.graph_converter import build_liflow_graph
from ppmat.models.liflow.liflow import LiFlow
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import NormalPrior
from ppmat.predictor import IntegratorSampler
from ppmat.schedulers import FlowMatchingScheduler
from ppmat.utils import download as download_mod
from ppmat.vocab import LIFLOW_UNIVERSAL_ATOMIC_NUMBERS
from ppmat.vocab import build_vocab

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CLASSES = [MDTrajectoryDataset, NoisedFrameDataset]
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
def vocab():
    return build_vocab("liflow_universal")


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


def _node_feat(sample):
    return sample["graph"].node_feat


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
def test_dataset_returns_flow_matching_sample(mini_dataset_path, dataset_cls, vocab):
    sample = dataset_cls(
        path=mini_dataset_path, split="train", time_delay_steps=100, vocab=vocab
    )[0]
    assert set(sample) == {"graph", "velocity"}
    assert isinstance(sample["graph"], pgl.Graph)

    node_feat = _node_feat(sample)
    num_atoms = int(node_feat["start_positions"].shape[0])
    assert node_feat["prior"].shape == (num_atoms, 3)
    assert node_feat["velocity"].shape == (num_atoms, 3)
    assert node_feat["elements"].dtype == np.int64
    assert node_feat["temperature"].shape == (num_atoms,)
    assert node_feat["flow_time"].shape == (num_atoms,)
    assert sample["graph"].edge_feat["shifts"].shape[1] == 3
    assert sample["graph"].edges.shape[1] == 2
    assert sample["velocity"].data.shape == (num_atoms, 3)

    expected = node_feat["end_positions"] - (
        node_feat["start_positions"] + node_feat["prior"]
    )
    np.testing.assert_allclose(node_feat["velocity"], expected, atol=1e-6)
    np.testing.assert_allclose(sample["velocity"].data, expected, atol=1e-6)


def test_elements_follow_the_shared_vocabulary(mini_dataset_path, vocab):
    dataset = MDTrajectoryDataset(path=mini_dataset_path, split="train", vocab=vocab)
    sample = dataset[0]
    atomic_numbers = np.asarray(
        dataset.load_from_cache(dataset.trajectories[0])["atomic_numbers"]
    )
    expected = np.asarray(
        [vocab["atom"]["atomic_number_to_id"][int(z)] for z in atomic_numbers]
    )
    np.testing.assert_array_equal(sample["graph"].node_feat["elements"], expected)


def test_corrector_uses_clean_frame_and_noise(mini_dataset_path, vocab):
    dataset = NoisedFrameDataset(
        path=mini_dataset_path, split="train", seed=3, time_delay_steps=100, vocab=vocab
    )
    sample = dataset[0]
    node_feat = _node_feat(sample)
    row_idx = 0
    trajectory = dataset.load_from_cache(dataset.trajectories[row_idx])["positions"]
    clean = node_feat["end_positions"]
    noise = node_feat["start_positions"] - clean

    # ``end`` is an unused trajectory frame, and the input is that frame + noise.
    frame_idx = int(np.argmin(np.abs(trajectory - clean).sum(axis=(1, 2))))
    np.testing.assert_allclose(trajectory[frame_idx], clean, atol=1e-5)
    assert (
        int(dataset.row_data["t_start"][row_idx]) + dataset.time_delay_steps
        <= frame_idx
        < int(dataset.row_data["t_end"][row_idx])
    )
    assert np.abs(noise).max() > 0.0
    np.testing.assert_allclose(
        node_feat["velocity"],
        -(noise + node_feat["prior"]),
        atol=1e-5,
    )


def test_noised_dataset_builds_graph_from_noisy_frame(
    monkeypatch, mini_dataset_path, vocab
):
    import ppmat.models.common.graph_converter as graph_converter_module

    captured = {}
    real_get_neighbor_list_batch = graph_converter_module.get_neighbor_list_batch

    def capture(positions_batch, *args, **kwargs):
        captured["positions"] = np.asarray(positions_batch[0], dtype=np.float32)
        return real_get_neighbor_list_batch(positions_batch, *args, **kwargs)

    monkeypatch.setattr(graph_converter_module, "get_neighbor_list_batch", capture)
    dataset = NoisedFrameDataset(
        path=mini_dataset_path, split="train", seed=3, time_delay_steps=100, vocab=vocab
    )
    sample = dataset[0]
    np.testing.assert_allclose(
        captured["positions"], _node_feat(sample)["start_positions"], atol=1e-6
    )


def test_dataset_cache_is_reused(tmp_path, mini_dataset_path, vocab):
    cache_path = tmp_path / "cache"
    kwargs = {
        "path": mini_dataset_path,
        "split": "train",
        "cache_path": str(cache_path),
        "vocab": vocab,
    }
    first = MDTrajectoryDataset(**kwargs)
    trajectory_files = sorted((cache_path / "trajectories").glob("*.pkl"))
    assert trajectory_files
    mtimes = {path.name: path.stat().st_mtime_ns for path in trajectory_files}

    second = MDTrajectoryDataset(**kwargs)
    assert second.cache_exists
    assert {
        path.name: path.stat().st_mtime_ns
        for path in sorted((cache_path / "trajectories").glob("*.pkl"))
    } == mtimes
    assert first[0]["graph"].num_nodes == second[0]["graph"].num_nodes


def test_training_sampling_is_dynamic_and_seeded(mini_dataset_path, vocab):
    dataset = MDTrajectoryDataset(
        path=mini_dataset_path, split="train", time_delay_steps=100, vocab=vocab
    )
    flow_times = {
        float(dataset[0]["graph"].node_feat["flow_time"][0]) for _ in range(20)
    }
    starts = {
        float(dataset[0]["graph"].node_feat["start_positions"].sum()) for _ in range(20)
    }
    assert len(flow_times) > 1
    assert len(starts) > 1

    def draw():
        return MDTrajectoryDataset(
            path=mini_dataset_path, split="train", time_delay_steps=100, vocab=vocab
        )[0]["graph"].node_feat["start_positions"]

    np.random.seed(0)
    first = draw()
    np.random.seed(0)
    np.testing.assert_array_equal(first, draw())


def test_dataset_builds_connectivity_on_the_fly(mini_dataset_path, tmp_path, vocab):
    dataset = MDTrajectoryDataset(
        path=mini_dataset_path,
        split="train",
        cache_path=str(tmp_path / "cache"),
        vocab=vocab,
    )
    assert not hasattr(dataset, "graphs")
    sample = dataset[0]
    assert sample["graph"].edges.shape[1] > 0
    assert not (tmp_path / "cache" / "graphs").exists()


def test_existing_path_skips_download(mini_dataset_path, tmp_path, vocab, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("download must not run when path exists")

    monkeypatch.setattr(download_mod, "get_datasets_path_from_url", fail)
    dataset = MDTrajectoryDataset(
        path=str(mini_dataset_path),
        split="train",
        cache_path=str(tmp_path / "cache"),
        vocab=vocab,
    )
    assert Path(dataset.path) == Path(mini_dataset_path)


def test_custom_url_does_not_inherit_default_md5(
    mini_dataset_path, tmp_path, vocab, monkeypatch
):
    calls = []

    def fake_download(url, md5):
        calls.append((url, md5))
        return str(mini_dataset_path)

    monkeypatch.setattr(download_mod, "get_datasets_path_from_url", fake_download)
    monkeypatch.setattr(MDTrajectoryDataset, "url", "https://example.com/default.zip")
    monkeypatch.setattr(MDTrajectoryDataset, "md5", "default-md5")

    MDTrajectoryDataset(
        path=str(tmp_path / "missing"),
        url="https://example.com/custom.zip",
        cache_path=str(tmp_path / "cache_custom"),
        vocab=vocab,
    )
    MDTrajectoryDataset(
        path=str(tmp_path / "missing"),
        cache_path=str(tmp_path / "cache_default"),
        vocab=vocab,
    )
    assert calls == [
        ("https://example.com/custom.zip", None),
        ("https://example.com/default.zip", "default-md5"),
    ]


def test_download_resolves_archive_root(tmp_path, monkeypatch):
    root = tmp_path / "datasets" / "LiMDTrajectory"
    nested = root / "LiMDTrajectory"
    nested.mkdir(parents=True)
    (nested / "train.csv").write_text("")
    assert MDTrajectoryDataset._resolve_dataset_root(str(root), "train") == str(nested)

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "train.csv").write_text("")
    assert MDTrajectoryDataset._resolve_dataset_root(str(flat), "train") == str(flat)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError) as exc:
        MDTrajectoryDataset._resolve_dataset_root(str(empty), "train")
    assert "train.csv" in str(exc.value)
    assert str(empty / "LiMDTrajectory") in str(exc.value)


def test_download_handles_real_zip_layout(tmp_path, monkeypatch):
    archive_path = tmp_path / "LiMDTrajectory.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("LiMDTrajectory/", "")
        archive.writestr("LiMDTrajectory/train.csv", "")

    extracted = download_mod._uncompress_file_zip(str(archive_path))
    monkeypatch.setattr(
        download_mod, "get_datasets_path_from_url", lambda url, md5: extracted
    )
    resolved = MDTrajectoryDataset._resolve_dataset_root(extracted, "train")
    assert Path(resolved) == Path(extracted) / "LiMDTrajectory"
    assert (Path(resolved) / "train.csv").exists()


def test_download_zip_initializes_dataset(tmp_path, vocab, monkeypatch):
    import io

    buffer = io.BytesIO()
    np.savez(
        buffer,
        a=np.cumsum(np.random.default_rng(0).normal(size=(120, 4, 3)), axis=0),
    )
    buffer.seek(0)
    atomic_numbers = io.BytesIO()
    np.save(atomic_numbers, np.array({"a": np.array([3, 8, 3, 8])}, dtype=object))
    atomic_numbers.seek(0)
    lattice = io.BytesIO()
    np.save(lattice, np.array({"a": np.eye(3) * 10.0}, dtype=object))
    lattice.seek(0)

    archive_path = tmp_path / "LiMDTrajectory.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("LiMDTrajectory/", "")
        archive.writestr(
            "LiMDTrajectory/train.csv",
            "name,temp,t_start,t_end,prior_Li,prior_frame\na,800,0,119,0,0\n",
        )
        archive.writestr("LiMDTrajectory/positions_800K.npz", buffer.getvalue())
        archive.writestr("LiMDTrajectory/atomic_numbers.npy", atomic_numbers.getvalue())
        archive.writestr("LiMDTrajectory/lattice.npy", lattice.getvalue())

    monkeypatch.setattr(
        download_mod,
        "get_datasets_path_from_url",
        lambda url, md5: download_mod._uncompress_file_zip(str(archive_path)),
    )
    dataset = MDTrajectoryDataset(
        path=str(tmp_path / "missing"),
        split="train",
        cache_path=str(tmp_path / "cache"),
        vocab=vocab,
    )
    sample = dataset[0]
    assert sample["graph"].num_nodes == 4
    assert sample["graph"].node_feat["elements"].shape[0] == 4


@pytest.mark.parametrize(
    "config_name,split",
    [
        ("liflow_universal_propagator.yaml", "train"),
        ("liflow_universal_propagator.yaml", "val"),
        ("liflow_universal_propagator.yaml", "test"),
        ("liflow_universal_corrector.yaml", "train"),
        ("liflow_universal_corrector.yaml", "val"),
    ],
)
def test_real_config_dataloaders(
    config_name, split, mini_dataset_path, tmp_path, vocab
):
    config_path = (
        REPO_ROOT / "molecular_dynamics_integrator" / "configs" / "liflow" / config_name
    )
    cfg = OmegaConf.load(config_path)
    split_cfg = cfg.Dataset[split]
    init_params = split_cfg.dataset.__init_params__
    init_params.path = str(mini_dataset_path)
    init_params.cache_path = str(tmp_path / f"cache_{split}")
    split_cfg.loader.num_workers = 0
    split_cfg.loader.use_shared_memory = False
    split_cfg.sampler.__init_params__.batch_size = 2
    split_cfg.sampler.__init_params__.shuffle = False

    batches = list(build_dataloader(split_cfg, vocab=vocab))
    assert batches
    graph = batches[0]["graph"]
    assert isinstance(graph, pgl.Graph)
    assert graph.num_nodes > 0
    assert graph.node_feat["start_positions"].shape[1] == 3
    assert graph.node_feat["elements"].shape[0] == graph.num_nodes
    assert tuple(batches[0]["velocity"].shape) == (graph.num_nodes, 3)


def test_zero_edge_graphs_batch_through_default_collator():
    graphs = [
        pgl.Graph(
            num_nodes=N_ATOMS,
            edges=np.empty((0, 2), dtype=np.int64),
            node_feat={
                "elements": np.arange(N_ATOMS, dtype=np.int64),
                "temperature": np.full([N_ATOMS], 800.0, dtype=np.float32),
            },
            edge_feat={"shifts": np.empty((0, 3), dtype=np.float32)},
        )
        for _ in range(2)
    ]
    batch = DefaultCollator()([{"graph": graph} for graph in graphs])
    assert batch["graph"].num_nodes == 2 * N_ATOMS
    assert batch["graph"].edges.shape == (0, 2)
    assert batch["graph"].node_feat["elements"].shape == (2 * N_ATOMS,)


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
@pytest.mark.parametrize("num_workers", [0, 2])
def test_build_dataloader_transports_collated_graphs(
    mini_dataset_path, dataset_cls, num_workers, vocab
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
                "use_shared_memory": False,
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
    batches = list(build_dataloader(cfg, vocab=vocab))
    assert len(batches) == 2
    graph = batches[0]["graph"]
    assert isinstance(graph, pgl.Graph)
    assert graph.node_feat["start_positions"].shape[1] == 3
    assert graph.node_feat["temperature"].shape[0] == graph.num_nodes
    assert tuple(batches[0]["velocity"].shape) == (graph.num_nodes, 3)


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
    start = (
        np.random.RandomState(0).uniform(2.0, 5.0, size=(N_ATOMS, 3)).astype("float32")
    )
    end = start + np.random.RandomState(1).uniform(-0.5, 0.5, size=(N_ATOMS, 3)).astype(
        "float32"
    )
    prior = np.zeros([N_ATOMS, 3], dtype=np.float32)
    node_feat = {
        "start_positions": start,
        "end_positions": end,
        "prior": prior,
        "velocity": end - (start + prior),
        "elements": np.array([3, 8, 1, 6], dtype=np.int64),
        "atomic_numbers": np.array([3, 8, 1, 6], dtype=np.int64),
        "flow_time": np.full([N_ATOMS], 0.5, dtype=np.float32),
        "temperature": np.full([N_ATOMS], 800.0, dtype=np.float32),
    }
    edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
    return {"graph": build_liflow_graph(node_feat, edge_index, np.zeros([4, 3]))}


def _make_inference_batch():
    node_feat = {
        "condition_positions": np.random.RandomState(2)
        .uniform(2.0, 5.0, size=(N_ATOMS, 3))
        .astype("float32"),
        "flow_positions": np.random.RandomState(3)
        .uniform(2.0, 5.0, size=(N_ATOMS, 3))
        .astype("float32"),
        "elements": np.array([3, 8, 1, 6], dtype=np.int64),
        "flow_time": np.full([N_ATOMS], 0.2, dtype=np.float32),
        "temperature": np.full([N_ATOMS], 800.0, dtype=np.float32),
    }
    edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
    return {"graph": build_liflow_graph(node_feat, edge_index, np.zeros([4, 3]))}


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
        paddle.sum(
            (pred - paddle.to_tensor(training_batch["graph"].node_feat["velocity"]))
            ** 2,
            axis=-1,
        )
    )
    np.testing.assert_allclose(
        output["loss_dict"]["loss"].numpy(), expected.numpy(), rtol=1e-6, atol=1e-7
    )
    output["loss_dict"]["loss"].backward()


def test_sample_does_not_require_future_endpoint(model, inference_batch):
    result = model.sample(inference_batch, flow_steps=1, solver="euler")
    assert set(result) == {"positions"}
    assert result["positions"].shape == [N_ATOMS, 3]


def test_sample_integrates_flow_and_keeps_zero_velocity(model, inference_batch):
    result = model.sample(inference_batch, flow_steps=2, solver="euler")
    assert result["positions"].shape == [N_ATOMS, 3]
    with pytest.raises(ValueError, match="solver"):
        model.sample(inference_batch, flow_steps=2, solver="midpoint")


class _ZeroVelocityModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()

    @paddle.no_grad()
    def sample(self, batch_data, flow_steps=10, solver="euler"):
        graph = batch_data["graph"].tensor()
        return {"positions": graph.node_feat["flow_positions"]}


class _RecordingModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.condition = None
        self.flow = None

    @paddle.no_grad()
    def sample(self, batch_data, flow_steps=10, solver="euler"):
        graph = batch_data["graph"].tensor()
        self.condition = graph.node_feat["condition_positions"].numpy().copy()
        self.flow = graph.node_feat["flow_positions"].numpy().copy()
        return {"positions": graph.node_feat["flow_positions"]}


def make_predictor(vocab) -> IntegratorSampler:
    return IntegratorSampler(
        model=_ZeroVelocityModel(),
        corrector=_ZeroVelocityModel(),
        cutoff=5.0,
        periodic=True,
        vocab=vocab,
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


def test_predictor_runs_and_validates_solver(initial_sample, vocab):
    predictor = make_predictor(vocab)
    for solver in ("euler", "heun"):
        trajectory = predictor.run(
            **initial_sample, steps=2, flow_steps=3, solver=solver, seed=42
        )
        assert trajectory.shape == (3, N_ATOMS, 3)
        assert trajectory.dtype == np.float32
        assert np.isfinite(trajectory).all()
    with pytest.raises(ValueError, match="solver"):
        predictor.run(**initial_sample, steps=1, flow_steps=2, solver="midpoint")
    assert "end_positions" not in inspect.signature(IntegratorSampler.run).parameters


def test_from_frame_matches_run(initial_sample, vocab):
    predictor = make_predictor(vocab)
    frame = {
        "positions": initial_sample["positions"],
        "atomic_numbers": initial_sample["atomic_numbers"],
        "lattice": initial_sample["lattice"],
        "temperature": initial_sample["temperature"],
    }
    from_frame = predictor.from_frame(
        frame,
        steps=2,
        sample_params={"flow_steps": 2, "solver": "euler", "seed": 7},
    )
    run = predictor.run(**initial_sample, steps=2, flow_steps=2, solver="euler", seed=7)
    np.testing.assert_array_equal(from_frame, run)


def test_corrector_flow_starts_from_prior(initial_sample, vocab):
    corrector = _RecordingModel()
    predictor = IntegratorSampler(
        model=_ZeroVelocityModel(),
        corrector=corrector,
        corrector_prior=NormalPrior(scale=1.0),
        cutoff=5.0,
        periodic=True,
        vocab=vocab,
    )
    predictor.run(
        **initial_sample,
        steps=1,
        flow_steps=1,
        corrector_every=1,
        fix_com=False,
        seed=0,
    )
    assert corrector.flow is not None
    assert np.abs(corrector.flow - corrector.condition).max() > 0


def test_graph_converter_encodes_vocab_with_string_keys():
    converter = LiFlowGraphConverter(
        vocab={"atom": {"atomic_number_to_id": {"3": 0, "8": 1}}}
    )
    elements = converter.encode_elements(np.array([3, 8, 3], dtype=np.int64))
    np.testing.assert_array_equal(elements, [0, 1, 0])
    with pytest.raises(KeyError, match="missing from the atom vocabulary"):
        converter.encode_elements(np.array([6], dtype=np.int64))


def test_liflow_vocab_matches_released_element_index():
    vocab = build_vocab("liflow_universal")
    id_to_atomic_number = vocab["atom"]["id_to_atomic_number"]
    assert vocab["atom"]["num_embeddings"] == 77
    assert [id_to_atomic_number[index] for index in range(77)] == list(
        LIFLOW_UNIVERSAL_ATOMIC_NUMBERS
    )
    assert id_to_atomic_number[0] == 1
    assert id_to_atomic_number[1] == 3
    assert id_to_atomic_number[76] == 92


def test_scheduler_owns_prior_sampling():
    scheduler = FlowMatchingScheduler(prediction_mode="velocity")
    assert isinstance(scheduler.prior, AdaptiveMaxwellBoltzmannPrior)

    atomic_numbers = np.array([3, 8, 3, 8], dtype=np.int64)
    masses = np.array([6.94, 15.999, 6.94, 15.999])
    rng = np.random.default_rng(0)
    prior = scheduler.sample_prior(
        shape=(4, 3),
        atomic_numbers=atomic_numbers,
        masses=masses,
        temperature=800.0,
        rng=rng,
    )
    assert prior.shape == (4, 3)
    assert np.isfinite(prior).all()

    corrector_scheduler = FlowMatchingScheduler(prior=MaxwellBoltzmannPrior(scale=0.1))
    corrector_prior = corrector_scheduler.sample_prior(
        shape=(4, 3),
        atomic_numbers=atomic_numbers,
        masses=masses,
        temperature=800.0,
        rng=rng,
    )
    assert corrector_prior.shape == (4, 3)
    assert np.isfinite(corrector_prior).all()


def test_collated_velocity_matches_graph_node_order(mini_dataset_path, vocab):
    dataset = MDTrajectoryDataset(
        path=mini_dataset_path, split="train", time_delay_steps=100, vocab=vocab
    )
    samples = [dataset[0], dataset[1]]
    batch = DefaultCollator()(samples)
    expected = np.concatenate([sample["velocity"].data for sample in samples], axis=0)
    np.testing.assert_array_equal(np.asarray(batch["velocity"]), expected)
    assert tuple(batch["velocity"].shape) == (batch["graph"].num_nodes, 3)
    metric = paddle.nn.MSELoss()(batch["velocity"], batch["velocity"])
    assert float(metric) == pytest.approx(0.0, abs=1e-6)


def test_sampler_no_longer_has_private_element_or_batch_helpers():
    assert not hasattr(IntegratorSampler, "_elements")
    assert not hasattr(IntegratorSampler, "_build_batch")
    assert not hasattr(IntegratorSampler, "element_index")


def test_sampler_accepts_structures_cif_and_molecule(tmp_path, vocab):
    from pymatgen.core import Lattice
    from pymatgen.core import Structure
    from rdkit import Chem
    from rdkit.Chem import AllChem

    sampler = IntegratorSampler(
        model=_ZeroVelocityModel(),
        cutoff=5.0,
        periodic=True,
        vocab=vocab,
    )
    structure = Structure(
        Lattice.cubic(8.0),
        ["Li", "O", "Li", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )
    trajectory = sampler.from_structures(
        structure, sample_params={"flow_steps": 1, "seed": 0}
    )
    assert trajectory.shape == (26, 4, 3)

    cif_path = tmp_path / "structure.cif"
    structure.to(filename=str(cif_path))
    assert sampler.from_cif_file(
        str(cif_path), sample_params={"flow_steps": 1, "seed": 0}
    ).shape == (26, 4, 3)

    molecule = Chem.AddHs(Chem.MolFromSmiles("CO"))
    AllChem.EmbedMolecule(molecule, randomSeed=0)
    molecule_trajectory = sampler.from_molecule(
        molecule, sample_params={"flow_steps": 1, "seed": 0}
    )
    assert molecule_trajectory.shape == (26, molecule.GetNumAtoms(), 3)
    assert np.isfinite(molecule_trajectory).all()

    without_conformer = Chem.MolFromSmiles("CO")
    with pytest.raises(ValueError, match="conformer"):
        sampler.from_molecule(without_conformer)


def test_metrics_are_consistent():
    trajectory = np.array([[[0.0, 0.0, 0.0]], [[1.0, 2.0, 2.0]]])
    assert calculate_msd(trajectory) == pytest.approx(9.0)

    rng = np.random.default_rng(0)
    positions = rng.normal(size=(12, N_ATOMS, 3))
    distance, rdf = calculate_average_rdf(
        positions, np.eye(3) * 10.0, rmax=5.0, nbins=50
    )
    assert distance.shape == (50,)
    assert rdf.shape == (50,)

    reference = np.stack([rng.normal(scale=0.1, size=(N_ATOMS, 3)) for _ in range(600)])
    metrics = IntegratorSampler.compute_metric(
        reference[:30] + 1e-4, reference, np.array([3, 8, 3, 8]), np.eye(3) * 10.0
    )
    assert metrics["final_step"] == 29
    assert np.isfinite(metrics["rdf_mae"])


@pytest.mark.parametrize("num_frames", [0, 500])
def test_evaluate_trajectory_rejects_short_reference(num_frames):
    reference = np.zeros((num_frames, N_ATOMS, 3), dtype=np.float32)
    prediction = np.ones((2, N_ATOMS, 3), dtype=np.float32)
    with pytest.raises(ValueError) as exc:
        evaluate_trajectory(
            prediction,
            reference,
            np.array([3, 8, 3, 8]),
            np.eye(3, dtype=np.float32) * 10.0,
        )
    message = str(exc.value)
    assert f"{num_frames} frames" in message
    assert "501" in message


@pytest.mark.parametrize("num_frames", [501, 600])
def test_evaluate_trajectory_accepts_minimum_reference(num_frames):
    rng = np.random.default_rng(0)
    reference = rng.normal(scale=0.1, size=(num_frames, N_ATOMS, 3)).astype(np.float32)
    prediction = reference[:2].copy()
    metrics = evaluate_trajectory(
        prediction,
        reference,
        np.array([3, 8, 3, 8]),
        np.eye(3, dtype=np.float32) * 10.0,
    )
    assert metrics["final_step"] == 1
    assert np.isfinite(metrics["rdf_mae"])


def test_evaluate_trajectory_normal_metrics_are_unchanged():
    base = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]
    )
    time = np.arange(600, dtype=np.float64)[:, None, None]
    axis = np.arange(3)[None, None, :]
    reference = (base[None] + 0.05 * np.sin(time / 10.0 + axis)).astype(np.float32)
    prediction = (reference[:26] + 1e-4).astype(np.float32)
    metrics = evaluate_trajectory(
        prediction,
        reference,
        np.array([3, 8, 3, 8]),
        np.eye(3, dtype=np.float32) * 10.0,
    )
    assert metrics["msd_Li"] == pytest.approx(0.013349427087547383, rel=1e-9)
    assert metrics["msd_Li_ref"] == pytest.approx(0.015330245656901553, rel=1e-9)
    assert metrics["msd_frame"] == pytest.approx(0.013349428833876686, rel=1e-9)
    assert metrics["msd_frame_ref"] == pytest.approx(0.015330235298401718, rel=1e-9)
    assert metrics["rdf_mae"] == pytest.approx(0.021069792809179404, rel=1e-9)
    assert metrics["final_step"] == 25


def test_evaluate_trajectory_rejects_empty_prediction():
    reference = np.zeros((501, N_ATOMS, 3), dtype=np.float32)
    prediction = np.zeros((0, N_ATOMS, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="prediction trajectory"):
        evaluate_trajectory(
            prediction,
            reference,
            np.array([3, 8, 3, 8]),
            np.eye(3, dtype=np.float32) * 10.0,
        )


def test_calculate_average_rdf_rejects_empty_trajectory():
    with pytest.raises(ValueError, match="at least one frame"):
        calculate_average_rdf(
            np.zeros((0, N_ATOMS, 3), dtype=np.float32),
            np.eye(3, dtype=np.float32) * 10.0,
        )


def _load_predict_module():
    path = REPO_ROOT / "molecular_dynamics_integrator" / "predict.py"
    spec = importlib.util.spec_from_file_location("liflow_predict_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tiny_checkpoint(directory: Path) -> tuple[Path, Path]:
    checkpoint = directory / "best.pdparams"
    paddle.save(LiFlow(**TINY_INIT_PARAMS).state_dict(), str(checkpoint))
    config = {
        "Vocabulary": "liflow_universal",
        "Model": {"__class_name__": "LiFlow", "__init_params__": TINY_INIT_PARAMS},
        "Predict": {
            "cutoff": 5.0,
            "periodic": True,
            "graph_converter": {
                "__class_name__": "LiFlowGraphConverter",
                "__init_params__": {"cutoff": 5.0, "periodic": True},
            },
            "temperature": 800.0,
            "steps": 2,
            "flow_steps": 2,
            "solver": "euler",
            "corrector_every": 1,
            "fix_com": True,
            "num_retries": 2,
            "seed": 42,
        },
    }
    config_path = directory / "train.yaml"
    OmegaConf.save(OmegaConf.create(config), config_path)
    return config_path, checkpoint


def _run_predict(config: Path, checkpoint: Path, output_dir: Path, extra_args=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    return subprocess.run(
        [
            sys.executable,
            "molecular_dynamics_integrator/predict.py",
            "--config_path",
            str(config),
            "--checkpoint_path",
            str(checkpoint),
            "-i",
            str(EXAMPLE_INPUT),
            "-o",
            str(output_dir),
        ]
        + list(extra_args or []),
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )


def test_predict_entrypoint_writes_trajectory(tmp_path):
    config, checkpoint = _write_tiny_checkpoint(tmp_path)
    result = _run_predict(config, checkpoint, tmp_path / "output")
    assert result.returncode == 0, result.stdout + result.stderr

    trajectory = np.load(tmp_path / "output" / "trajectory.npy")
    assert trajectory.shape == (3, 4, 3)
    assert np.isfinite(trajectory).all()
    with open(tmp_path / "output" / "trajectory.xyz") as handle:
        frame_counts = [int(line.strip()) for line in handle if line.strip().isdigit()]
    assert frame_counts == [4, 4, 4]
    assert (tmp_path / "output" / "run_metadata.json").exists()


def test_predict_entrypoint_computes_metrics(tmp_path):
    config, checkpoint = _write_tiny_checkpoint(tmp_path)
    rng = np.random.default_rng(0)
    reference = rng.normal(scale=0.1, size=(600, N_ATOMS, 3)).astype(np.float32)
    reference_path = tmp_path / "reference.npy"
    np.save(reference_path, reference)

    output = tmp_path / "output"
    result = _run_predict(
        config,
        checkpoint,
        output,
        ["--reference_path", str(reference_path)],
    )
    assert result.returncode == 0, result.stdout + result.stderr

    metrics_path = output / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text())
    assert metrics["final_step"] == 2
    assert np.isfinite(metrics["msd_Li"])
    assert np.isfinite(metrics["rdf_mae"])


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

    result = model.sample(inference_batch, flow_steps=1, solver="euler")

    assert boundary_names == ["forward"]
    assert result["positions"].shape == [N_ATOMS, 3]
    assert model.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }


def test_config_propagates_to_trainer_and_predictor(monkeypatch, tmp_path, vocab):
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

    sampler = IntegratorSampler(
        model=_make_runtime_model(execution_backend="cinn"),
        corrector=_make_runtime_model(execution_backend="cinn"),
        cutoff=5.0,
        periodic=True,
        vocab=vocab,
    )
    assert sampler.propagator.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }
