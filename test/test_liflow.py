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

"""Tests for the LiFlow molecular dynamics integrator.

The file covers the LiFlow dataset, the model forward/predict contract, the
integrator predictor and its evaluation helpers, the ``predict.py`` entrypoint,
the released checkpoint package, and the shared runtime boundary.
"""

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
from ase import units
from omegaconf import OmegaConf

import ppmat.models as models_mod
import ppmat.models.common.cinn as cinn_module
from ppmat.datasets import build_dataloader
from ppmat.datasets.collate_fn import DefaultCollator
from ppmat.datasets.collate_fn import LiFlowCollator
from ppmat.datasets.geometric_data_type.data import Data
from ppmat.datasets.liflow_dataset import LiFlowDataset
from ppmat.datasets.liflow_dataset import NoisedFrameDataset
from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.models.liflow.liflow import LiFlow
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import UniformScaleNormalPrior
from ppmat.predictor import IntegratorPredictor
from ppmat.utils import download as download_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CLASSES = [LiFlowDataset, NoisedFrameDataset]
N_ATOMS = 4

MODEL_NAME = "liflow_universal"
PROPAGATOR_CONFIG = (
    REPO_ROOT
    / "molecular_dynamics_integrator"
    / "liflow"
    / "configs"
    / "liflow_universal_propagator.yaml"
)
NETWORK_TESTS = os.environ.get("LIFLOW_NETWORK_TESTS") == "1"

EXAMPLE_INPUT = (
    REPO_ROOT
    / "molecular_dynamics_integrator"
    / "liflow"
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


# ---------------------------------------------------------------------------
# Dataset, sampling and collation
# ---------------------------------------------------------------------------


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
def test_dataset_returns_data_samples(mini_dataset_path, dataset_cls):
    sample = dataset_cls(path=mini_dataset_path, split="train", time_delay_steps=100)[0]
    assert isinstance(sample, Data)

    num_atoms = int(sample["start_positions"].shape[0])
    assert sample["start_positions"].shape == [num_atoms, 3]
    assert sample["end_positions"].shape == [num_atoms, 3]
    assert sample["prior"].shape == [num_atoms, 3]
    assert sample["velocity"].shape == [num_atoms, 3]
    assert sample["elements"].shape == [num_atoms]
    assert sample["atomic_numbers"].shape == [num_atoms]
    assert sample["elements"].dtype == paddle.int64
    assert sample["atomic_numbers"].dtype == paddle.int64
    assert sample["edge_index"].dtype == paddle.int64
    assert sample["edge_index"].shape[0] == 2
    assert sample["shifts"].shape == [sample["edge_index"].shape[1], 3]

    # Graph-level scalars are 0-dim so ``Batch.from_data_list`` promotes them.
    assert sample["temperature"].ndim == 0
    assert sample["flow_time"].ndim == 0
    assert float(sample["flow_time"]) >= 0.0
    assert float(sample["flow_time"]) <= 1.0

    expected_velocity = sample["end_positions"] - (
        sample["start_positions"] + sample["prior"]
    )
    np.testing.assert_allclose(
        _as_numpy(sample["velocity"]), _as_numpy(expected_velocity), atol=1e-6
    )


def test_propagator_endpoints_are_time_delayed_frames(mini_dataset_path):
    dataset = LiFlowDataset(path=mini_dataset_path, split="train", seed=3)
    for idx in range(3):
        sample = dataset[idx]
        row = dataset._df.iloc[idx]
        trajectory = np.asarray(
            dataset._get_positions(str(row["name"]), float(row["temp"]))[str(row["name"])]
        )
        start = _as_numpy(sample["start_positions"])
        end = _as_numpy(sample["end_positions"])
        start_idx = int(np.argmin(np.abs(trajectory - start).sum(axis=(1, 2))))
        end_idx = int(np.argmin(np.abs(trajectory - end).sum(axis=(1, 2))))
        np.testing.assert_allclose(trajectory[start_idx], start, atol=1e-5)
        np.testing.assert_allclose(trajectory[end_idx], end, atol=1e-5)
        assert end_idx - start_idx == dataset.time_delay_steps
        assert int(row["t_start"]) <= start_idx
        assert end_idx < int(row["t_end"])


def test_corrector_uses_clean_frame_and_noise_only(mini_dataset_path):
    dataset = NoisedFrameDataset(path=mini_dataset_path, split="train", seed=3)
    sample = dataset[0]
    row = dataset._df.iloc[0]
    trajectory = np.asarray(
        dataset._get_positions(str(row["name"]), float(row["temp"]))[str(row["name"])]
    )
    clean = _as_numpy(sample["end_positions"])
    noisy = _as_numpy(sample["start_positions"])
    prior = _as_numpy(sample["prior"])
    velocity = _as_numpy(sample["velocity"])

    # ``end`` is a real, untouched trajectory frame...
    dist = np.abs(trajectory - clean).sum(axis=(1, 2))
    frame_idx = int(np.argmin(dist))
    np.testing.assert_allclose(trajectory[frame_idx], clean, atol=1e-5)
    assert (
        int(row["t_start"]) + dataset.time_delay_steps <= frame_idx < int(row["t_end"])
    )

    # ...the noisy input is that frame plus noise...
    noise = noisy - clean
    assert np.abs(noise).max() > 0.0

    # ...and the flow-matching target is exactly ``-(noise + prior)``.
    np.testing.assert_allclose(velocity, -(noise + prior), atol=1e-5)


def test_uniform_scale_normal_prior_noise_statistics():
    # Drive the prior with an explicit, independent generator: the statistics
    # must not depend on the global NumPy RNG state.
    prior = UniformScaleNormalPrior(scale=0.25, seed=1234)
    rng = np.random.default_rng(20260910)
    noise = prior.sample(shape=(2000, 3), rng=rng)
    # ``UniformScaleNormalPrior(0.25)`` draws one sigma per atom from U(0, 0.25),
    # so the pooled 3D standard deviation is ``0.25 / sqrt(3)``.
    expected_std = 0.25 / np.sqrt(3.0)
    std_error = expected_std / np.sqrt(2.0 * (noise.size - 1))
    assert abs(float(noise.std()) - expected_std) < 4.0 * std_error
    assert abs(float(noise.mean())) < 4.0 * expected_std / np.sqrt(noise.size)


def test_corrector_applies_the_injected_noise_verbatim(mini_dataset_path):
    """The corrector noise is exactly ``start - end`` for any injected prior."""

    class _ConstantNoise:
        def sample(self, shape, rng=None):
            return np.full(shape, 0.25, dtype=np.float32)

    dataset = NoisedFrameDataset(
        path=mini_dataset_path, split="train", seed=5, noise=_ConstantNoise()
    )
    for idx in range(len(dataset)):
        sample = dataset[idx]
        noise = _as_numpy(sample["start_positions"]) - _as_numpy(
            sample["end_positions"]
        )
        np.testing.assert_allclose(noise, 0.25, atol=1e-6)
        # ``velocity = end - (start + prior) = -(noise + prior)``.
        np.testing.assert_allclose(
            _as_numpy(sample["velocity"]),
            -(noise + _as_numpy(sample["prior"])),
            atol=1e-6,
        )


def test_train_sampling_is_dynamic(mini_dataset_path):
    for dataset_cls in DATASET_CLASSES:
        dataset = dataset_cls(path=mini_dataset_path, split="train")
        flow_times = {float(dataset[0]["flow_time"]) for _ in range(20)}
        starts = {float(dataset[0]["start_positions"].sum()) for _ in range(20)}
        # Time, window, prior and noise are resampled on every access; a frozen
        # cache would collapse both sets to a single value.
        assert len(flow_times) > 1
        assert len(starts) > 1


def test_train_sampling_follows_global_seed(mini_dataset_path):
    def draw():
        return _as_numpy(
            LiFlowDataset(path=mini_dataset_path, split="train")[0]["start_positions"]
        )

    np.random.seed(0)
    first = draw()
    np.random.seed(0)
    np.testing.assert_array_equal(first, draw())
    np.random.seed(1)
    assert not np.allclose(first, draw())


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
def test_validation_samples_are_deterministic(mini_dataset_path, dataset_cls):
    dataset = dataset_cls(path=mini_dataset_path, split="val", seed=42)
    assert len(dataset) == 2 * 11
    first = dataset[0]
    second = dataset_cls(path=mini_dataset_path, split="val", seed=42)[0]
    for key in (
        "start_positions",
        "end_positions",
        "prior",
        "flow_time",
        "edge_index",
        "shifts",
    ):
        np.testing.assert_array_equal(_as_numpy(first[key]), _as_numpy(second[key]))

    # All flow times of one row share the same (start, end, prior) pair.
    same_row = dataset[1]
    np.testing.assert_array_equal(
        _as_numpy(first["start_positions"]), _as_numpy(same_row["start_positions"])
    )
    np.testing.assert_array_equal(
        _as_numpy(first["prior"]), _as_numpy(same_row["prior"])
    )
    assert float(first["flow_time"]) == 0.0
    assert float(dataset[10]["flow_time"]) == pytest.approx(1.0)


def test_validation_seed_changes_the_draw(mini_dataset_path):
    first = LiFlowDataset(path=mini_dataset_path, split="val", seed=42)[0]
    second = LiFlowDataset(path=mini_dataset_path, split="val", seed=43)[0]
    assert not np.allclose(
        _as_numpy(first["start_positions"]), _as_numpy(second["start_positions"])
    )
    assert not np.allclose(_as_numpy(first["prior"]), _as_numpy(second["prior"]))


def test_splits_are_disjoint(mini_dataset_path):
    splits = {
        name: set(LiFlowDataset(path=mini_dataset_path, split=name).sample_ids)
        for name in ("train", "val", "test")
    }
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["val"].isdisjoint(splits["test"])


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
def test_default_collator_offsets_variable_length_graphs(
    mini_dataset_path, dataset_cls
):
    dataset = dataset_cls(path=mini_dataset_path, split="train", seed=0)
    batch = DefaultCollator()([dataset[0], dataset[2]])
    num_nodes = int(batch["start_positions"].shape[0])
    assert batch["start_positions"].shape == [num_nodes, 3]
    assert batch["elements"].dtype == paddle.int64
    assert int(batch["batch"].max()) == 1
    assert int(batch["batch"].min()) == 0
    assert int(batch["batch"].shape[0]) == num_nodes
    # Graph-level scalars become one value per graph.
    assert batch["temperature"].shape == [2]
    assert batch["flow_time"].shape == [2]
    # ``__inc__`` shifts the second graph's edges by the first graph's size.
    first_nodes = int(dataset[0]["start_positions"].shape[0])
    second_edge_index = _as_numpy(dataset[2]["edge_index"])
    assert _as_numpy(batch["edge_index"]).min() >= 0
    if second_edge_index.size:
        assert _as_numpy(batch["edge_index"]).max() >= first_nodes + (
            second_edge_index.min()
        )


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
    assert batch["start_positions"].shape[0] == sum(
        int(s["start_positions"].shape[0]) for s in samples
    )
    assert int(batch["batch"].max()) == 1


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
def test_short_window_is_rejected(tmp_path, mini_dataset_path, dataset_cls):
    import pandas as pd

    source = mini_dataset_path
    for name in ("atomic_numbers.npy", "element_index.npy", "lattice.npy"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    for name in ("positions_800K.npz",):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    pd.DataFrame(
        {
            "name": ["train_a"],
            "temp": [800],
            "t_start": [0],
            "t_end": [100],
            "prior_Li": [1],
            "prior_frame": [0],
            "comp": ["mini"],
        }
    ).to_csv(tmp_path / "train.csv", index=False)
    dataset = dataset_cls(path=tmp_path, split="train", time_delay_steps=100)
    with pytest.raises(ValueError, match="shorter"):
        dataset[0]


def test_missing_directory_without_url_raises(tmp_path):
    for dataset_cls in DATASET_CLASSES:
        with pytest.raises(FileNotFoundError, match="does not exist"):
            dataset_cls(path=tmp_path / "missing", split="train")


def test_url_requires_md5(tmp_path):
    for dataset_cls in DATASET_CLASSES:
        with pytest.raises(ValueError, match="md5"):
            dataset_cls(
                path=tmp_path / "missing",
                split="train",
                url="https://example.invalid/liflow.zip",
            )


def test_no_default_download_url():
    # The LiFlow training archive is not hosted by PaddleMaterials: neither
    # dataset may advertise a default URL, otherwise a missing ``path`` would
    # silently try to fetch a non-existent archive.
    for dataset_cls in DATASET_CLASSES:
        signature = inspect.signature(dataset_cls.__init__)
        assert signature.parameters["url"].default is None
        assert signature.parameters["md5"].default is None


def test_adaptive_maxwell_boltzmann_prior_is_seeded():
    first = AdaptiveMaxwellBoltzmannPrior(scale=[[1.0, 10.0], [0.316, 3.16]], seed=42)
    second = AdaptiveMaxwellBoltzmannPrior(scale=[[1.0, 10.0], [0.316, 3.16]], seed=42)
    kwargs = {
        "temperature": 800.0,
        "atomic_numbers": np.array([3, 8], dtype=np.int64),
        "masses": np.array([6.94, 15.999], dtype=np.float64),
        "scale_Li_index": 1,
        "scale_frame_index": 0,
        "shape": (2, 3),
    }
    np.testing.assert_array_equal(first.sample(**kwargs), second.sample(**kwargs))


def test_maxwell_boltzmann_prior_statistics():
    temperature = 800.0
    masses = np.array([6.94, 15.999], dtype=np.float64)
    prior = MaxwellBoltzmannPrior(scale=0.1, seed=0)
    samples = np.stack(
        [
            prior.sample(
                temperature=temperature,
                masses=masses,
                shape=(2, 3),
                rng=np.random.default_rng(seed),
            )
            for seed in range(400)
        ]
    )
    expected_sigma = 0.1 * np.sqrt(units.kB * temperature / masses)
    np.testing.assert_allclose(samples.std(axis=(0, 2)), expected_sigma, rtol=0.1)
    assert abs(float(samples.mean())) < 1e-3


def test_prior_scales_differ_between_datasets(mini_dataset_path):
    propagator = LiFlowDataset(path=mini_dataset_path, split="val", seed=0)
    corrector = NoisedFrameDataset(path=mini_dataset_path, split="val", seed=0)
    assert isinstance(propagator.prior, AdaptiveMaxwellBoltzmannPrior)
    assert isinstance(corrector.prior, MaxwellBoltzmannPrior)
    assert corrector.prior.scale == pytest.approx(0.1)
    assert corrector.noise.scale == pytest.approx(0.25)


@pytest.mark.parametrize("dataset_cls", DATASET_CLASSES)
@pytest.mark.parametrize("num_workers", [0, 2])
def test_build_dataloader_transports_collated_graphs(
    mini_dataset_path, dataset_cls, num_workers
):
    """``build_dataloader`` must yield real batches for both loader modes.

    Paddle's data loader flattens each collated batch into dense tensors, which
    silently drops opaque ``Data`` / ``Batch`` containers when they are not
    exposed as dictionaries.  This is a regression guard for that transport.
    """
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
    loader = build_dataloader(cfg)
    batches = list(loader)
    assert len(batches) == 2
    first = batches[0]
    assert isinstance(first, dict)
    for key in ("start_positions", "end_positions", "prior", "velocity", "batch"):
        assert key in first
    assert int(first["batch"].max()) == 1


def test_build_dataloader_keeps_default_collator_for_other_datasets(tmp_path):
    """``LiFlowCollator`` must not be installed for unrelated datasets."""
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
    loader = build_dataloader(cfg)
    assert not isinstance(loader.collate_fn, LiFlowCollator)

    batches = list(loader)
    assert len(batches) == 1
    batch = batches[0]
    # Upstream behaviour for a non-LiFlow dataset: Paddle's transport already
    # hands back a field mapping, and its content is untouched by this PR.
    assert isinstance(batch, dict)
    for key in ("graph", "energy", "id"):
        assert key in batch
    assert len(batch["id"]) == 2


# ---------------------------------------------------------------------------
# Model forward / predict contract
# ---------------------------------------------------------------------------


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
    velocity = end - (start + prior)
    return {
        "start_positions": start,
        "end_positions": end,
        "prior": prior,
        "velocity": velocity,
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


def test_liflow_forward_contract(model, training_batch):
    output = model(training_batch)
    assert set(output) == {"loss_dict", "pred_dict"}
    assert set(output["loss_dict"]) == {"velocity", "loss"}
    assert set(output["pred_dict"]) == {"velocity"}
    assert output["loss_dict"]["loss"].ndim == 0
    output["loss_dict"]["loss"].backward()


def test_liflow_loss_matches_reference_formula(model, training_batch):
    output = model(training_batch)
    pred = output["pred_dict"]["velocity"]
    label = training_batch["velocity"]
    expected = paddle.mean(paddle.sum((pred - label) ** 2, axis=-1))
    np.testing.assert_allclose(
        output["loss_dict"]["loss"].numpy(),
        expected.numpy(),
        rtol=1e-6,
        atol=1e-7,
    )


def test_predict_does_not_require_future_endpoint(model, inference_batch):
    assert "end_positions" not in inference_batch
    prediction = model.predict(inference_batch)
    assert set(prediction) == {"velocity"}
    assert prediction["velocity"].shape == [N_ATOMS, 3]


# ---------------------------------------------------------------------------
# Integrator predictor and evaluation helpers
# ---------------------------------------------------------------------------


class _ZeroVelocityModel(paddle.nn.Layer):
    """A deterministic LiFlow-compatible ``predict`` returning zero velocity."""

    def __init__(self):
        super().__init__()

    @paddle.no_grad()
    def predict(self, batch_data):
        num_atoms = batch_data["flow_positions"].shape[0]
        return {"velocity": paddle.zeros([num_atoms, 3], dtype="float32")}


def make_predictor_with_deterministic_models(cutoff=5.0) -> IntegratorPredictor:
    # ``element_index`` is the training-time ``Z -> embedding`` table.
    element_index = np.zeros(100, dtype=np.int64)
    element_index[[1, 3, 6, 8]] = [0, 1, 2, 3]
    return IntegratorPredictor(
        propagator_model=_ZeroVelocityModel(),
        corrector_model=_ZeroVelocityModel(),
        cutoff=cutoff,
        periodic=True,
        element_index=element_index,
    )


@pytest.fixture()
def initial_sample():
    rng = np.random.default_rng(0)
    num_atoms = 4
    return {
        "positions": rng.normal(size=(num_atoms, 3)).astype(np.float32),
        "atomic_numbers": np.array([3, 8, 3, 8], dtype=np.int64),
        "lattice": np.eye(3, dtype=np.float32) * 10.0,
        "temperature": 800.0,
    }


@pytest.fixture()
def trajectory_fixture():
    rng = np.random.default_rng(0)
    return rng.normal(size=(8, 4, 3))


@pytest.fixture()
def lattice_fixture():
    return np.eye(3) * 10.0


def test_predictor_generates_trajectory_without_future_positions(initial_sample):
    predictor = make_predictor_with_deterministic_models()
    trajectory = predictor.run(**initial_sample, steps=3, flow_steps=2, seed=42)
    assert trajectory.shape == (4, initial_sample["positions"].shape[0], 3)
    assert trajectory.dtype == np.float32


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_solver_is_finite(solver, initial_sample):
    trajectory = make_predictor_with_deterministic_models().run(
        **initial_sample, steps=2, flow_steps=3, solver=solver, seed=42
    )
    assert np.isfinite(trajectory).all()


def test_predictor_api_has_no_future_argument():
    assert "end_positions" not in inspect.signature(IntegratorPredictor.run).parameters


def test_predictor_rejects_unknown_solver(initial_sample):
    predictor = make_predictor_with_deterministic_models()
    with pytest.raises(ValueError, match="solver"):
        predictor.run(**initial_sample, steps=1, flow_steps=2, solver="midpoint")


def test_predictor_centroid_is_preserved(initial_sample):
    predictor = make_predictor_with_deterministic_models()
    trajectory = predictor.run(**initial_sample, steps=2, flow_steps=2, seed=42)
    from ase import data as ase_data

    masses = ase_data.atomic_masses[initial_sample["atomic_numbers"]].astype(np.float64)
    # ``fix_com`` removes the COM *displacement* of each step, so the absolute
    # COM of the initial frame is preserved (the reference implementation does
    # not re-centre structures at the origin).
    reference = (initial_sample["positions"].astype(np.float64) * masses[:, None]).sum(
        axis=0
    ) / masses.sum()
    for frame in trajectory:
        centroid = (frame.astype(np.float64) * masses[:, None]).sum(
            axis=0
        ) / masses.sum()
        assert np.allclose(centroid, reference, atol=1e-3)


def test_predictor_requires_both_local_paths():
    with pytest.raises(ValueError, match="propagator"):
        IntegratorPredictor(
            propagator_config="propagator.yaml", propagator_checkpoint=None
        )


def test_msd_known_translation():
    trajectory = np.array([[[0.0, 0.0, 0.0]], [[1.0, 2.0, 2.0]]])
    assert IntegratorPredictor.calculate_msd(trajectory) == pytest.approx(9.0)


def test_rdf_output_shape(trajectory_fixture, lattice_fixture):
    distance, rdf = IntegratorPredictor.calculate_average_rdf(
        trajectory_fixture, lattice_fixture, rmax=5.0, nbins=50
    )
    assert distance.shape == (50,)
    assert rdf.shape == (50,)
    assert np.isfinite(rdf).all()


def test_msd_respects_atom_mask():
    traj = np.zeros((2, 3, 3))
    traj[1, 0] = [1.0, 0.0, 0.0]  # only atom 0 moves by 1
    assert IntegratorPredictor.calculate_msd(
        traj, np.array([True, False, False])
    ) == pytest.approx(1.0)
    assert IntegratorPredictor.calculate_msd(
        traj, np.array([False, True, False])
    ) == pytest.approx(0.0)


def test_evaluate_trajectory_matches_reference():
    atomic_numbers = np.array([3, 8, 3, 8])
    lattice = np.eye(3) * 10.0
    rng = np.random.default_rng(0)
    # the reference convention uses traj_ref = positions_ref[500::100], so the
    # reference must span more than 500 frames.
    reference = np.stack([rng.normal(scale=0.1, size=(4, 3)) for _ in range(600)])
    prediction = reference[:30] + 1e-4
    n_frames = prediction.shape[0]
    metrics = IntegratorPredictor.evaluate_trajectory(
        prediction, reference, atomic_numbers, lattice
    )
    assert set(metrics) == {
        "msd_Li",
        "msd_Li_ref",
        "msd_frame",
        "msd_frame_ref",
        "rdf_mae",
        "final_step",
    }
    assert metrics["final_step"] == n_frames - 1
    assert np.isfinite(metrics["rdf_mae"])


# ---------------------------------------------------------------------------
# ``predict.py`` entrypoint
# ---------------------------------------------------------------------------


def _load_predict_module():
    path = REPO_ROOT / "molecular_dynamics_integrator" / "predict.py"
    spec = importlib.util.spec_from_file_location("liflow_predict_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tiny_checkpoint(directory: Path) -> Path:
    model = LiFlow(**TINY_INIT_PARAMS)
    checkpoint = directory / "best.pdparams"
    paddle.save(model.state_dict(), str(checkpoint))

    config = {
        "Model": {
            "__class_name__": "LiFlow",
            "__init_params__": TINY_INIT_PARAMS,
        },
        "Predict": {
            "propagator_model": None,
            "propagator_config": str(directory / "model.yaml"),
            "propagator_checkpoint": str(checkpoint),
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


def test_predict_entrypoint_writes_trajectory_with_local_checkpoint(tmp_path):
    config = _write_tiny_checkpoint(tmp_path)
    output_dir = tmp_path / "output"
    result = _run_predict(config, output_dir)
    assert result.returncode == 0, result.stdout + result.stderr

    trajectory = np.load(output_dir / "trajectory.npy")
    assert trajectory.shape == (3, 4, 3)
    assert trajectory.dtype == np.float32
    assert np.isfinite(trajectory).all()

    import json

    metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert metadata["steps"] == 2
    assert metadata["flow_steps"] == 2
    assert metadata["solver"] == "euler"
    assert metadata["trajectory_shape"] == [3, 4, 3]

    with open(output_dir / "trajectory.xyz") as handle:
        frame_counts = [int(line.strip()) for line in handle if line.strip().isdigit()]
    assert frame_counts == [4, 4, 4]


def test_build_side_resolves_registry_name(monkeypatch):
    module = _load_predict_module()
    monkeypatch.setattr(module, "_build_registered", lambda name: ("registered", name))
    assert module._build_side(
        {"propagator_model": "liflow_universal"}, "propagator"
    ) == (
        "registered",
        "liflow_universal",
    )


def test_build_side_returns_none_for_disabled_side():
    module = _load_predict_module()
    assert module._build_side({}, "corrector") is None


def test_build_side_rejects_two_sources():
    module = _load_predict_module()
    with pytest.raises(ValueError, match="mutually exclusive"):
        module._build_side(
            {"propagator_model": "liflow_universal", "propagator_checkpoint": "x"},
            "propagator",
        )


# ---------------------------------------------------------------------------
# Released model package and registry
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def offline_package(tmp_path_factory) -> Path:
    """Build a checkpoint package locally, using the released file layout."""
    config = OmegaConf.to_container(
        OmegaConf.load(PROPAGATOR_CONFIG)["Model"], resolve=True
    )
    package = tmp_path_factory.mktemp("liflow_package")
    (package / "checkpoints").mkdir()

    model = build_model(config)
    paddle.save(model.state_dict(), str(package / "checkpoints" / "best.pdparams"))
    OmegaConf.save({"Model": config}, package / f"{MODEL_NAME}.yaml")
    return package


@pytest.fixture
def local_package(monkeypatch, offline_package: Path) -> Path:
    monkeypatch.setattr(
        models_mod.download,
        "get_weights_path_from_url",
        lambda _: str(offline_package),
    )
    return offline_package


def test_liflow_package_contract(local_package: Path):
    model, config = build_model_from_name(MODEL_NAME)
    assert type(model).__name__ == "LiFlow"
    assert config["Model"]["__class_name__"] == "LiFlow"
    state = paddle.load(str(local_package / "checkpoints" / "best.pdparams"))
    assert set(model.state_dict()) == set(state)
    for name, expected in model.state_dict().items():
        assert tuple(state[name].shape) == tuple(expected.shape)


def test_liflow_package_arch_matches_config(local_package: Path):
    model, config = build_model_from_name(MODEL_NAME)
    params = config["Model"]["__init_params__"]
    assert model.num_features == params["num_features"]
    assert model.num_layers == params["num_layers"]
    assert model.atom_embedding.weight.shape[0] == params["num_elements"]


def test_liflow_registry_url_is_consistent():
    url = models_mod.MODEL_REGISTRY[MODEL_NAME]
    assert url.startswith("https://paddle-org.bj.bcebos.com/paddlematerials/")
    assert url.endswith(f"/{MODEL_NAME}.zip")
    assert "liflow_universal_propagator" not in models_mod.MODEL_REGISTRY
    assert "liflow_universal_corrector" not in models_mod.MODEL_REGISTRY


def test_liflow_offline_install_with_isolated_home(
    tmp_path, monkeypatch, offline_package: Path
):
    """Isolated ``$HOME``, no network: registry + download + package load."""
    home = tmp_path / "home"
    weights = home / ".paddlemat" / "weights"
    weights.mkdir(parents=True)
    with zipfile.ZipFile(weights / f"{MODEL_NAME}.zip", "w") as archive:
        archive.writestr(
            f"{MODEL_NAME}/{MODEL_NAME}.yaml",
            (offline_package / f"{MODEL_NAME}.yaml").read_bytes(),
        )
        archive.writestr(
            f"{MODEL_NAME}/checkpoints/best.pdparams",
            (offline_package / "checkpoints" / "best.pdparams").read_bytes(),
        )

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted by an offline test")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(download_mod, "WEIGHTS_HOME", str(weights))
    monkeypatch.setattr(download_mod.requests, "get", no_network)

    model, _ = build_model_from_name(MODEL_NAME)

    assert type(model).__name__ == "LiFlow"
    # The package resolver finds the standard nested checkpoint path.
    found = sorted(weights.rglob("best.pdparams"))
    assert len(found) == 1
    assert found[0].parent.name == "checkpoints"
    assert found[0].parent.parent.name == MODEL_NAME


@pytest.mark.skipif(
    not NETWORK_TESTS,
    reason="set LIFLOW_NETWORK_TESTS=1 to download the published package",
)
def test_published_package_downloads_and_loads():
    model, config = build_model_from_name(MODEL_NAME)
    params = config["Model"]["__init_params__"]
    assert len(model.state_dict()) == 45
    assert params["num_elements"] == 77
    assert params["num_layers"] == 3


@pytest.mark.skipif(
    not os.environ.get("LIFLOW_PACKAGE_DIR"),
    reason="set LIFLOW_PACKAGE_DIR to an extracted package to test it offline",
)
def test_provided_package_dir_loads(monkeypatch):
    package = Path(os.environ["LIFLOW_PACKAGE_DIR"])
    if not package.exists():
        pytest.fail(f"LIFLOW_PACKAGE_DIR does not exist: {package}")
    monkeypatch.setattr(
        models_mod.download, "get_weights_path_from_url", lambda _: str(package)
    )
    model, _ = build_model_from_name(MODEL_NAME)
    assert len(model.state_dict()) == 45


# ---------------------------------------------------------------------------
# Shared runtime boundary
# ---------------------------------------------------------------------------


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
    """Compile the boundary by running the eager callable it wraps."""

    def fake_compile(function, **kwargs):
        del kwargs
        return function

    monkeypatch.setattr(cinn_module, "compile_cinn", fake_compile)
    monkeypatch.setattr(
        LiFlow, "validate_execution_backend", lambda self, **kwargs: None
    )


def test_liflow_uses_single_forward_boundary(monkeypatch, inference_batch):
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
    assert set(prediction) == {"velocity"}
    assert prediction["velocity"].shape == [N_ATOMS, 3]
    assert model.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }


def test_runtime_cache_compiled_once_per_mode(monkeypatch, inference_batch):
    patch_cinn_compile(monkeypatch)
    model = _make_runtime_model(execution_backend="cinn")
    model.eval()

    model.predict(inference_batch)
    first = model._runtime_cache[("cinn", "eval", "forward")]
    model.predict(inference_batch)

    assert model._runtime_cache[("cinn", "eval", "forward")] is first


def test_state_dict_keys_unchanged_by_backend():
    assert (
        _make_runtime_model(execution_backend="cinn").state_dict().keys()
        == _make_runtime_model(execution_backend="eager").state_dict().keys()
    )


def test_config_propagates_to_trainer(monkeypatch, tmp_path):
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


def test_config_propagates_to_integrator_predictor(monkeypatch):
    patch_cinn_compile(monkeypatch)
    propagator = _make_runtime_model(execution_backend="cinn")
    corrector = _make_runtime_model(execution_backend="cinn")

    predictor = IntegratorPredictor(
        propagator_model=propagator,
        corrector_model=corrector,
        cutoff=5.0,
        periodic=True,
    )

    assert predictor.propagator.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }
    assert predictor.corrector.get_runtime_options("cinn") == {
        "full_graph": False,
        "dynamic_shape": True,
    }
