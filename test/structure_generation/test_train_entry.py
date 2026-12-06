# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the structure generation training entry script."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import ppmat.datasets
import ppmat.models
import ppmat.trainer.base_trainer
import ppmat.utils.download
from ppmat.vocab import VOCAB_MD5_REGISTRY
from ppmat.vocab import VOCAB_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = REPO_ROOT / "structure_generation" / "train.py"

VOCAB_JSON = {
    "element": {
        "type": "element",
        "tokens": [
            {"value": "Si", "atomic_number": 14},
            {"value": "O", "atomic_number": 8},
        ],
    }
}


class _Recorder:
    """Base class of call recorders installed in place of the suite builders."""

    def __init__(self):
        self.calls = []

    @property
    def last(self):
        return self.calls[-1]


class BuildModelRecorder(_Recorder):
    def __call__(self, cfg, vocab=None, **kwargs):
        self.calls.append((cfg, vocab, kwargs))
        return "model"


class BuildDataloaderRecorder(_Recorder):
    def __call__(self, cfg, vocab=None):
        self.calls.append((cfg, vocab))
        return f"loader-{len(self.calls)}"


class TrainerRecorder(_Recorder):
    instances = []

    def __init__(self, trainer_cfg, model, **kwargs):
        super().__init__()
        type(self).instances.append(self)
        self.model = model
        self.kwargs = kwargs
        self.train_calls = 0
        self.eval_loaders = []

    def train(self):
        self.train_calls += 1

    def eval(self, loader):
        self.eval_loaders.append(loader)
        return None, None, None


@pytest.fixture
def recorders(monkeypatch):
    """Replace builders used by the entry with call recorders."""

    build_model = BuildModelRecorder()
    build_dataloader = BuildDataloaderRecorder()
    TrainerRecorder.instances = []
    monkeypatch.setattr(ppmat.models, "build_model", build_model)
    monkeypatch.setattr(ppmat.datasets, "build_dataloader", build_dataloader)
    monkeypatch.setattr(ppmat.trainer.base_trainer, "BaseTrainer", TrainerRecorder)
    yield build_model, build_dataloader, TrainerRecorder


def write_config(tmp_path, with_vocabulary):
    """Write a training config covering train, val and test loaders."""

    config = OmegaConf.create(
        {
            "Global": {"do_train": True, "do_eval": True, "do_test": True},
            "Trainer": {"output_dir": str(tmp_path / "output")},
            "Model": {
                "__class_name__": "FakeModel",
                "__init_params__": {"hidden_dim": 4},
            },
            "Dataset": {
                "train": {"dataset": {"name": "train"}},
                "val": {"dataset": {"name": "val"}},
                "test": {"dataset": {"name": "test"}},
            },
        }
    )
    if with_vocabulary:
        config["Vocabulary"] = "test_train_entry_vocab"
    path = tmp_path / "train.yaml"
    OmegaConf.save(config, path)
    return path


def install_local_vocab(monkeypatch, tmp_path):
    """Register a vocabulary name backed by a local JSON file."""

    name = "test_train_entry_vocab"
    json_path = tmp_path / "vocab.json"
    json_path.write_text(json.dumps(VOCAB_JSON), encoding="utf-8")
    monkeypatch.setitem(VOCAB_REGISTRY, name, "http://localhost/vocab.json")
    monkeypatch.setitem(VOCAB_MD5_REGISTRY, name, None)
    monkeypatch.setattr(
        ppmat.utils.download,
        "get_datasets_path_from_url",
        lambda url, md5sum=None: str(json_path),
    )
    return json_path


def run_entry(config_path):
    """Run the real entry script once."""

    argv = sys.argv
    sys.argv = [str(TRAIN_SCRIPT), "-c", str(config_path)]
    sys.path.insert(0, str(REPO_ROOT))
    try:
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
    finally:
        sys.path.remove(str(REPO_ROOT))
        sys.argv = argv


def test_entry_without_vocabulary_passes_nothing(tmp_path, recorders):
    build_model, build_dataloader, trainer_cls = recorders
    run_entry(write_config(tmp_path, with_vocabulary=False))

    cfg, vocab, kwargs = build_model.last
    assert cfg["__class_name__"] == "FakeModel"
    assert cfg["__init_params__"] == {"hidden_dim": 4}
    assert vocab is None
    assert kwargs == {}

    assert [call[1] for call in build_dataloader.calls] == [None, None, None]
    assert [call[0]["dataset"]["name"] for call in build_dataloader.calls] == [
        "train",
        "val",
        "test",
    ]

    (trainer,) = trainer_cls.instances
    assert trainer.model == "model"
    assert trainer.kwargs["train_dataloader"] == "loader-1"
    assert trainer.kwargs["val_dataloader"] == "loader-2"
    assert trainer.kwargs["optimizer"] is None
    assert trainer.kwargs["compute_metric_func_dict"] is None
    assert trainer.train_calls == 1
    assert trainer.eval_loaders == ["loader-2", "loader-3"]


def test_entry_with_vocabulary_passes_vocab(tmp_path, recorders, monkeypatch):
    build_model, build_dataloader, trainer_cls = recorders
    install_local_vocab(monkeypatch, tmp_path)
    run_entry(write_config(tmp_path, with_vocabulary=True))

    _, vocab, _ = build_model.last
    assert vocab["element"]["tokens"] == ["Si", "O"]
    assert vocab["element"]["token_to_id"] == {"Si": 0, "O": 1}
    assert vocab["element"]["atomic_number_to_id"] == {14: 0, 8: 1}

    assert len(build_dataloader.calls) == 3
    for _, loader_vocab in build_dataloader.calls:
        assert loader_vocab is vocab

    (trainer,) = trainer_cls.instances
    assert trainer.model == "model"
