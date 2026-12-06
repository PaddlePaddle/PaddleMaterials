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

"""The CrystaLLM training configuration builds the model, the dataloaders
and the optimizer it specifies.

Expected values: the module tree of the GPT model, the learning rate
schedule and the decay groups of the optimizer.
"""

import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

import ppmat.vocab
from ppmat.datasets import build_dataloader
from ppmat.models import MODEL_REGISTRY
from ppmat.models import CrystaLLM
from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.optimizer import build_optimizer
from ppmat.utils import download
from ppmat.vocab import build_vocab

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT
    / "structure_generation"
    / "configs"
    / "crystallm"
    / "crystallm_perov_5_small.yaml"
)
MODEL_NAME = "crystallm_perov_5_small"
DATA_TOKEN_ID = 124

# The learning rate schedule in updates, as the yaml specifies it in epochs.
WARMUP_UPDATES = 100
TOTAL_UPDATES = 1750
MAX_LR = 1e-3
MIN_LR = 1e-4


def reference_lr(update: int) -> float:
    """The learning rate of one update: linear warmup, then cosine decay."""

    if update < WARMUP_UPDATES:
        return MAX_LR * update / WARMUP_UPDATES
    if update > TOTAL_UPDATES:
        return MIN_LR
    decay_ratio = (update - WARMUP_UPDATES) / (TOTAL_UPDATES - WARMUP_UPDATES)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


def load_config():
    return OmegaConf.to_container(OmegaConf.load(CONFIG_PATH), resolve=True)


@pytest.fixture
def local_assets(tmp_path, monkeypatch):
    """Point the vocabulary and the token streams at files of ``tmp_path``."""

    rng = np.random.default_rng(0)
    # Short CIFs so that plenty of starts survive the window filter.
    tokens = rng.integers(0, 371, size=4096, dtype=np.uint16)
    tokens[::16] = DATA_TOKEN_ID
    data_dir = tmp_path / "perov_5_tokens" / "perov_5_tokens"
    data_dir.mkdir(parents=True)
    for split in ("train", "val"):
        tokens.tofile(data_dir / f"{split}.bin")
    vocab_path = tmp_path / "crystallm_cif.json"
    tokens_list = [f"tok{i}" for i in range(371)]
    tokens_list[DATA_TOKEN_ID] = "data_"
    tokens_list[-1] = "<unk>"
    vocab_path.write_text(
        '{{"token": {{"type": "token", "num_embeddings": 371, "tokens": {}}}}}'.format(
            "[" + ", ".join(f'"{t}"' for t in tokens_list) + "]"
        ),
        encoding="utf-8",
    )

    def local_path(url, md5sum=None):
        name = url.rsplit("/", 1)[-1]
        path = tmp_path / name
        assert md5sum is not None
        # The suite extracts an archive next to itself, under a directory named
        # after the archive stem
        return str(path if name.endswith(".json") else path.with_suffix(""))

    ppmat.vocab._build_vocab_from_name.cache_clear()
    monkeypatch.setattr(download, "get_datasets_path_from_url", local_path)
    yield tmp_path
    ppmat.vocab._build_vocab_from_name.cache_clear()


def test_interpolated_block_size_is_shared():
    config = load_config()

    assert config["Model"]["__init_params__"]["block_size"] == 1024
    for split in ("train", "val"):
        dataset = config["Dataset"][split]["dataset"]["__init_params__"]
        assert dataset["block_size"] == 1024
    assert config["Vocabulary"] == "crystallm_cif"


def test_model_is_built_from_the_config(local_assets):
    config = load_config()
    model = build_model(config["Model"], vocab=build_vocab(config["Vocabulary"]))

    assert isinstance(model, CrystaLLM)
    params = config["Model"]["__init_params__"]
    expected_keys = ["transformer.wte.weight", "transformer.wpe.weight"]
    for block in range(params["n_layer"]):
        prefix = f"transformer.h.{block}"
        expected_keys += [
            f"{prefix}.ln_1.weight",
            f"{prefix}.attn.c_attn.weight",
            f"{prefix}.attn.c_proj.weight",
            f"{prefix}.ln_2.weight",
            f"{prefix}.mlp.c_fc.weight",
            f"{prefix}.mlp.c_proj.weight",
        ]
    expected_keys.append("transformer.ln_f.weight")
    assert sorted(model.state_dict()) == sorted(expected_keys)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert shapes["transformer.wte.weight"] == (371, 512)
    assert shapes["transformer.wpe.weight"] == (1024, 512)
    assert shapes["transformer.h.0.attn.c_attn.weight"] == (512, 1536)
    assert shapes["transformer.h.7.mlp.c_proj.weight"] == (2048, 512)
    # bias=False leaves no bias anywhere, so every parameter ends with "weight"
    assert all(name.endswith(".weight") for name in shapes)


def test_dataloaders_match_the_epoch_budget(local_assets):
    config = load_config()
    vocab = build_vocab(config["Vocabulary"])
    loaders = {
        split: build_dataloader(config["Dataset"][split], vocab=vocab)
        for split in ("train", "val")
    }

    # 1000 micro-batches and 200 validation batches of 32 windows
    assert len(loaders["train"]) == 1000
    assert len(loaders["val"]) == 200
    for split in ("train", "val"):
        batch = next(iter(loaders[split]))
        assert tuple(batch["input_ids"].shape) == (32, 1024)
        assert tuple(batch["labels"].shape) == (32, 1024)
    train_batch = next(iter(loaders["train"]))
    assert tuple(train_batch["input_ids"].numpy()[:, 0]) == (DATA_TOKEN_ID,) * 32


def test_learning_rate_schedule(local_assets):
    config = load_config()
    vocab = build_vocab(config["Vocabulary"])
    model = build_model(config["Model"], vocab=vocab)
    train_loader = build_dataloader(config["Dataset"]["train"], vocab=vocab)
    epochs = config["Trainer"]["max_epochs"]
    optimizer, lr_scheduler = build_optimizer(
        config["Optimizer"], [model], epochs, len(train_loader)
    )

    diffs = []
    for update in range(config["Trainer"]["max_iter"]):
        diffs.append(abs(optimizer.get_lr() - reference_lr(update)))
        # Only the schedule is of interest here, the weights stay untouched
        optimizer.step()
        lr_scheduler.step()

    assert max(diffs) == pytest.approx(0.0, abs=1e-12)


def test_only_linear_weights_decay(local_assets):
    config = load_config()
    vocab = build_vocab(config["Vocabulary"])
    model = build_model(config["Model"], vocab=vocab)
    train_loader = build_dataloader(config["Dataset"]["train"], vocab=vocab)
    optimizer, _ = build_optimizer(
        config["Optimizer"],
        [model],
        config["Trainer"]["max_epochs"],
        len(train_loader),
    )

    decay = {
        name: optimizer._apply_decay_param_fun(param.name)
        for name, param in model.named_parameters()
    }
    no_decay = {name for name, applies in decay.items() if not applies}
    # 2 embeddings, 2 layer norms in each of the 8 blocks, 1 final layer norm
    assert len(decay) == 51
    assert len(no_decay) == 19
    expected = {
        "transformer.wte.weight",
        "transformer.wpe.weight",
        "transformer.ln_f.weight",
    }
    for block in range(8):
        expected |= {
            f"transformer.h.{block}.ln_1.weight",
            f"transformer.h.{block}.ln_2.weight",
        }
    assert no_decay == expected
    # Every decayed parameter is the weight of a linear layer
    decayed = {name for name, applies in decay.items() if applies}
    assert all(".attn.c_" in name or ".mlp.c_" in name for name in decayed)


def test_registered_package_builds_the_model(local_assets, tmp_path, monkeypatch):
    assert MODEL_REGISTRY[MODEL_NAME].endswith(
        f"/structure_generation/crystallm/{MODEL_NAME}.zip"
    )
    # The package contract: archive, top-level directory and config stem are
    # the registered name, with the directory entry first in the archive.
    package_dir = tmp_path / MODEL_NAME
    (package_dir / "checkpoints").mkdir(parents=True)
    shutil.copy(CONFIG_PATH, package_dir / f"{MODEL_NAME}.yaml")
    model = build_model(load_config()["Model"])
    # A value no initialization produces, to tell loaded weights from fresh ones
    with paddle.no_grad():
        model.transformer.wpe.weight.set_value(
            paddle.full(model.transformer.wpe.weight.shape, 0.25)
        )
    weights_path = package_dir / "checkpoints" / "best.pdparams"
    paddle.save(model.state_dict(), str(weights_path))
    archive_path = tmp_path / "weights" / f"{MODEL_NAME}.zip"
    archive_path.parent.mkdir()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{MODEL_NAME}/", "")
        archive.write(
            package_dir / f"{MODEL_NAME}.yaml", f"{MODEL_NAME}/{MODEL_NAME}.yaml"
        )
        archive.write(weights_path, f"{MODEL_NAME}/checkpoints/{weights_path.name}")

    def local_weights(url, md5sum=None):
        assert url == MODEL_REGISTRY[MODEL_NAME]
        return download._uncompress_file_zip(str(archive_path))

    monkeypatch.setattr(download, "get_weights_path_from_url", local_weights)
    model, config = build_model_from_name(MODEL_NAME)

    assert isinstance(model, CrystaLLM)
    assert config["Vocabulary"] == "crystallm_cif"
    np.testing.assert_array_equal(
        model.transformer.wpe.weight.numpy(),
        np.full((1024, 512), 0.25, dtype=np.float32),
    )
