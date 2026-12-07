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

"""Trainer and sampling workflow contract for CrystaLLM with a CINN boundary.

The CPU tests drive the public backend hooks with an eager stand-in for the
compiler. The GPU tests compare the compiled boundary with the eager model
and run only with ``PPMAT_RUN_CINN_WORKFLOW_TESTS=1``.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import paddle
import pytest
from cinn_workflow_harness import assert_state_dict_close
from cinn_workflow_harness import gpu_cinn_or_skip
from cinn_workflow_harness import patch_cinn_runtime
from cinn_workflow_harness import requires_gpu_cinn
from cinn_workflow_harness import trainer_config
from omegaconf import OmegaConf

from ppmat.models.crystallm.crystallm import CrystaLLM
from ppmat.models.crystallm.tokenizer import ATOMS
from ppmat.models.crystallm.tokenizer import DIGITS
from ppmat.models.crystallm.tokenizer import EXTENDED_KEYWORDS
from ppmat.models.crystallm.tokenizer import KEYWORDS
from ppmat.models.crystallm.tokenizer import SYMBOLS
from ppmat.models.crystallm.tokenizer import UNK_TOKEN
from ppmat.trainer.base_trainer import BaseTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_CONFIG = (
    REPO_ROOT
    / "structure_generation"
    / "configs"
    / "crystallm"
    / "crystallm_perov_5_small.yaml"
)
FULL_GRAPH = {"cinn": {"full_graph": True}}
SAMPLE_BATCH = {"prompt": ["data_Si1"], "id": ["a"]}

TOKENS = (
    list(ATOMS)
    + list(DIGITS)
    + list(KEYWORDS)
    + list(EXTENDED_KEYWORDS)
    + list(SYMBOLS)
    + ["Pm", "P1"]
    + [UNK_TOKEN]
)
SMALL = {
    "vocab_size": len(TOKENS),
    "block_size": 16,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 8,
    "dropout": 0.0,
    "bias": True,
}


def _small_model(**kwargs) -> CrystaLLM:
    with paddle.utils.unique_name.guard():
        paddle.seed(2026)
        return CrystaLLM(**SMALL, **kwargs)


def _release_params() -> dict:
    """Model arguments of the release config, with attention dropout off."""
    config = OmegaConf.to_container(OmegaConf.load(RELEASE_CONFIG), resolve=True)
    params = dict(config["Model"]["__init_params__"])
    params["dropout"] = 0.0
    return params


def _initial_state(params: dict) -> dict:
    """Parameters of one seeded model, shared by every backend under test."""
    with paddle.utils.unique_name.guard():
        paddle.seed(2026)
        model = CrystaLLM(**params)
        state = {key: value.clone() for key, value in model.state_dict().items()}
    return state


def _model(backend: str, state: dict, params: dict) -> CrystaLLM:
    with paddle.utils.unique_name.guard():
        model = CrystaLLM(
            **params,
            execution_backend=backend,
            runtime_options=FULL_GRAPH if backend == "cinn" else None,
        )
    model.set_state_dict(state)
    model.eval()
    return model


def _adamw(model: CrystaLLM) -> paddle.optimizer.AdamW:
    # A weight whose gradient sits at the fp32 noise floor (about 1e-8)
    # takes the Adam step ``learning_rate * g / (|g| + k * epsilon)``. With
    # the default ``epsilon`` that step is rounding noise; ``epsilon`` above
    # the noise floor keeps it negligible against the 2e-5 tolerance.
    return paddle.optimizer.AdamW(
        learning_rate=1e-3, epsilon=1e-6, parameters=model.parameters()
    )


def _windows(count: int, vocab_size: int, block_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab_size, size=(count, block_size)).astype("int64")


def _loader(ids: np.ndarray, batch_size: int) -> paddle.io.DataLoader:
    samples = [{"input_ids": ids[i], "labels": ids[i]} for i in range(len(ids))]
    return paddle.io.DataLoader(
        samples, batch_size=batch_size, shuffle=False, return_list=True
    )


def test_runtime_boundary_keeps_eager_results_and_parameter_keys(monkeypatch):
    calls = []

    def run_runtime(self, name, function, *args, **kwargs):
        calls.append((name, kwargs.get("last_only", False)))
        return function(*args, **kwargs)

    monkeypatch.setattr(CrystaLLM, "_run_runtime", run_runtime)
    model = _small_model(vocab=TOKENS, runtime_options=FULL_GRAPH)
    ids = paddle.to_tensor(
        _windows(2, SMALL["vocab_size"], SMALL["block_size"], seed=2026)
    )
    keys = list(model.state_dict())
    reference = model._runtime_forward.__wrapped__(model, ids).numpy()

    model.set_execution_backend("cinn")

    assert list(model.state_dict()) == keys
    np.testing.assert_array_equal(model._runtime_forward(ids).numpy(), reference)
    model({"input_ids": ids, "labels": ids})
    model.sample(SAMPLE_BATCH, max_new_tokens=2, top_k=1)
    assert calls == [("forward", False)] * 2 + [("forward", True)] * 2


def test_trainer_runs_train_and_eval_with_cinn(monkeypatch, tmp_path):
    patch_cinn_runtime(monkeypatch, CrystaLLM)
    model = _small_model()
    losses = {"train": [], "eval": []}
    forward = model.forward

    def recording_forward(batch):
        result = forward(batch)
        stage = "train" if model.training else "eval"
        losses[stage].append(float(result["loss_dict"]["loss"]))
        return result

    monkeypatch.setattr(model, "forward", recording_forward)
    ids = _windows(4, SMALL["vocab_size"], SMALL["block_size"], seed=2026)
    trainer = BaseTrainer(
        trainer_config(tmp_path, 1),
        model,
        train_dataloader=_loader(ids[:2], 2),
        val_dataloader=_loader(ids[2:], 2),
        optimizer=_adamw(model),
        execution_config={"backend": "cinn"},
    )

    trainer.train()

    assert model.execution_backend == "cinn"
    assert trainer.state.global_step == 1
    assert len(losses["train"]) == len(losses["eval"]) == 1
    assert all(math.isfinite(loss) for loss in losses["train"] + losses["eval"])


def test_trainer_rejects_amp_with_cinn(tmp_path):
    model = _small_model()
    config = trainer_config(tmp_path, 1)
    config["use_amp"] = True

    with pytest.raises(ValueError, match="does not support AMP"):
        BaseTrainer(
            config,
            model,
            optimizer=_adamw(model),
            execution_config={"backend": "cinn"},
        )


def test_sample_requires_full_graph_on_a_compiled_backend(monkeypatch):
    patch_cinn_runtime(monkeypatch, CrystaLLM)
    model = _small_model(vocab=TOKENS, execution_backend="cinn")

    with pytest.raises(ValueError, match="full_graph"):
        model.sample(SAMPLE_BATCH, max_new_tokens=1)

    model.set_runtime_options(FULL_GRAPH)
    result = model.sample(SAMPLE_BATCH, max_new_tokens=2, top_k=1)

    assert result["result"][0]["cif"].startswith("data_Si1")


@requires_gpu_cinn
def test_gpu_cinn_forward_matches_eager():
    gpu_cinn_or_skip()
    params = _release_params()
    state = _initial_state(params)
    eager_model = _model("eager", state, params)
    cinn_model = _model("cinn", state, params)
    ids = paddle.to_tensor(
        _windows(2, params["vocab_size"], params["block_size"], seed=2026)
    )

    with paddle.no_grad():
        eager_logits = eager_model({"input_ids": ids})["pred_dict"]["logits"]
        cinn_logits = cinn_model({"input_ids": ids})["pred_dict"]["logits"]

    np.testing.assert_allclose(
        cinn_logits.numpy(), eager_logits.numpy(), rtol=0, atol=2e-5
    )


@requires_gpu_cinn
def test_gpu_cinn_sampling_step_matches_eager():
    gpu_cinn_or_skip()
    params = _release_params()
    state = _initial_state(params)
    eager_model = _model("eager", state, params)
    cinn_model = _model("cinn", state, params)
    rng = np.random.default_rng(2026)

    for length in (7, 33, 130, 512):
        idx = paddle.to_tensor(
            rng.integers(0, params["vocab_size"], size=(1, length)).astype("int64")
        )
        with paddle.no_grad():
            eager_logits = eager_model._logits(idx, last_only=True)
            cinn_logits = cinn_model._runtime_forward(idx, last_only=True)
        np.testing.assert_allclose(
            cinn_logits.numpy(), eager_logits.numpy(), rtol=0, atol=2e-5
        )

    programs = cinn_model._runtime_cache[("cinn", "eval", "forward")].programs
    assert len(programs) == 1


@requires_gpu_cinn
def test_gpu_cinn_sample_matches_greedy_eager():
    gpu_cinn_or_skip()
    params = dict(SMALL, vocab=TOKENS)
    state = _initial_state(params)
    texts = []

    for backend in ("eager", "cinn"):
        model = _model(backend, state, params)
        texts.append(
            model.sample(SAMPLE_BATCH, max_new_tokens=4, top_k=1)["result"][0]["cif"]
        )

    assert texts[0] == texts[1]
    assert texts[0].startswith("data_Si1")


def _train_once(backend: str, state: dict, ids: np.ndarray, output_dir) -> tuple:
    """Train one epoch with ``backend``; return weights and optimizer state on
    the CPU after releasing the model."""
    with paddle.utils.unique_name.guard():
        model = CrystaLLM(**_release_params(), execution_backend=backend)
        model.set_state_dict(state)
        optimizer = _adamw(model)
        trainer = BaseTrainer(
            trainer_config(output_dir, 1),
            model,
            train_dataloader=_loader(ids, 16),
            optimizer=optimizer,
            execution_config={
                "backend": backend,
                "__init_params__": {"full_graph": True},
            },
        )
        trainer.train()
        steps = trainer.state.global_step
        weights = {key: value.cpu() for key, value in model.state_dict().items()}
        optimizer_state = {
            key: value.cpu() for key, value in optimizer.state_dict().items()
        }

    del trainer, model, optimizer
    gc.collect()
    paddle.device.cuda.empty_cache()

    assert steps == 5
    return weights, optimizer_state


@requires_gpu_cinn
def test_gpu_cinn_training_matches_eager(tmp_path):
    gpu_cinn_or_skip()
    params = _release_params()
    state = _initial_state(params)
    ids = _windows(5 * 16, params["vocab_size"], params["block_size"], seed=2026)
    runs = {
        backend: _train_once(backend, state, ids, tmp_path / backend)
        for backend in ("eager", "cinn")
    }

    weights, optimizer_state = runs["cinn"]
    assert_state_dict_close(weights, runs["eager"][0], atol=2e-5)
    assert_state_dict_close(optimizer_state, runs["eager"][1], atol=2e-5)
