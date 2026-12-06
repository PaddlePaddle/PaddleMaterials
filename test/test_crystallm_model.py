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

"""Tests for the CrystaLLM model contract."""

import math

import numpy as np
import paddle
import pytest

import ppmat
import ppmat.models
from ppmat.models.crystallm.crystallm import CrystaLLM
from ppmat.models.crystallm.tokenizer import ATOMS
from ppmat.models.crystallm.tokenizer import DIGITS
from ppmat.models.crystallm.tokenizer import EXTENDED_KEYWORDS
from ppmat.models.crystallm.tokenizer import KEYWORDS
from ppmat.models.crystallm.tokenizer import SYMBOLS
from ppmat.models.crystallm.tokenizer import UNK_TOKEN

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

# Written by hand from the module tree:
# transformer.{wte, wpe, h.<i>.{attn, mlp, ln_1, ln_2}, ln_f}.
EXPECTED_KEYS = [
    "transformer.wte.weight",
    "transformer.wpe.weight",
]
for _i in range(2):
    EXPECTED_KEYS += [
        f"transformer.h.{_i}.attn.c_attn.weight",
        f"transformer.h.{_i}.attn.c_attn.bias",
        f"transformer.h.{_i}.attn.c_proj.weight",
        f"transformer.h.{_i}.attn.c_proj.bias",
        f"transformer.h.{_i}.ln_1.weight",
        f"transformer.h.{_i}.ln_1.bias",
        f"transformer.h.{_i}.ln_2.weight",
        f"transformer.h.{_i}.ln_2.bias",
        f"transformer.h.{_i}.mlp.c_fc.weight",
        f"transformer.h.{_i}.mlp.c_fc.bias",
        f"transformer.h.{_i}.mlp.c_proj.weight",
        f"transformer.h.{_i}.mlp.c_proj.bias",
    ]
EXPECTED_KEYS += ["transformer.ln_f.weight", "transformer.ln_f.bias"]


def make_model(**overrides):
    config = dict(SMALL)
    config.update(overrides)
    return CrystaLLM(**config)


def make_batch(seed=0):
    rng = np.random.default_rng(seed)
    input_ids = rng.integers(0, SMALL["vocab_size"], size=(2, 12))
    labels = input_ids.copy()
    labels[0, 3] = -1
    return {"input_ids": input_ids, "labels": labels}


def test_exported_from_models_package():
    assert "CrystaLLM" in ppmat.models.__all__
    assert ppmat.models.CrystaLLM is CrystaLLM


def test_state_dict_keys_match_reference():
    model = make_model()
    assert sorted(model.state_dict().keys()) == sorted(EXPECTED_KEYS)


def test_forward_returns_loss_and_logits():
    model = make_model()
    result = model(make_batch())

    assert set(result) == {"loss_dict", "pred_dict"}
    loss = result["loss_dict"]["loss"]
    logits = result["pred_dict"]["logits"]
    assert logits.shape == [2, 12, SMALL["vocab_size"]]
    assert loss.shape == []
    assert math.isfinite(loss.item())

    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(grad is not None for grad in grads)
    assert sum(float(paddle.sum(paddle.abs(grad))) for grad in grads) > 0


def test_forward_accepts_tensors_and_numpy():
    model = make_model()
    batch = make_batch()
    from_numpy = model(batch)["pred_dict"]["logits"]
    batch = {
        "input_ids": paddle.to_tensor(batch["input_ids"]),
        "labels": paddle.to_tensor(batch["labels"]),
    }
    from_tensor = model(batch)["pred_dict"]["logits"]
    np.testing.assert_array_equal(from_numpy.numpy(), from_tensor.numpy())


def test_forward_loss_ignores_minus_one_labels():
    model = make_model()
    batch = make_batch()
    masked = float(model(batch)["loss_dict"]["loss"])
    batch["labels"][0, 3] = batch["input_ids"][0, 3]
    replaced = float(model(batch)["loss_dict"]["loss"])
    assert masked != replaced


def test_forward_without_labels_has_no_loss():
    result = make_model()({"input_ids": make_batch()["input_ids"]})
    assert result["loss_dict"] == {}
    assert result["pred_dict"]["logits"].shape[:2] == [2, 12]


def test_forward_rejects_invalid_batch():
    model = make_model()
    with pytest.raises(ValueError):
        model({"input_ids": np.zeros((2, 17), dtype="int64"), "labels": None})
    with pytest.raises(ValueError):
        model({"input_ids": np.zeros(12, dtype="int64")})


def test_attention_dropout_follows_config_in_eval_mode():
    """``dropout_p`` is passed to scaled_dot_product_attention directly, so it
    stays active in eval mode."""
    model = make_model(dropout=0.5)
    model.eval()
    input_ids = paddle.to_tensor(make_batch()["input_ids"])
    first = model({"input_ids": input_ids})["pred_dict"]["logits"]
    second = model({"input_ids": input_ids})["pred_dict"]["logits"]
    assert not np.array_equal(first.numpy(), second.numpy())

    zero = make_model(dropout=0.0)
    zero.eval()
    first = zero({"input_ids": input_ids})["pred_dict"]["logits"]
    second = zero({"input_ids": input_ids})["pred_dict"]["logits"]
    np.testing.assert_array_equal(first.numpy(), second.numpy())


def test_strict_state_dict_round_trip(tmp_path):
    model = make_model()
    state_dict = model.state_dict()
    path = str(tmp_path / "model.pdparams")
    paddle.save(state_dict, path)
    loaded = paddle.load(path)

    other = make_model()
    missing, unexpected = other.set_state_dict(loaded)
    assert missing == []
    assert unexpected == []
    for key, value in model.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), other.state_dict()[key].numpy())

    incomplete = {k: v for k, v in loaded.items() if k != "transformer.ln_f.weight"}
    missing, unexpected = make_model().set_state_dict(incomplete)
    assert missing == ["transformer.ln_f.weight"]
    assert unexpected == []

    extra = dict(loaded)
    extra["transformer.h.2.attn.c_attn.weight"] = loaded[
        "transformer.h.0.attn.c_attn.weight"
    ]
    missing, unexpected = make_model().set_state_dict(extra)
    assert missing == []
    assert unexpected == ["transformer.h.2.attn.c_attn.weight"]


class ScriptedModel(CrystaLLM):
    """Replaces the language-model head with a script: the next token is a
    function of the current last token."""

    def __init__(self, script, **kwargs):
        super().__init__(**kwargs)
        self.script = script

    def _logits(self, idx, last_only=False):
        del last_only
        tokenizer = self.tokenizer
        last = idx[:, -1]
        rows = []
        for token_id in last.tolist():
            nxt = self.script[tokenizer.id_to_token[token_id]]
            row = np.full((SMALL["vocab_size"],), -1e9)
            row[tokenizer.token_to_id[nxt]] = 1e9
            rows.append(row)
        return paddle.to_tensor(np.stack(rows).astype("float32"))[:, None, :]


def sample_batch():
    return {"prompt": ["data_", "data_"], "id": ["a", "b"]}


def test_sample_greedy_stops_at_two_consecutive_newlines():
    script = {"data_": "Si", "Si": "\n", "\n": "\n"}
    model = ScriptedModel(script, **SMALL, vocab=TOKENS)
    result = model.sample(sample_batch(), max_new_tokens=50, top_k=1)

    assert result == {
        "result": [
            {"id": "a", "gen": 0, "cif": "data_Si\n\n"},
            {"id": "b", "gen": 0, "cif": "data_Si\n\n"},
        ]
    }


def test_sample_truncates_at_max_new_tokens():
    script = {"data_": "Si", "Si": "Si", "\n": "Si"}
    model = ScriptedModel(script, **SMALL, vocab=TOKENS)
    result = model.sample(sample_batch(), max_new_tokens=5, top_k=1)
    assert result["result"][0]["cif"] == "data_" + "Si" * 5


def test_sample_repeats_each_prompt_num_gens_times():
    script = {"data_": "Si", "Si": "\n", "\n": "\n"}
    model = ScriptedModel(script, **SMALL, vocab=TOKENS)
    result = model.sample(sample_batch(), max_new_tokens=50, top_k=1, num_gens=2)

    assert [(r["id"], r["gen"]) for r in result["result"]] == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
        ("b", 1),
    ]
    assert all(r["cif"] == "data_Si\n\n" for r in result["result"])


def test_sample_turns_tensor_ids_into_scalars():
    # The default collator of the data loader hands numeric ids over as tensors.
    script = {"data_": "Si", "Si": "\n", "\n": "\n"}
    model = ScriptedModel(script, **SMALL, vocab=TOKENS)
    result = model.sample(
        {"prompt": ["data_", "data_"], "id": paddle.to_tensor([3961, 7])},
        max_new_tokens=50,
        top_k=1,
    )

    assert [r["id"] for r in result["result"]] == [3961, 7]
    assert all(type(r["id"]) is int for r in result["result"])


def test_sample_runs_real_model_with_vocab():
    model = make_model(vocab=TOKENS)
    model.eval()
    result = model.sample({"prompt": ["data_"], "id": [7]}, max_new_tokens=4, top_k=1)
    text = result["result"][0]["cif"]
    assert result["result"][0]["id"] == 7
    assert text.startswith("data_")
    assert text == model.tokenizer.decode(
        model.tokenizer.encode(model.tokenizer.tokenize_cif(text))
    )


def test_sample_requires_vocab_and_valid_arguments():
    with pytest.raises(ValueError, match="vocab"):
        make_model().sample(sample_batch())
    model = make_model(vocab=TOKENS)
    for kwargs in [
        {"max_new_tokens": 0},
        {"temperature": 0.0},
        {"top_k": 0},
        {"num_gens": 0},
    ]:
        with pytest.raises(ValueError):
            model.sample(sample_batch(), **kwargs)
    with pytest.raises(ValueError):
        model.sample({"prompt": ["data_", "data_"], "id": ["a"]})
    with pytest.raises(ValueError):
        model.sample({"prompt": [""], "id": ["a"]})


def test_sample_restores_training_mode():
    calls = []

    class Recording(ScriptedModel):
        def _logits(self, idx, last_only=False):
            calls.append(self.training)
            return super()._logits(idx, last_only)

    model = Recording({"data_": "\n", "\n": "\n"}, **SMALL, vocab=TOKENS)
    model.train()
    model.sample(sample_batch(), max_new_tokens=4, top_k=1)
    assert calls and not any(calls)
    assert model.training


def test_build_model_from_config():
    vocab = {
        "token": {"type": "token", "num_embeddings": len(TOKENS), "tokens": TOKENS}
    }
    cfg = {
        "__class_name__": "CrystaLLM",
        "__init_params__": {**SMALL, "vocab_size": SMALL["vocab_size"]},
    }
    model = ppmat.models.build_model(cfg, vocab=vocab)
    assert isinstance(model, CrystaLLM)
    # 89 atoms + 10 digits + 25 keywords ahead of it in the vocabulary
    assert model.tokenizer.token_to_id["data_"] == 124
    result = model(make_batch())
    assert math.isfinite(float(result["loss_dict"]["loss"]))


def test_vocab_size_must_match_injected_vocab():
    with pytest.raises(ValueError, match="vocab_size"):
        make_model(vocab=TOKENS, vocab_size=SMALL["vocab_size"] + 1)
