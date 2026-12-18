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

"""Tests of the CrystaLLM contract.

They pin the model with its sampling loop, the tokenizer and the CIF text
tools, the datasets with the preprocessing chain behind them, and the
training configuration with its metric and post-processing. Expected values
come from the author's test cases, hand-written formulas and fixed CIF texts.
"""

import collections
import json
import math
import os.path as osp
import pickle
import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf
from pymatgen.core import Lattice
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.groups import SpaceGroup

import ppmat.vocab
from ppmat.datasets import CIFPromptDataset
from ppmat.datasets import CIFTokenDataset
from ppmat.datasets import build_dataloader
from ppmat.datasets.cif_preprocess import augment_cif
from ppmat.datasets.cif_preprocess import clean_cif
from ppmat.datasets.cif_preprocess import preprocess_cifs
from ppmat.datasets.cif_preprocess import symmetrize_cif
from ppmat.datasets.cif_preprocess import tokenize_cifs
from ppmat.datasets.transform import CIFPostProcess
from ppmat.datasets.transform import build_post_transforms
from ppmat.metrics import CrystaLLMMetric
from ppmat.metrics import build_metric
from ppmat.metrics.crystallm_metric import is_valid
from ppmat.metrics.crystallm_metric import is_valid_structure
from ppmat.models import MODEL_REGISTRY
from ppmat.models import CrystaLLM
from ppmat.models import build_model
from ppmat.models import build_model_from_name
from ppmat.models.crystallm.tokenizer import ATOMS
from ppmat.models.crystallm.tokenizer import DIGITS
from ppmat.models.crystallm.tokenizer import EXTENDED_KEYWORDS
from ppmat.models.crystallm.tokenizer import KEYWORDS
from ppmat.models.crystallm.tokenizer import SYMBOLS
from ppmat.models.crystallm.tokenizer import UNK_TOKEN
from ppmat.models.crystallm.tokenizer import CIFTokenizer
from ppmat.optimizer import build_optimizer
from ppmat.utils import download
from ppmat.utils.cif import extract_data_formula
from ppmat.utils.cif import extract_formula_nonreduced
from ppmat.utils.cif import extract_formula_units
from ppmat.utils.cif import extract_numeric_property
from ppmat.utils.cif import extract_space_group_symbol
from ppmat.utils.cif import extract_volume
from ppmat.utils.cif import replace_symmetry_operators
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

# 89 atoms, 10 digits and 25 keywords precede ``data_`` in the vocabulary.
DATA_TOKEN_ID = 124
BLOCK_SIZE = 16


def make_tokens(space_groups=("Pm", "P1", "Pmm2", "P4/mmm")):
    """The vocabulary order: atoms, digits, keywords, symbols, space groups,
    then the unknown token."""
    return (
        list(ATOMS)
        + list(DIGITS)
        + list(KEYWORDS)
        + list(EXTENDED_KEYWORDS)
        + list(SYMBOLS)
        + list(space_groups)
        + [UNK_TOKEN]
    )


TOKENS = make_tokens()
VOCAB = {"token": {"type": "token", "num_embeddings": len(TOKENS), "tokens": TOKENS}}
SMALL = {
    "vocab_size": len(TOKENS),
    "block_size": 16,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 8,
    "dropout": 0.0,
    "bias": True,
}


def make_model(**overrides):
    config = dict(SMALL)
    config.update(overrides)
    return CrystaLLM(**config)


def make_batch():
    rng = np.random.default_rng(0)
    input_ids = rng.integers(0, SMALL["vocab_size"], size=(2, 12))
    labels = input_ids.copy()
    labels[0, 3] = -1
    return {"input_ids": input_ids, "labels": labels}


def state_dict_keys(n_layer, bias):
    """The state dict keys written by hand from the module tree
    ``transformer.{wte, wpe, h.<i>.{attn, mlp, ln_1, ln_2}, ln_f}``."""
    keys = ["transformer.wte.weight", "transformer.wpe.weight"]
    for block in range(n_layer):
        keys += [
            f"transformer.h.{block}.ln_1.weight",
            f"transformer.h.{block}.attn.c_attn.weight",
            f"transformer.h.{block}.attn.c_proj.weight",
            f"transformer.h.{block}.ln_2.weight",
            f"transformer.h.{block}.mlp.c_fc.weight",
            f"transformer.h.{block}.mlp.c_proj.weight",
        ]
        if bias:
            keys += [key.replace(".weight", ".bias") for key in keys[-6:]]
    keys.append("transformer.ln_f.weight")
    if bias:
        keys.append("transformer.ln_f.bias")
    return keys


def sample_batch():
    return {"prompt": ["data_", "data_"], "id": ["a", "b"]}


def _write_tokens(path, tokens):
    np.array(tokens, dtype=np.uint16).tofile(path)


def _write_token_stream(path, starts, num_tokens):
    """Write a token stream whose only ``data_`` tokens sit at ``starts``."""
    tokens = np.arange(num_tokens, dtype=np.uint16)
    tokens[tokens == DATA_TOKEN_ID] = 7
    tokens[starts] = DATA_TOKEN_ID
    _write_tokens(path, tokens)
    return tokens


def _window_start(tokens, input_ids):
    matches = np.flatnonzero(tokens[: len(tokens) - BLOCK_SIZE + 1] == input_ids[0])
    for begin in matches:
        if np.array_equal(tokens[begin : begin + BLOCK_SIZE], input_ids):
            return int(begin)
    raise AssertionError("window not found in the token stream")


def _write_csv(path, rows):
    """Write ``(material_id, cif)`` rows into a CSV of two columns."""
    lines = ["material_id,cif"] + [
        f'{material_id},"{cif}"' for material_id, cif in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def vocab(tmp_path, monkeypatch):
    """The ``crystallm_cif`` vocabulary, read from a local file that stands in
    for the download."""
    vocab_path = tmp_path / "crystallm_cif.json"
    vocab_path.write_text(json.dumps(VOCAB), encoding="utf-8")
    monkeypatch.setattr(
        download, "get_datasets_path_from_url", lambda url, md5sum=None: str(vocab_path)
    )
    ppmat.vocab._build_vocab_from_name.cache_clear()
    yield build_vocab("crystallm_cif")
    ppmat.vocab._build_vocab_from_name.cache_clear()


# The learning rate schedule in updates, as the yaml specifies it in epochs.
WARMUP_UPDATES = 100
TOTAL_UPDATES = 1750
MAX_LR = 1e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 0.1


def load_config():
    return OmegaConf.to_container(OmegaConf.load(CONFIG_PATH), resolve=True)


def reference_lr(update: int) -> float:
    """The learning rate of one update: linear warmup, then cosine decay."""

    if update < WARMUP_UPDATES:
        return MAX_LR * update / WARMUP_UPDATES
    if update > TOTAL_UPDATES:
        return MIN_LR
    decay_ratio = (update - WARMUP_UPDATES) / (TOTAL_UPDATES - WARMUP_UPDATES)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


@pytest.fixture
def local_assets(tmp_path, monkeypatch):
    """Point the registered vocabulary and the Perov-5 token streams at files
    of ``tmp_path``, served through a download stand-in."""
    rng = np.random.default_rng(0)
    # Short CIFs so that plenty of starts survive the window filter.
    tokens = rng.integers(0, 371, size=4096, dtype=np.uint16)
    tokens[::16] = DATA_TOKEN_ID
    data_dir = tmp_path / "perov_5_tokens" / "perov_5_tokens"
    data_dir.mkdir(parents=True)
    for split in ("train", "val"):
        tokens.tofile(data_dir / f"{split}.bin")
    tokens = [f"tok{i}" for i in range(371)]
    tokens[DATA_TOKEN_ID] = "data_"
    tokens[-1] = "<unk>"
    (tmp_path / "crystallm_cif.json").write_text(
        json.dumps(
            {"token": {"type": "token", "num_embeddings": 371, "tokens": tokens}}
        ),
        encoding="utf-8",
    )

    def local_path(url, md5sum=None):
        # The suite extracts a package into ``<cache>/<package name>/``.
        name = url.rsplit("/", 1)[-1]
        path = tmp_path / name
        return str(path if name.endswith(".json") else path.with_suffix(""))

    ppmat.vocab._build_vocab_from_name.cache_clear()
    monkeypatch.setattr(download, "get_datasets_path_from_url", local_path)
    yield tmp_path
    ppmat.vocab._build_vocab_from_name.cache_clear()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ScriptedModel(CrystaLLM):
    """Whose next token is a function of the current last token."""

    def __init__(self, script, **kwargs):
        super().__init__(**kwargs)
        self.script = script

    def _logits(self, idx, last_only=False):
        del last_only
        tokenizer = self.tokenizer
        rows = []
        for token_id in idx[:, -1].tolist():
            nxt = self.script[tokenizer.id_to_token[token_id]]
            row = np.full((self.transformer.wte.weight.shape[0],), -1e9)
            row[tokenizer.token_to_id[nxt]] = 1e9
            rows.append(row)
        return paddle.to_tensor(np.stack(rows).astype("float32"))[:, None, :]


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


def test_forward_loss_ignores_minus_one_labels():
    model = make_model()
    batch = make_batch()
    masked = float(model(batch)["loss_dict"]["loss"])
    batch["labels"][0, 3] = batch["input_ids"][0, 3]
    replaced = float(model(batch)["loss_dict"]["loss"])
    assert masked != replaced


def test_attention_dropout_is_active_in_eval_mode():
    """``dropout_p`` is passed to scaled_dot_product_attention directly, so it
    stays active in eval mode."""
    input_ids = paddle.to_tensor(make_batch()["input_ids"])

    def logits(dropout):
        model = make_model(dropout=dropout)
        model.eval()
        return [
            model({"input_ids": input_ids})["pred_dict"]["logits"].numpy()
            for _ in range(2)
        ]

    first, second = logits(dropout=0.5)
    assert not np.array_equal(first, second)
    first, second = logits(dropout=0.0)
    np.testing.assert_array_equal(first, second)


def test_state_dict_keys_match_reference():
    model = make_model()
    assert sorted(model.state_dict().keys()) == sorted(state_dict_keys(2, bias=True))


def test_build_model_from_config():
    cfg = {
        "__class_name__": "CrystaLLM",
        "__init_params__": {**SMALL, "vocab_size": SMALL["vocab_size"]},
    }
    model = build_model(cfg, vocab=VOCAB)
    assert isinstance(model, CrystaLLM)
    assert model.tokenizer.token_to_id["data_"] == DATA_TOKEN_ID
    result = model(make_batch())
    assert math.isfinite(float(result["loss_dict"]["loss"]))


def test_sample_stops_at_two_newlines_or_token_limit():
    stop = {"data_": "Si", "Si": "\n", "\n": "\n"}
    stopping = ScriptedModel(stop, **SMALL, vocab=TOKENS)
    result = stopping.sample(sample_batch(), max_new_tokens=50, top_k=1)
    assert result == {
        "result": [
            {"id": "a", "gen": 0, "cif": "data_Si\n\n"},
            {"id": "b", "gen": 0, "cif": "data_Si\n\n"},
        ]
    }

    unbounded = ScriptedModel(
        {"data_": "Si", "Si": "Si", "\n": "Si"}, **SMALL, vocab=TOKENS
    )
    truncated = unbounded.sample(sample_batch(), max_new_tokens=5, top_k=1)
    assert truncated["result"][0]["cif"] == "data_" + "Si" * 5

    repeated = stopping.sample(sample_batch(), max_new_tokens=50, top_k=1, num_gens=2)
    assert [(r["id"], r["gen"]) for r in repeated["result"]] == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
        ("b", 1),
    ]
    assert all(r["cif"] == "data_Si\n\n" for r in repeated["result"])


def test_sample_runs_real_model_with_vocab():
    # The randomly initialized model decides which tokens come out; the text
    # of this seed survives the tokenizer round trip.
    paddle.seed(0)
    model = make_model(vocab=TOKENS)
    model.eval()
    # The default collator of the data loader hands numeric ids over as tensors.
    result = model.sample(
        {"prompt": ["data_"], "id": paddle.to_tensor([3961])},
        max_new_tokens=4,
        top_k=1,
    )
    item = result["result"][0]
    text = item["cif"]
    assert item["id"] == 3961
    assert type(item["id"]) is int
    assert text.startswith("data_")
    assert text == model.tokenizer.decode(
        model.tokenizer.encode(model.tokenizer.tokenize_cif(text))
    )


def test_sample_from_atom_types_builds_composition_prompt():
    model = make_model(vocab=TOKENS)
    model.eval()
    atom_types = paddle.to_tensor([81, 44, 8, 8, 9], dtype="int64")

    result = model.sample(
        {
            "structure_array": {
                "atom_types": atom_types,
                "num_atoms": paddle.to_tensor([5], dtype="int64"),
            }
        },
        max_new_tokens=4,
        top_k=1,
    )

    (item,) = result["result"]
    assert item["id"] == "Tl1Ru1O2F1"
    assert item["cif"].startswith("data_Tl1Ru1O2F1")
    assert CrystaLLM.supports_num_atoms_sampling is False


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

CIF_NP_CO = textwrap.dedent(
    """\
    data_Np1Co3
    loop_
    _atom_type_symbol
    _atom_type_electronegativity
    Pm 1.1300
    Co 1.8800
    _symmetry_space_group_name_H-M Pm
    _chemical_formula_structural PmCo3
    _chemical_formula_sum 'Pm1 Co3'
    loop_
    _atom_site_type_symbol
    _atom_site_label
    _atom_site_symmetry_multiplicity
    Pm Pm0 1
    Co Co1 3
    """
).rstrip("\n")

CIF_NA_P = textwrap.dedent(
    """\
    data_Na1P1
    loop_
    _atom_type_symbol
    _atom_type_electronegativity
    Na 1.1300
    P 1.8800
    _symmetry_space_group_name_H-M P1
    _chemical_formula_structural NaP
    _chemical_formula_sum 'Na1 P1'
    loop_
    _atom_site_type_symbol
    _atom_site_label
    _atom_site_symmetry_multiplicity
    Na Na0 1
    P P1 1
    """
).rstrip("\n")


def test_tokenize_cif():
    tokens = CIFTokenizer(TOKENS).tokenize_cif(CIF_NP_CO)
    # One list per line of the CIF.
    assert tokens == sum(
        [
            ["data_", "Np", "1", "Co", "3", "\n"],
            ["loop_", "\n"],
            ["_atom_type_symbol", "\n"],
            ["_atom_type_electronegativity", "\n"],
            ["Pm", " ", "1", ".", "1", "3", "0", "0", "\n"],
            ["Co", " ", "1", ".", "8", "8", "0", "0", "\n"],
            ["_symmetry_space_group_name_H-M", " ", "Pm_sg", "\n"],
            ["_chemical_formula_structural", " ", "Pm", "Co", "3", "\n"],
            ["_chemical_formula_sum", " ", "'"],
            ["Pm", "1", " ", "Co", "3", "'", "\n"],
            ["loop_", "\n"],
            ["_atom_site_type_symbol", "\n"],
            ["_atom_site_label", "\n"],
            ["_atom_site_symmetry_multiplicity", "\n"],
            ["Pm", " ", "Pm", "0", " ", "1", "\n"],
            ["Co", " ", "Co", "1", " ", "3"],
        ],
        [],
    )


def test_encode_decode_atoms_like_spacegroup():
    # 'Pm' is both an atom and a space group: the vocabulary carries it twice,
    # the first occurrence is the atom and the second one the space group.
    tokenizer = CIFTokenizer(TOKENS)
    atom, space_group = [i for i, token in enumerate(TOKENS) if token == "Pm"]
    assert tokenizer.space_groups == ["Pm", "P1", "Pmm2", "P4/mmm"]
    assert tokenizer.token_to_id["Pm"] == atom
    assert space_group != atom
    assert tokenizer.encode(["Pm", "Pm_sg"]) == [atom, space_group]
    assert tokenizer.decode([atom, space_group]) == "PmPm"

    # A space-group token encodes to the id of the space group, which decodes
    # to the plain symbol; every other token round-trips.
    for cif, symbol in [(CIF_NP_CO, "Pm"), (CIF_NA_P, "P1")]:
        tokens = tokenizer.tokenize_cif(cif)
        encoded = tokenizer.encode(tokens)
        assert len(encoded) == len(tokens)
        for i, token_id in enumerate(encoded):
            if tokens[i] == symbol + "_sg":
                assert tokenizer.id_to_token[token_id] == symbol
            else:
                assert tokenizer.id_to_token[token_id] == tokens[i]
        assert tokenizer.decode(encoded) == cif


# ---------------------------------------------------------------------------
# CIF text tools
# ---------------------------------------------------------------------------

# Diamond silicon in its conventional cell, written the way the CrystaLLM data
# is written: every atom is listed with multiplicity 1 and only the identity
# operation is given.
SI_CIF = """data_Si8
_symmetry_space_group_name_H-M Fd-3m
_chemical_formula_structural Si8
_chemical_formula_sum Si8
_cell_length_a 5.4300
_cell_length_b 5.4300
_cell_length_c 5.4300
_cell_angle_alpha 90.0000
_cell_angle_beta 90.0000
_cell_angle_gamma 90.0000
_cell_volume 160.3169
_cell_formula_units_Z 8
loop_
_symmetry_equiv_pos_site_id
_symmetry_equiv_pos_as_xyz
1 'x, y, z'
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_symmetry_multiplicity
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si Si0 1 0.0000 0.0000 0.0000
Si Si1 1 0.2500 0.2500 0.2500
Si Si2 1 0.0000 0.5000 0.5000
Si Si3 1 0.2500 0.7500 0.7500
Si Si4 1 0.5000 0.0000 0.5000
Si Si5 1 0.7500 0.2500 0.7500
Si Si6 1 0.5000 0.5000 0.0000
Si Si7 1 0.7500 0.7500 0.2500
"""

# The same cell stated as ``P 1`` with two atoms shifted off their sites: no
# symmetry is left and the bond lengths stay reasonable.
SI_P1_CIF = (
    SI_CIF.replace("Fd-3m", "'P 1'")
    .replace("Si Si1 1 0.2500 0.2500 0.2500", "Si Si1 1 0.2800 0.2500 0.2500")
    .replace("Si Si3 1 0.2500 0.7500 0.7500", "Si Si3 1 0.2500 0.7200 0.7500")
)


def test_extractors():
    assert extract_space_group_symbol(SI_CIF) == "Fd-3m"
    assert extract_space_group_symbol(SI_P1_CIF) == "P 1"
    assert (
        extract_space_group_symbol("_symmetry_space_group_name_H-M 'P m-3 m'\n")
        == "P m-3 m"
    )
    assert extract_volume(SI_CIF) == 160.3169
    assert extract_formula_units(SI_CIF) == 8
    assert extract_data_formula(SI_CIF) == "Si8"
    assert extract_formula_nonreduced(SI_CIF) == "Si8"
    assert extract_formula_nonreduced("_chemical_formula_sum 'Pm1 Co3'\n") == "Pm1 Co3"
    assert extract_numeric_property("_cell_length_a 5.4312", "_cell_length_a") == 5.4312
    assert (
        extract_numeric_property(
            "_cell_formula_units_Z 4", "_cell_formula_units_Z", int
        )
        == 4
    )

    with pytest.raises(ValueError):
        extract_space_group_symbol("data_Si8\n")
    with pytest.raises(ValueError):
        extract_numeric_property(SI_CIF, "_cell_length_d")


def test_replace_symmetry_operators():
    replaced = replace_symmetry_operators(SI_CIF, "Fd-3m")
    ops = SpaceGroup("Fd-3m").symmetry_ops
    assert len(ops) == 192
    lines = [line.strip() for line in replaced.splitlines()]
    start = lines.index("_symmetry_equiv_pos_site_id")
    end = lines.index("loop_", start)
    assert lines[start + 1] == "_symmetry_equiv_pos_as_xyz"
    assert [" ".join(line.split()) for line in lines[start + 2 : end]] == [
        f"{i} '{op.as_xyz_str()}'" for i, op in enumerate(ops, 1)
    ]
    # everything outside the symmetry loop is untouched
    assert "\n".join(lines[: start + 2] + lines[end:]) + "\n" == SI_CIF.replace(
        "1 'x, y, z'\n", ""
    )
    block = CifParser.from_str(replaced).as_dict()["Si8"]
    assert len(block["_symmetry_equiv_pos_as_xyz"]) == 192


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

# A prompt is the ``data_`` line of a CIF.
PROMPT_CIF = (
    "data_TiOsNOF\n_symmetry_space_group_name_H-M   'P 1'\n_cell_length_a   4.05\n"
)


def test_token_dataset_windows(tmp_path):
    tokens = _write_token_stream(tmp_path / "cif.bin", starts=[3], num_tokens=40)
    tokens[4 : 3 + BLOCK_SIZE + 1] = np.arange(300, 300 + BLOCK_SIZE)
    tokens[3] = DATA_TOKEN_ID
    _write_tokens(tmp_path / "cif.bin", tokens)
    dataset = CIFTokenDataset(tmp_path / "cif.bin", block_size=BLOCK_SIZE, length=3)

    sample = dataset[0]
    assert sample["id"] == 0
    assert sample["input_ids"].dtype == np.int64
    assert sample["labels"].dtype == np.int64
    assert sample["input_ids"].shape == (BLOCK_SIZE,)
    np.testing.assert_array_equal(
        sample["input_ids"],
        np.concatenate([[DATA_TOKEN_ID], np.arange(300, 300 + BLOCK_SIZE - 1)]),
    )
    np.testing.assert_array_equal(
        sample["labels"], np.arange(300, 300 + BLOCK_SIZE, dtype=np.int64)
    )

    # 120 + 16 labels would reach past the end of the stream, so 3 starts remain.
    _write_token_stream(
        tmp_path / "starts.bin", starts=[3, 40, 90, 120], num_tokens=130
    )
    dataset = CIFTokenDataset(tmp_path / "starts.bin", block_size=BLOCK_SIZE)
    assert list(dataset.starts) == [3, 40, 90]

    # Uniform mode draws the start of every window from the whole stream.
    np.random.seed(0)
    _write_tokens(tmp_path / "uniform.bin", np.arange(130))
    dataset = CIFTokenDataset(
        tmp_path / "uniform.bin",
        block_size=BLOCK_SIZE,
        length=200,
        start_mode="uniform",
    )
    assert len(dataset) == 200
    starts = [
        _window_start(np.arange(130), dataset[i]["input_ids"]) for i in range(200)
    ]
    assert min(starts) >= 0
    assert max(starts) <= 130 - BLOCK_SIZE - 1
    assert len(set(starts)) > 10
    sample = dataset[0]
    np.testing.assert_array_equal(sample["labels"], sample["input_ids"] + 1)


def test_token_dataset_draws_cif_starts_at_random(tmp_path):
    starts = [3, 40, 90, 5, 8, 20, 60, 100, 110, 70]
    path = tmp_path / "train.bin"
    tokens = _write_token_stream(path, starts=starts, num_tokens=130)
    np.random.seed(0)
    dataset = CIFTokenDataset(path, block_size=BLOCK_SIZE, length=2000)

    windows = [dataset[i]["input_ids"] for i in range(2000)]
    # Every window opens on the ``data_`` token of a CIF.
    assert {int(window[0]) for window in windows} == {DATA_TOKEN_ID}
    # Every CIF start is reached over many reads.
    counts = collections.Counter(_window_start(tokens, w) for w in windows)
    assert set(counts) == set(starts)
    assert min(counts.values()) >= 100

    # One index gives different windows over repeated reads.
    np.random.seed(1)
    repeated = {_window_start(tokens, dataset[3]["input_ids"]) for _ in range(20)}
    assert len(repeated) >= 2
    assert dataset[3]["id"] == 3


@pytest.mark.parametrize(
    "dataset_cls, file_name, kwargs",
    [
        (CIFTokenDataset, "train.bin", {"block_size": BLOCK_SIZE}),
        (CIFPromptDataset, "test.csv", {}),
    ],
)
def test_datasets_download_when_path_is_missing(
    tmp_path, monkeypatch, dataset_cls, file_name, kwargs
):
    # The suite extracts ``<name>.zip`` into ``<cache>/<name>/``; the archive
    # holds a top-level ``<name>/`` directory with the data files.
    extracted = tmp_path / "cache" / dataset_cls.name
    package = extracted / dataset_cls.name
    package.mkdir(parents=True)
    _write_token_stream(package / "train.bin", starts=[3], num_tokens=40)
    _write_csv(package / "test.csv", [(3961, PROMPT_CIF)])
    calls = []

    def fake_download(url, md5sum=None):
        calls.append((url, md5sum))
        return str(extracted) + osp.sep

    monkeypatch.setattr(download, "get_datasets_path_from_url", fake_download)
    dataset = dataset_cls(
        str(tmp_path / "data" / dataset_cls.name / file_name), **kwargs
    )

    assert calls == [(dataset_cls.url, dataset_cls.md5)]
    assert dataset.path == str(package / file_name)
    assert len(dataset) == 1
    # An existing file is not downloaded again.
    dataset_cls(dataset.path, **kwargs)
    assert len(calls) == 1


@pytest.mark.parametrize("dataset_cls", [CIFTokenDataset, CIFPromptDataset])
def test_datasets_through_dataloader(tmp_path, dataset_cls):
    if dataset_cls is CIFTokenDataset:
        _write_token_stream(tmp_path / "train.bin", starts=[3, 40, 90], num_tokens=130)
        init_params = {
            "path": str(tmp_path / "train.bin"),
            "block_size": BLOCK_SIZE,
            "length": 4,
        }
    else:
        _write_csv(tmp_path / "test.csv", [(i, PROMPT_CIF) for i in range(4)])
        init_params = {"path": str(tmp_path / "test.csv")}
    cfg = {
        "dataset": {
            "__class_name__": dataset_cls.__name__,
            "__init_params__": init_params,
        },
        "sampler": {
            "__class_name__": "BatchSampler",
            "__init_params__": {"batch_size": 2, "shuffle": False, "drop_last": False},
        },
        "loader": {
            "num_workers": 0,
            "use_shared_memory": False,
            "collate_fn": "DefaultCollator",
        },
    }
    batches = list(
        build_dataloader(
            cfg, vocab={"token": {"token_to_id": {"data_": DATA_TOKEN_ID}}}
        )
    )
    assert len(batches) == 2
    assert [[int(value) for value in b["id"]] for b in batches] == [[0, 1], [2, 3]]
    if dataset_cls is CIFTokenDataset:
        for batch in batches:
            assert isinstance(batch["input_ids"], paddle.Tensor)
            assert tuple(batch["input_ids"].shape) == (2, BLOCK_SIZE)
            assert str(batch["input_ids"].dtype) == "paddle.int64"
            assert tuple(batch["labels"].shape) == (2, BLOCK_SIZE)
            assert str(batch["labels"].dtype) == "paddle.int64"
            np.testing.assert_array_equal(
                np.asarray(batch["labels"])[:, :-1],
                np.asarray(batch["input_ids"])[:, 1:],
            )
    else:
        assert [batch["prompt"] for batch in batches] == [
            ["data_TiOsNOF\n", "data_TiOsNOF\n"]
        ] * 2
        duplicate_ids = _write_csv(
            tmp_path / "duplicate.csv",
            [(i, PROMPT_CIF) for i in ["mp-1", "mp-2", "mp-1"]],
        )
        with pytest.raises(ValueError, match="mp-1"):
            CIFPromptDataset(duplicate_ids)
        unsafe_id = _write_csv(tmp_path / "unsafe.csv", [("mp/1", PROMPT_CIF)])
        with pytest.raises(ValueError, match="mp/1"):
            CIFPromptDataset(unsafe_id)


def test_token_dataset_converts_csv_and_caches(tmp_path, vocab):
    cifs = [CIF_TI_OS_N_O_F, CIF_TL_RU_O2_F]
    # The default cache directory takes the name of the directory of the CSV.
    csv_file = tmp_path / "data" / "custom.csv"
    csv_file.parent.mkdir()
    _write_csv(csv_file, zip([3961, 11922], cifs))
    cache_path = tmp_path / "data_cache" / "custom"
    dataset = CIFTokenDataset(
        str(csv_file), block_size=BLOCK_SIZE, length=5, vocab=vocab
    )
    assert dataset.cache_path == str(cache_path)

    tokens_file = cache_path / "tokens.bin"
    starts_file = cache_path / "starts.npy"
    cfg_file = cache_path / "build_tokens_cfg.pkl"
    assert tokens_file.exists() and starts_file.exists()
    # The record holds the inputs of the conversion.
    with open(cfg_file, "rb") as file_obj:
        assert pickle.load(file_obj) == {"vocab": vocab, "oxi": False}

    tokens = np.fromfile(tokens_file, dtype=np.uint16)
    starts = np.load(starts_file)
    expected, expected_starts = tokenize_cifs(
        preprocess_cifs(cifs), CIFTokenizer(vocab)
    )
    np.testing.assert_array_equal(tokens, expected)
    np.testing.assert_array_equal(starts, expected_starts)
    np.testing.assert_array_equal(dataset.starts, expected_starts)
    assert dataset.data_token_id == DATA_TOKEN_ID
    assert len(dataset) == 5
    for idx in range(5):
        sample = dataset[idx]
        assert sample["input_ids"][0] == DATA_TOKEN_ID
        np.testing.assert_array_equal(sample["labels"][:-1], sample["input_ids"][1:])
        # The last label is the token that follows the window.
        stream = np.asarray(dataset.data)
        begin = next(
            i
            for i in dataset.starts
            if stream[i : i + 2].tolist() == sample["input_ids"][:2].tolist()
        )
        assert sample["labels"][-1] == stream[begin + BLOCK_SIZE]

    # The cache behaves like a published token stream.
    from_bin = CIFTokenDataset(str(tokens_file), block_size=BLOCK_SIZE)
    np.testing.assert_array_equal(np.asarray(from_bin.data), tokens)
    np.testing.assert_array_equal(from_bin.starts, starts)
    assert from_bin.data_token_id == DATA_TOKEN_ID

    # The CSV is gone: the cache alone serves a dataset of the same vocabulary.
    csv_file.unlink()
    cached = CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=vocab)
    assert cached.cache_path == dataset.cache_path
    assert cached.path == str(tokens_file)
    np.testing.assert_array_equal(np.asarray(cached.data), tokens)
    np.testing.assert_array_equal(cached.starts, starts)

    # Another vocabulary has ``data_`` at another id. The cache does not match
    # it, and with the CSV gone the stream cannot be converted again.
    moved = list(vocab["token"]["tokens"])
    moved[DATA_TOKEN_ID], moved[DATA_TOKEN_ID + 1] = (
        moved[DATA_TOKEN_ID + 1],
        moved[DATA_TOKEN_ID],
    )
    shifted = {
        "token": {
            **vocab["token"],
            "tokens": moved,
            "token_to_id": {token: index for index, token in enumerate(moved)},
            "id_to_token": dict(enumerate(moved)),
        }
    }
    with pytest.raises(ValueError, match="does not exist"):
        CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=shifted)

    # With the CSV back the stream is converted again, with the new id of
    # ``data_`` at the CIF starts.
    _write_csv(csv_file, zip([3961, 11922], cifs))
    dataset = CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=shifted)
    expected, expected_starts = tokenize_cifs(
        preprocess_cifs(cifs), CIFTokenizer(shifted)
    )
    np.testing.assert_array_equal(np.fromfile(tokens_file, dtype=np.uint16), expected)
    np.testing.assert_array_equal(np.load(starts_file), expected_starts)
    assert dataset.data_token_id == DATA_TOKEN_ID + 1
    np.testing.assert_array_equal(dataset.starts, expected_starts)
    assert set(expected[expected_starts]) == {DATA_TOKEN_ID + 1}

    # An incomplete cache (``starts.npy`` gone) and an unreadable record make
    # the CSV be converted again as well.
    starts_file.unlink()
    dataset = CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=shifted)
    np.testing.assert_array_equal(np.load(starts_file), expected_starts)
    cfg_file.write_bytes(b"not a pickle")
    CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=shifted)
    with open(cfg_file, "rb") as file_obj:
        assert pickle.load(file_obj) == {"vocab": shifted, "oxi": False}

    # ``overwrite`` converts the CSV again although the cache matches it.
    _write_csv(csv_file, [(3961, CIF_TI_OS_N_O_F)])
    dataset = CIFTokenDataset(
        str(csv_file), block_size=BLOCK_SIZE, vocab=shifted, overwrite=True
    )
    expected, expected_starts = tokenize_cifs(
        preprocess_cifs(cifs[:1]), CIFTokenizer(shifted)
    )
    np.testing.assert_array_equal(np.fromfile(tokens_file, dtype=np.uint16), expected)
    np.testing.assert_array_equal(dataset.starts, expected_starts)

    # ``vocab=None`` builds with the published vocabulary, and the record says
    # so: a dataset passing that vocabulary reuses the cache, another one does
    # not.
    _write_csv(csv_file, zip([3961, 11922], cifs))
    dataset = CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE)
    with open(cfg_file, "rb") as file_obj:
        assert pickle.load(file_obj) == {"vocab": vocab, "oxi": False}
    expected, expected_starts = tokenize_cifs(
        preprocess_cifs(cifs), CIFTokenizer(vocab)
    )
    np.testing.assert_array_equal(np.fromfile(tokens_file, dtype=np.uint16), expected)
    np.testing.assert_array_equal(dataset.starts, expected_starts)
    csv_file.unlink()
    CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=vocab)
    with pytest.raises(ValueError, match="does not exist"):
        CIFTokenDataset(str(csv_file), block_size=BLOCK_SIZE, vocab=shifted)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

# Symmetrized CIF from the Perov-5 test set (material 3961), as published.
CIF_TI_OS_N_O_F = """# generated using pymatgen
data_TiOsNOF
_symmetry_space_group_name_H-M   Pmm2
_cell_length_a   4.05632160
_cell_length_b   4.05632160
_cell_length_c   4.05632160
_cell_angle_alpha   90.00000000
_cell_angle_beta   90.00000000
_cell_angle_gamma   90.00000000
_symmetry_Int_Tables_number   25
_chemical_formula_structural   TiOsNOF
_chemical_formula_sum   'Ti1 Os1 N1 O1 F1'
_cell_volume   66.74168093
_cell_formula_units_Z   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
  2  '-x, -y, z'
  3  '-x, y, z'
  4  'x, -y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Ti  Ti0  1  0.00000000  0.00000000  0.60921094  1.0
  Os  Os1  1  0.50000000  0.50000000  0.77619935  1.0
  N  N2  1  0.50000000  0.00000000  0.74200080  1.0
  O  O3  1  0.50000000  0.50000000  0.23143281  1.0
  F  F4  1  0.00000000  0.50000000  0.41528400  1.0
"""

# The same structure as the P1 benchmark CIF (CDVAE format).
CIF_TI_OS_N_O_F_P1 = """# generated using pymatgen
data_TiOsNOF
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   4.05632160
_cell_length_b   4.05632160
_cell_length_c   4.05632160
_cell_angle_alpha   90.00000000
_cell_angle_beta   90.00000000
_cell_angle_gamma   90.00000000
_symmetry_Int_Tables_number   1
_chemical_formula_structural   TiOsNOF
_chemical_formula_sum   'Ti1 Os1 N1 O1 F1'
_cell_volume   66.74168089
_cell_formula_units_Z   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Ti  Ti0  1  -0.39078906  0.00000000  0.00000000  1
  Os  Os1  1  0.77619935  0.50000000  0.50000000  1
  F  F2  1  0.41528400  0.00000000  0.50000000  1
  N  N3  1  0.74200080  0.50000000  0.00000000  1
  O  O4  1  0.23143281  0.50000000  0.50000000  1
"""

# Symmetrized CIF from the Perov-5 test set (material 11922), as published.
CIF_TL_RU_O2_F = """# generated using pymatgen
data_TlRuO2F
_symmetry_space_group_name_H-M   P4/mmm
_cell_length_a   4.34903456
_cell_length_b   4.34903456
_cell_length_c   4.34903456
_cell_angle_alpha   90.00000000
_cell_angle_beta   90.00000000
_cell_angle_gamma   90.00000000
_symmetry_Int_Tables_number   123
_chemical_formula_structural   TlRuO2F
_chemical_formula_sum   'Tl1 Ru1 O2 F1'
_cell_volume   82.25808155
_cell_formula_units_Z   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
  2  '-x, -y, -z'
  3  '-y, x, z'
  4  'y, -x, -z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Tl  Tl0  1  0.50000000  0.50000000  0.50000000  1.0
  Ru  Ru1  1  0.00000000  0.00000000  0.00000000  1.0
  O  O2  2  0.00000000  0.50000000  0.50000000  1.0
  F  F3  1  0.50000000  0.50000000  0.00000000  1.0
"""

# The first CIF with its formula units set to zero, the mark of an erroneous CIF.
CIF_ZERO_Z = CIF_TI_OS_N_O_F.replace(
    "_cell_formula_units_Z   1", "_cell_formula_units_Z   0"
)

# Lines of the augmented first CIF that the augmentation is responsible for.
AUGMENTED_LINES = [
    "data_Ti1Os1N1O1F1",
    "Ti  1.5400  1.4000  0.8517",
    "Os  2.2000  1.3000  0.6730",
    "N  3.0400  0.6500  0.6300",
    "O  3.4400  0.6000  1.2600",
    "F  3.9800  0.5000  0.7050",
    "_cell_length_a   4.0563",
    "_cell_volume   66.7417",
    "1  'x, y, z'",
    "Ti  Ti0  1  0.0000  0.0000  0.6092  1.0",
]


def test_preprocess_chain_round_trip(vocab):
    tokenizer = CIFTokenizer(vocab)

    # Symmetrize: the P1 cell comes back with its space group and one site
    # per orbit.
    result = symmetrize_cif(CIF_TI_OS_N_O_F_P1)
    lines = result.splitlines()
    assert lines[:2] == ["# generated using pymatgen", "data_TiOsNOF"]
    assert lines[2].split()[-1] == "Pmm2"
    assert result.count("'x, y, z'") == 1
    assert "'x, -y, z'" in result
    assert "-0.39078906" not in result

    # Augment: the atom-type properties block goes in ahead of the space
    # group, only the identity operation is kept and the numbers are rounded.
    result = augment_cif(CIF_TI_OS_N_O_F)
    lines = [line.strip() for line in result.splitlines()]
    for line in AUGMENTED_LINES:
        assert line in lines
    assert [line for line in lines if "'x" in line] == ["1  'x, y, z'"]
    assert "'-x, -y, z'" not in result
    assert "# generated using pymatgen" in result
    assert lines.index("_atom_type_symbol") < lines.index(
        "_symmetry_space_group_name_H-M   Pmm2"
    )
    assert "_symmetry_Int_Tables_number   25" in result
    assert "_cell_formula_units_Z   1" in result

    # Preprocess: unusable CIFs are dropped, the rest is cleaned.
    cleaned = preprocess_cifs(
        [CIF_TI_OS_N_O_F, CIF_TL_RU_O2_F, CIF_ZERO_Z, "not a cif"]
    )
    assert cleaned[0] == clean_cif(augment_cif(CIF_TI_OS_N_O_F))
    assert cleaned[2:] == [None, None]
    assert (
        clean_cif("data_x\n\n  # a comment\n  _cell_length_a  4.0  \n# generated\n")
        == "data_x\n_cell_length_a  4.0\n\n"
    )

    # Tokenize: the stream is the concatenation of the CIFs, without a
    # separator, and every CIF opens on ``data_``.
    tokens, starts = tokenize_cifs(cleaned, tokenizer)
    assert tokens.dtype == np.uint16
    assert starts.dtype == np.int64
    lengths = [
        len(tokenizer.encode(tokenizer.tokenize_cif(cif))) for cif in cleaned[:2]
    ]
    assert starts.tolist() == [0, lengths[0]]
    assert len(tokens) == sum(lengths)
    assert np.flatnonzero(tokens == DATA_TOKEN_ID).tolist() == [0, int(starts[1])]

    decoded = tokenizer.decode(tokens.tolist())
    assert decoded == "".join(re.sub(r"[ \t]+", " ", cif) for cif in cleaned[:2])
    assert decoded.startswith("data_Ti1Os1N1O1F1\nloop_\n_atom_type_symbol\n")
    assert decoded.count("\n\n") == 2
    assert "<unk>" not in decoded


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_model_is_built_from_the_config(local_assets):
    config = load_config()
    # The context length of the yaml is interpolated into the model and both
    # datasets.
    assert config["Vocabulary"] == "crystallm_cif"
    assert config["Model"]["__init_params__"]["block_size"] == 1024
    for split in ("train", "val"):
        dataset = config["Dataset"][split]["dataset"]["__init_params__"]
        assert dataset["block_size"] == 1024

    model = build_model(config["Model"], vocab=build_vocab(config["Vocabulary"]))

    assert isinstance(model, CrystaLLM)
    params = config["Model"]["__init_params__"]
    assert sorted(model.state_dict()) == sorted(
        state_dict_keys(params["n_layer"], params["bias"])
    )
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert shapes["transformer.wte.weight"] == (371, 512)
    assert shapes["transformer.wpe.weight"] == (1024, 512)
    assert shapes["transformer.h.0.attn.c_attn.weight"] == (512, 1536)
    assert shapes["transformer.h.7.mlp.c_proj.weight"] == (2048, 512)
    # bias=False leaves no bias anywhere, so every parameter ends with "weight"
    assert all(name.endswith(".weight") for name in shapes)


def test_epoch_budget(local_assets):
    config = load_config()
    vocab = build_vocab(config["Vocabulary"])
    loaders = {
        split: build_dataloader(config["Dataset"][split], vocab=vocab)
        for split in ("train", "val")
    }

    # 1000 micro-batches and 200 validation batches of 32 windows
    assert len(loaders["train"]) == 1000
    assert len(loaders["val"]) == 200
    train_batch = next(iter(loaders["train"]))
    val_batch = next(iter(loaders["val"]))
    for batch in (train_batch, val_batch):
        assert tuple(batch["input_ids"].shape) == (32, 1024)
        assert tuple(batch["labels"].shape) == (32, 1024)
    assert tuple(train_batch["input_ids"].numpy()[:, 0]) == (DATA_TOKEN_ID,) * 32


def test_learning_rate_schedule(local_assets):
    config = load_config()
    vocab = build_vocab(config["Vocabulary"])
    model = build_model(config["Model"], vocab=vocab)
    train_loader = build_dataloader(config["Dataset"]["train"], vocab=vocab)
    optimizer, lr_scheduler = build_optimizer(
        config["Optimizer"], [model], config["Trainer"]["max_epochs"], len(train_loader)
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
    optimizer, lr_scheduler = build_optimizer(
        config["Optimizer"], [model], config["Trainer"]["max_epochs"], len(train_loader)
    )
    # Past the warmup the learning rate is at its maximum.
    for _ in range(WARMUP_UPDATES):
        lr_scheduler.step()
    before = {name: param.numpy() for name, param in model.named_parameters()}
    with paddle.no_grad():
        for param in model.parameters():
            param.grad = paddle.zeros_like(param)
    optimizer.step()

    # An update without gradient leaves a weight unchanged unless AdamW takes
    # the decoupled decay off it: w <- w * (1 - lr * weight_decay).
    decayed = {
        name: param.numpy()
        for name, param in model.named_parameters()
        if not np.array_equal(param.numpy(), before[name])
    }
    undecayed = set(before) - set(decayed)
    # 2 embeddings, 2 layer norms in each of the 8 blocks, 1 final layer norm
    assert len(undecayed) == 19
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
    assert undecayed == expected
    # The decayed parameters are the weights of the 4 linear layers of a block.
    assert len(decayed) == 8 * 4
    assert all(".attn.c_" in name or ".mlp.c_" in name for name in decayed)
    for name, value in decayed.items():
        np.testing.assert_allclose(
            value, before[name] * (1 - MAX_LR * WEIGHT_DECAY), rtol=1e-5
        )


def test_registered_package_builds_the_model(local_assets, tmp_path, monkeypatch):
    assert MODEL_REGISTRY[MODEL_NAME].endswith(
        f"/structure_generation/crystallm/{MODEL_NAME}.zip"
    )
    # The suite extracts ``<name>.zip`` into ``<cache>/<name>/``; the archive
    # holds a top-level ``<name>/`` directory with ``<name>.yaml`` and
    # ``checkpoints/``.
    package = tmp_path / "weights" / MODEL_NAME / MODEL_NAME
    (package / "checkpoints").mkdir(parents=True)
    shutil.copy(CONFIG_PATH, package / f"{MODEL_NAME}.yaml")
    model = build_model(load_config()["Model"])
    # A value no initialization produces, to tell loaded weights from fresh ones
    with paddle.no_grad():
        model.transformer.wpe.weight.set_value(
            paddle.full(model.transformer.wpe.weight.shape, 0.25)
        )
    paddle.save(model.state_dict(), str(package / "checkpoints" / "best.pdparams"))

    def local_weights(url, md5sum=None):
        assert url == MODEL_REGISTRY[MODEL_NAME]
        return str(package.parent) + osp.sep

    monkeypatch.setattr(download, "get_weights_path_from_url", local_weights)
    model, config = build_model_from_name(MODEL_NAME)

    assert isinstance(model, CrystaLLM)
    assert config["Vocabulary"] == "crystallm_cif"
    np.testing.assert_array_equal(
        model.transformer.wpe.weight.numpy(),
        np.full((1024, 512), 0.25, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Metric and post-processing
# ---------------------------------------------------------------------------

# CsBr in the format the model was trained on: atom-type properties block,
# the identity operation only, four decimals. Stating the full operations of
# P4/mmm instead of the identity gives ``CIF_P4_MMM``, which passes every
# check of ``is_valid``.
ATOM_PROPS_BLOCK = textwrap.dedent(
    """\
    loop_
    _atom_type_symbol
    _atom_type_electronegativity
    _atom_type_radius
    _atom_type_ionic_radius
    Cs 0.7900 2.6700 1.8100
    Br 2.9600 1.2000 1.9600
    """
)
CIF_IDENTITY_ONLY = (
    "data_Cs1Br1\n"
    + ATOM_PROPS_BLOCK
    + textwrap.dedent(
        """\
    _symmetry_space_group_name_H-M P4/mmm
    _cell_length_a 4.6000
    _cell_length_b 4.6000
    _cell_length_c 4.8000
    _cell_angle_alpha 90.0000
    _cell_angle_beta 90.0000
    _cell_angle_gamma 90.0000
    _chemical_formula_structural CsBr
    _chemical_formula_sum 'Cs1 Br1'
    _cell_volume 101.5680
    loop_
    _symmetry_equiv_pos_site_id
    _symmetry_equiv_pos_as_xyz
    1 'x, y, z'
    loop_
    _atom_site_type_symbol
    _atom_site_label
    _atom_site_symmetry_multiplicity
    _atom_site_fract_x
    _atom_site_fract_y
    _atom_site_fract_z
    Cs Cs0 1 0.0000 0.0000 0.0000
    Br Br1 1 0.5000 0.5000 0.5000
    """
    )
)
CIF_P4_MMM = CIF_IDENTITY_ONLY.replace(
    "1 'x, y, z'",
    textwrap.dedent(
        """\
        1 'x, y, -z'
        2 '-y, x, -z'
        3 '-x, y, z'
        4 'y, -x, z'
        5 'x, -y, -z'
        6 '-y, x, z'
        7 '-x, -y, z'
        8 'x, y, z'
        9 'y, x, -z'
        10 '-x, y, -z'
        11 '-y, -x, -z'
        12 '-x, -y, -z'
        13 'y, -x, -z'
        14 '-y, -x, z'
        15 'x, -y, z'
        16 'y, x, z'
        """
    ).rstrip("\n"),
)
# Another composition in the same structure type: valid, but no match for
# ``CIF_P4_MMM``.
CIF_OTHER_COMPOSITION = CIF_P4_MMM.replace("Cs", "Rb")


def test_post_process():
    post_process = CIFPostProcess()

    # A ``P 1`` file only loses its atom-type properties block.
    p1 = CIF_IDENTITY_ONLY.replace("P4/mmm", "'P 1'")
    out = post_process({"result": [{"id": "mp-1", "gen": 0, "cif": p1}]})
    assert out["result"][0]["id"] == "mp-1"
    assert out["result"][0]["gen"] == 0
    assert out["result"][0]["cif"] == p1.replace(ATOM_PROPS_BLOCK, "")

    # Any other space group gets its full operations first.
    cif = post_process(
        {"result": [{"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY}]}
    )["result"][0]["cif"]
    symmetry_loop = cif.split("_symmetry_equiv_pos_as_xyz\n")[1].split("loop_")[0]
    stated_ops = [line.split("'")[1] for line in symmetry_loop.split("\n") if line]
    assert stated_ops == [op.as_xyz_str() for op in SpaceGroup("P4/mmm").symmetry_ops]
    assert "Cs Cs0 1 0.0000 0.0000 0.0000" in cif
    assert "_cell_length_c 4.8000" in cif
    # Everything outside the properties block and the symmetry loop is kept.
    head, _, tail = CIF_IDENTITY_ONLY.partition("loop_\n_symmetry_equiv_pos_site_id")
    assert cif.startswith(head.replace(ATOM_PROPS_BLOCK, ""))
    assert cif.endswith(
        "_atom_site_type_symbol" + tail.partition("_atom_site_type_symbol")[2]
    )


def test_is_valid():
    assert is_valid(SI_CIF)
    assert not is_valid(SI_CIF.replace("data_Si8", "data_Ge8"))
    assert not is_valid(SI_CIF.replace("5.4300", "2.0000"))
    assert not is_valid(
        SI_CIF.replace("_cell_angle_alpha 90.0000", "_cell_angle_alpha 5.0000")
    )
    # A symbol written with a space, "P 1", matches the "P1" the symmetry
    # analyzer reports; "P -1" does not.
    assert is_valid(SI_P1_CIF)
    assert not is_valid(SI_P1_CIF.replace("'P 1'", "'P -1'"))


def test_valid_rate(tmp_path):
    gt_file_path = _write_csv(tmp_path / "test.csv", [("mp-1", CIF_P4_MMM)])
    metrics = CrystaLLMMetric(gt_file_path)(
        [
            {"id": "mp-1", "gen": 0, "cif": CIF_IDENTITY_ONLY},
            {"id": "mp-1", "gen": 1, "cif": "not a CIF"},
        ]
    )
    assert metrics["n_valid"] == 1
    assert metrics["n_total"] == 2
    assert metrics["valid_rate"] == pytest.approx(0.5)
    duplicate_ids = _write_csv(
        tmp_path / "duplicate.csv",
        [(i, CIF_P4_MMM) for i in ["mp-1", "mp-2", "mp-1"]],
    )
    with pytest.raises(ValueError, match="mp-1"):
        CrystaLLMMetric(duplicate_ids)
    unsafe_id = _write_csv(tmp_path / "unsafe.csv", [("mp/1", CIF_P4_MMM)])
    with pytest.raises(ValueError, match="mp/1"):
        CrystaLLMMetric(unsafe_id)


def test_match_rate(tmp_path):
    gt_file_path = _write_csv(
        tmp_path / "test.csv", [("mp-1", CIF_P4_MMM), ("mp-2", CIF_P4_MMM)]
    )
    metric = CrystaLLMMetric(gt_file_path)
    results = [
        {"id": "mp-1", "gen": 0, "cif": CIF_P4_MMM},
        {"id": "mp-1", "gen": 1, "cif": CIF_OTHER_COMPOSITION},
        {"id": "mp-2", "gen": 0, "cif": CIF_OTHER_COMPOSITION},
    ]
    # The same structure matches with RMSD 0; another composition does not.
    metrics = metric(results[:1])
    assert metrics["match_rate"] == pytest.approx(1.0)
    assert metrics["n_matched"] == 1
    assert metrics["rms_dist"] == pytest.approx(0.0, abs=1e-6)
    metrics = metric([results[2]])
    assert metrics["match_rate"] == pytest.approx(0.0)
    assert metrics["n_matched"] == 0
    assert metrics["rms_dist"] is None
    # One match among the generations of an id is enough for that id.
    metrics = metric(results)
    assert metrics["match_rate"] == pytest.approx(0.5)
    assert metrics["n_matched"] == 1
    assert metrics["rms_dist"] == pytest.approx(0.0, abs=1e-6)


def test_is_valid_structure_sorts_elements_alphabetically():
    # smact's Pauling test depends on the order of the elements: sorting the
    # symbols alphabetically accepts BaSnNO2. Ordering the
    # same composition by atomic number rejects it.
    structure = Structure(
        Lattice.cubic(6.0),
        ["Ba", "Sn", "N", "O"],
        [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
    )
    assert is_valid_structure(structure)


def test_built_from_config(tmp_path):
    sample = load_config()["Sample"]

    transform = build_post_transforms(sample["post_transforms"])
    processed = transform(
        {
            "result": [
                {"id": "mp-1", "gen": gen, "cif": CIF_IDENTITY_ONLY} for gen in range(2)
            ]
        }
    )["result"]
    assert [item["gen"] for item in processed] == [0, 1]
    for item in processed:
        assert "_atom_type_symbol" not in item["cif"]
        assert "'-x, -y, -z'" in item["cif"]

    metrics_cfg = sample["metrics"]
    metrics_cfg["__init_params__"]["gt_file_path"] = _write_csv(
        tmp_path / "test.csv", [("mp-1", CIF_P4_MMM)]
    )
    metrics = build_metric(metrics_cfg)(
        [{"id": "mp-1", "gen": gen, "cif": CIF_P4_MMM} for gen in range(2)]
    )
    assert metrics["valid_rate"] == pytest.approx(1.0)
    assert metrics["match_rate"] == pytest.approx(1.0)


def test_ground_truth_taken_from_the_data_package(tmp_path, monkeypatch):
    package = tmp_path / "perov_5_tokens" / "perov_5_tokens"
    package.mkdir(parents=True)
    _write_csv(package / "test.csv", [("mp-1", CIF_P4_MMM)])
    monkeypatch.setattr(
        download,
        "get_datasets_path_from_url",
        lambda url, md5sum=None: str(tmp_path / "perov_5_tokens") + osp.sep,
    )

    metric = CrystaLLMMetric("./data/perov_5_tokens/test.csv")

    assert metric.gt_file_path == str(package / "test.csv")
