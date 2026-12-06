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

"""Tests for the CrystaLLM CIF tokenizer."""

import inspect

import pytest

from ppmat.models.crystallm.tokenizer import ATOMS
from ppmat.models.crystallm.tokenizer import DIGITS
from ppmat.models.crystallm.tokenizer import EXTENDED_KEYWORDS
from ppmat.models.crystallm.tokenizer import KEYWORDS
from ppmat.models.crystallm.tokenizer import SYMBOLS
from ppmat.models.crystallm.tokenizer import UNK_TOKEN
from ppmat.models.crystallm.tokenizer import CIFTokenizer

SPACE_GROUPS = ["Pm", "P1", "Pm-3m", "Pmn2_1", "I4/m"]

CIF_NP_CO = inspect.cleandoc(
    """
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
)

CIF_NA_P = inspect.cleandoc(
    """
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
)


def make_tokens(space_groups=SPACE_GROUPS):
    """Build the vocabulary order: atoms, digits, keywords, symbols, space
    groups, then the unknown token."""
    return (
        list(ATOMS)
        + list(DIGITS)
        + list(KEYWORDS)
        + list(EXTENDED_KEYWORDS)
        + list(SYMBOLS)
        + list(space_groups)
        + [UNK_TOKEN]
    )


@pytest.fixture
def tokenizer():
    return CIFTokenizer(make_tokens())


def test_tokenize_cif(tokenizer):
    tokens = tokenizer.tokenize_cif(CIF_NP_CO)
    assert tokens == [
        "data_",
        "Np",
        "1",
        "Co",
        "3",
        "\n",
        "loop_",
        "\n",
        "_atom_type_symbol",
        "\n",
        "_atom_type_electronegativity",
        "\n",
        "Pm",
        " ",
        "1",
        ".",
        "1",
        "3",
        "0",
        "0",
        "\n",
        "Co",
        " ",
        "1",
        ".",
        "8",
        "8",
        "0",
        "0",
        "\n",
        "_symmetry_space_group_name_H-M",
        " ",
        "Pm_sg",
        "\n",
        "_chemical_formula_structural",
        " ",
        "Pm",
        "Co",
        "3",
        "\n",
        "_chemical_formula_sum",
        " ",
        "'",
        "Pm",
        "1",
        " ",
        "Co",
        "3",
        "'",
        "\n",
        "loop_",
        "\n",
        "_atom_site_type_symbol",
        "\n",
        "_atom_site_label",
        "\n",
        "_atom_site_symmetry_multiplicity",
        "\n",
        "Pm",
        " ",
        "Pm",
        "0",
        " ",
        "1",
        "\n",
        "Co",
        " ",
        "Co",
        "1",
        " ",
        "3",
    ]


def test_tokenize_cif_atoms_like_spacegroup(tokenizer):
    tokens = tokenizer.tokenize_cif(CIF_NA_P)
    assert tokens == [
        "data_",
        "Na",
        "1",
        "P",
        "1",
        "\n",
        "loop_",
        "\n",
        "_atom_type_symbol",
        "\n",
        "_atom_type_electronegativity",
        "\n",
        "Na",
        " ",
        "1",
        ".",
        "1",
        "3",
        "0",
        "0",
        "\n",
        "P",
        " ",
        "1",
        ".",
        "8",
        "8",
        "0",
        "0",
        "\n",
        "_symmetry_space_group_name_H-M",
        " ",
        "P1_sg",
        "\n",
        "_chemical_formula_structural",
        " ",
        "Na",
        "P",
        "\n",
        "_chemical_formula_sum",
        " ",
        "'",
        "Na",
        "1",
        " ",
        "P",
        "1",
        "'",
        "\n",
        "loop_",
        "\n",
        "_atom_site_type_symbol",
        "\n",
        "_atom_site_label",
        "\n",
        "_atom_site_symmetry_multiplicity",
        "\n",
        "Na",
        " ",
        "Na",
        "0",
        " ",
        "1",
        "\n",
        "P",
        " ",
        "P",
        "1",
        " ",
        "1",
    ]


def test_tokenize_cif_space_group(tokenizer):
    for line, symbol in [
        ("_symmetry_space_group_name_H-M Pm-3m", "Pm-3m"),
        ("_symmetry_space_group_name_H-M Pm-3m", "Pm-3m"),
        ("_symmetry_space_group_name_H-M Pmn2_1", "Pmn2_1"),
        ("_symmetry_space_group_name_H-M I4/m", "I4/m"),
        ("_symmetry_space_group_name_H-M P1", "P1"),
    ]:
        tokens = tokenizer.tokenize_cif(line + "\n")
        assert tokens == ["_symmetry_space_group_name_H-M", " ", f"{symbol}_sg", "\n"]


def test_encode_decode(tokenizer):
    tokens = tokenizer.tokenize_cif(CIF_NP_CO)
    encoded = tokenizer.encode(tokens)

    assert len(encoded) == len(tokens)

    for i, token_id in enumerate(encoded):
        if tokens[i] == "Pm_sg":
            assert token_id != tokenizer.token_to_id["Pm"]
            assert tokenizer.id_to_token[token_id] == "Pm"
        else:
            assert tokenizer.id_to_token[token_id] == tokens[i]

    assert tokenizer.decode(encoded) == CIF_NP_CO


def test_encode_decode_atoms_like_spacegroup(tokenizer):
    tokens = tokenizer.tokenize_cif(CIF_NA_P)
    encoded = tokenizer.encode(tokens)

    assert len(encoded) == len(tokens)

    for i, token_id in enumerate(encoded):
        if tokens[i] == "P1_sg":
            assert tokenizer.id_to_token[token_id] == "P1"
        else:
            assert tokenizer.id_to_token[token_id] == tokens[i]

    assert tokenizer.decode(encoded) == CIF_NA_P


def test_unknown_token_falls_back(tokenizer):
    tokens = tokenizer.tokenize_cif("data_Qq1\n")
    assert tokens == ["data_", "<unk>", "\n"]

    unk_id = tokenizer.token_to_id[UNK_TOKEN]
    assert unk_id == len(make_tokens()) - 1
    assert tokenizer.encode(tokens) == [
        tokenizer.token_to_id["data_"],
        unk_id,
        tokenizer.token_to_id["\n"],
    ]
    assert tokenizer.encode(["Si", "?"]) == [tokenizer.token_to_id["Si"], unk_id]
    assert tokenizer.decode([unk_id]) == UNK_TOKEN


def test_vocab_package_and_token_list_are_equivalent():
    tokens = make_tokens()
    vocab = {
        "token": {"type": "token", "num_embeddings": len(tokens), "tokens": tokens}
    }
    from_package = CIFTokenizer(vocab)
    from_list = CIFTokenizer(tokens)

    ids = from_package.encode(from_package.tokenize_cif(CIF_NA_P))
    assert ids == from_list.encode(from_list.tokenize_cif(CIF_NA_P))
    assert from_package.decode(ids) == CIF_NA_P


def test_space_group_look_alike_of_atom():
    """'Pm' is both an atom and a space group; the full vocabulary carries it
    twice, and only the second one is tagged as a space group."""
    tokens = make_tokens(["Pm", "P1"])
    tokenizer = CIFTokenizer(tokens)
    sg_pms = [i for i, token in enumerate(tokens) if token == "Pm"]
    assert len(sg_pms) == 2
    assert tokenizer.space_groups == ["Pm", "P1"]
    assert tokenizer.token_to_id["Pm"] == sg_pms[0]
    assert tokenizer.encode(["Pm", "Pm_sg"]) == sg_pms
    assert tokenizer.decode(sg_pms) == "PmPm"


def test_invalid_vocab():
    with pytest.raises(TypeError):
        CIFTokenizer(None)
    with pytest.raises(ValueError):
        CIFTokenizer(make_tokens()[:-1])  # no unknown token
    with pytest.raises(ValueError):
        CIFTokenizer(["Pm"])  # space group look-alike only, no unknown token
    with pytest.raises(ValueError):
        CIFTokenizer(
            list(ATOMS) + list(DIGITS) + list(KEYWORDS) + [UNK_TOKEN]
        )  # no space group
