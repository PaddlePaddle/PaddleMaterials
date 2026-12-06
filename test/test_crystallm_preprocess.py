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

"""Tests for the CrystaLLM preprocessing chain of custom CIF data."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ppmat.vocab
from ppmat.datasets import CIFTokenDataset
from ppmat.models.crystallm.preprocess import augment_cif
from ppmat.models.crystallm.preprocess import clean_cif
from ppmat.models.crystallm.preprocess import preprocess_cifs
from ppmat.models.crystallm.preprocess import symmetrize_cif
from ppmat.models.crystallm.preprocess import tokenize_cifs
from ppmat.models.crystallm.tokenizer import ATOMS
from ppmat.models.crystallm.tokenizer import DIGITS
from ppmat.models.crystallm.tokenizer import EXTENDED_KEYWORDS
from ppmat.models.crystallm.tokenizer import KEYWORDS
from ppmat.models.crystallm.tokenizer import SYMBOLS
from ppmat.models.crystallm.tokenizer import UNK_TOKEN
from ppmat.models.crystallm.tokenizer import CIFTokenizer
from ppmat.utils import download
from ppmat.vocab import build_vocab

DATA_TOKEN_ID = 124
BLOCK_SIZE = 32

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

# The first CIF with its formula units set to zero.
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


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
    """Build the vocabulary locally, in the order of the tokenizer: atoms,
    digits, keywords, symbols, the space groups of these CIFs, then the
    unknown token."""

    tokens = (
        list(ATOMS)
        + list(DIGITS)
        + list(KEYWORDS)
        + list(EXTENDED_KEYWORDS)
        + list(SYMBOLS)
        + ["Pmm2", "P4/mmm"]
        + [UNK_TOKEN]
    )
    assert tokens[DATA_TOKEN_ID] == "data_"
    vocab_path = tmp_path_factory.mktemp("vocab") / "crystallm_cif.json"
    vocab_path.write_text(
        json.dumps(
            {
                "token": {
                    "type": "token",
                    "num_embeddings": len(tokens),
                    "tokens": tokens,
                }
            }
        ),
        encoding="utf-8",
    )

    def local_path(url, md5sum=None):
        return str(vocab_path)

    ppmat.vocab._build_vocab_from_name.cache_clear()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(download, "get_datasets_path_from_url", local_path)
        yield build_vocab("crystallm_cif")
    ppmat.vocab._build_vocab_from_name.cache_clear()


@pytest.fixture(scope="module")
def tokenizer(vocab):
    return CIFTokenizer(vocab)


def single_spaces(text):
    return re.sub(r"[ \t]+", " ", text)


def test_symmetrize_cif_finds_the_space_group():
    result = symmetrize_cif(CIF_TI_OS_N_O_F_P1)

    lines = result.splitlines()
    assert lines[:2] == ["# generated using pymatgen", "data_TiOsNOF"]
    assert lines[2].split()[-1] == "Pmm2"
    assert result.count("'x, y, z'") == 1
    assert "'x, -y, z'" in result
    assert "-0.39078906" not in result


def test_augment_cif():
    result = augment_cif(CIF_TI_OS_N_O_F)
    # The atom-type block is indented as written by pymatgen.
    lines = [line.strip() for line in result.splitlines()]

    for line in AUGMENTED_LINES:
        assert line in lines
    # Only the identity operation is left.
    assert [line for line in lines if "'x" in line] == ["1  'x, y, z'"]
    assert "'-x, -y, z'" not in result
    assert "# generated using pymatgen" in result
    assert lines.index("_atom_type_symbol") < lines.index(
        "_symmetry_space_group_name_H-M   Pmm2"
    )


def test_augment_cif_keeps_short_numbers():
    result = augment_cif(CIF_TI_OS_N_O_F)
    assert "_symmetry_Int_Tables_number   25" in result
    assert "_cell_formula_units_Z   1" in result


@pytest.mark.parametrize("cif", [CIF_ZERO_Z, "not a cif"])
def test_augment_cif_rejects_unusable_cif(cif):
    with pytest.raises(ValueError):
        augment_cif(cif)


def test_clean_cif():
    text = (
        "data_x\n\n  # a comment\n  _cell_length_a  4.0  \n# generated using pymatgen\n"
    )

    assert clean_cif(text) == "data_x\n_cell_length_a  4.0\n\n"


def test_preprocess_cifs_skips_failures():
    results = preprocess_cifs([CIF_TI_OS_N_O_F, CIF_ZERO_Z, "not a cif"])

    assert len(results) == 3
    assert results[0] == clean_cif(augment_cif(CIF_TI_OS_N_O_F))
    assert results[1:] == [None, None]


def test_tokenize_cifs_round_trip(tokenizer):
    cifs = [CIF_TI_OS_N_O_F, CIF_TL_RU_O2_F]
    cleaned = preprocess_cifs(cifs)
    tokens, starts = tokenize_cifs(cleaned, tokenizer)

    assert tokens.dtype == np.uint16
    assert starts.dtype == np.int64
    assert tokens[0] == DATA_TOKEN_ID
    lengths = [len(tokenizer.encode(tokenizer.tokenize_cif(cif))) for cif in cleaned]
    assert starts.tolist() == [0, lengths[0]]
    # No separator is inserted: the stream is the concatenation.
    assert len(tokens) == sum(lengths)
    assert tokens[lengths[0]] == DATA_TOKEN_ID

    decoded = tokenizer.decode(tokens.tolist())
    assert decoded == "".join(single_spaces(cif) for cif in cleaned)
    assert decoded.startswith("data_Ti1Os1N1O1F1\nloop_\n_atom_type_symbol\n")
    assert decoded.count("\n\n") == 2
    assert "<unk>" not in decoded


def test_tokenize_cifs_starts(tokenizer):
    tokens, starts = tokenize_cifs(
        preprocess_cifs([CIF_TI_OS_N_O_F, CIF_TL_RU_O2_F]), tokenizer
    )

    np.testing.assert_array_equal(tokens[starts], DATA_TOKEN_ID)
    assert np.flatnonzero(tokens == DATA_TOKEN_ID).tolist() == [0, int(starts[1])]


def test_tokenize_cifs_requires_a_data_block(tokenizer):
    tokens, starts = tokenize_cifs(["data_x\n"], tokenizer)
    assert starts.tolist() == [0]

    with pytest.raises(ValueError, match="data_"):
        tokenize_cifs(["loop_\n_atom_type_symbol\n"], tokenizer)


def _write_csv(path, rows):
    frame = pd.DataFrame(rows, columns=["material_id", "cif"])
    frame.to_csv(path, index=False)
    return path


def test_token_dataset_converts_csv_and_caches(tmp_path, vocab, tokenizer):
    csv_path = _write_csv(
        tmp_path / "custom.csv",
        [
            {"material_id": 3961, "cif": CIF_TI_OS_N_O_F},
            {"material_id": 11922, "cif": CIF_TL_RU_O2_F},
        ],
    )
    cache_path = tmp_path / "custom_cache"
    dataset = CIFTokenDataset(
        str(csv_path), block_size=BLOCK_SIZE, length=5, vocab=vocab
    )

    tokens_file = cache_path / "tokens.bin"
    starts_file = cache_path / "starts.npy"
    assert tokens_file.exists() and starts_file.exists()

    tokens = np.fromfile(tokens_file, dtype=np.uint16)
    expected, expected_starts = tokenize_cifs(
        preprocess_cifs([CIF_TI_OS_N_O_F, CIF_TL_RU_O2_F]), tokenizer
    )
    np.testing.assert_array_equal(tokens, expected)
    np.testing.assert_array_equal(np.load(starts_file), expected_starts)
    np.testing.assert_array_equal(dataset.starts, expected_starts)
    assert dataset.data_token_id == DATA_TOKEN_ID
    assert len(dataset) == 5
    for i in range(5):
        sample = dataset[i]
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
    np.testing.assert_array_equal(np.asarray(from_bin.data), np.asarray(dataset.data))
    np.testing.assert_array_equal(from_bin.starts, dataset.starts)
    assert from_bin.data_token_id == dataset.data_token_id


def test_token_dataset_reads_the_cache(tmp_path, vocab):
    csv_path = _write_csv(
        tmp_path / "custom.csv", [{"material_id": 3961, "cif": CIF_TI_OS_N_O_F}]
    )
    first = CIFTokenDataset(str(csv_path), block_size=BLOCK_SIZE, vocab=vocab)
    cache_path = Path(first.cache_path)
    stream = np.fromfile(cache_path / "tokens.bin", dtype=np.uint16)

    # The CSV is gone: the cache alone must serve the dataset.
    csv_path.unlink()
    second = CIFTokenDataset(str(csv_path), block_size=BLOCK_SIZE)

    assert second.cache_path == first.cache_path
    np.testing.assert_array_equal(np.asarray(second.data), stream)
    np.testing.assert_array_equal(second.starts, first.starts)
    assert second.path == str(cache_path / "tokens.bin")


@pytest.mark.parametrize(
    "rows",
    [
        [{"material_id": 3961}],
        [{"id": 3961, "cif": CIF_TI_OS_N_O_F}],
    ],
)
def test_token_dataset_requires_csv_columns(tmp_path, rows):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="column"):
        CIFTokenDataset(str(csv_path), block_size=BLOCK_SIZE)
    assert not (tmp_path / "bad_cache" / "tokens.bin").exists()


def test_token_dataset_reports_a_csv_without_usable_cif(tmp_path, vocab):
    csv_path = _write_csv(
        tmp_path / "empty.csv", [{"material_id": 1, "cif": CIF_ZERO_Z}]
    )
    with pytest.raises(ValueError, match="no CIF"):
        CIFTokenDataset(str(csv_path), block_size=BLOCK_SIZE, vocab=vocab)
