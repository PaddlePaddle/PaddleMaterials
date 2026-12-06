import collections
import json
import os.path as osp
import zipfile

import numpy as np
import pytest

import ppmat.vocab
from ppmat.datasets import CIFPromptDataset
from ppmat.datasets import CIFTokenDataset
from ppmat.datasets import build_dataloader
from ppmat.utils import download
from ppmat.vocab import VOCAB_MD5_REGISTRY
from ppmat.vocab import build_vocab

DATA_TOKEN_ID = 124
BLOCK_SIZE = 16


def _write_tokens(path, tokens):
    np.array(tokens, dtype=np.uint16).tofile(path)


def _write_token_stream(tmp_path, starts, num_tokens):
    """Build a token stream whose only ``data_`` tokens sit at ``starts``."""
    tokens = np.arange(num_tokens, dtype=np.uint16)
    tokens[tokens == DATA_TOKEN_ID] = 7
    tokens[starts] = DATA_TOKEN_ID
    _write_tokens(tmp_path / "train.bin", tokens)
    return tokens


def _window_start(tokens, input_ids):
    matches = np.flatnonzero(tokens[: len(tokens) - BLOCK_SIZE + 1] == input_ids[0])
    for begin in matches:
        if np.array_equal(tokens[begin : begin + BLOCK_SIZE], input_ids):
            return int(begin)
    raise AssertionError("window not found in the token stream")


@pytest.fixture
def empty_vocab_cache():
    """Drop the cached vocabulary before and after the test."""

    ppmat.vocab._build_vocab_from_name.cache_clear()
    yield
    ppmat.vocab._build_vocab_from_name.cache_clear()


def test_vocab_is_registered(empty_vocab_cache, monkeypatch, tmp_path):
    tokens = ["<unk>", "<pad>"] + [f"tok{i}" for i in range(369)]
    tokens[DATA_TOKEN_ID] = "data_"
    vocab_file = tmp_path / "crystallm_cif.json"
    vocab_file.write_text(
        json.dumps(
            {"token": {"type": "token", "num_embeddings": 371, "tokens": tokens}}
        )
    )

    def fake_download(url, md5sum=None):
        assert url == (
            "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/"
            "crystallm_cif.json"
        )
        assert md5sum == VOCAB_MD5_REGISTRY["crystallm_cif"]
        return str(vocab_file)

    monkeypatch.setattr(
        "ppmat.vocab.download.get_datasets_path_from_url", fake_download
    )
    vocab = build_vocab("crystallm_cif")
    assert vocab["token"]["token_to_id"]["data_"] == DATA_TOKEN_ID
    assert vocab["token"]["id_to_token"][DATA_TOKEN_ID] == "data_"
    assert len(vocab["token"]["tokens"]) == 371
    assert len(VOCAB_MD5_REGISTRY["crystallm_cif"]) == 32


def test_token_dataset_class_attributes():
    assert CIFTokenDataset.name == "perov_5_tokens"
    assert CIFTokenDataset.url.endswith("/datasets/perov_5_tokens/perov_5_tokens.zip")


def test_token_dataset_windows_and_labels(tmp_path):
    tokens = _write_token_stream(tmp_path, starts=[3], num_tokens=40)
    tokens[4 : 3 + BLOCK_SIZE + 1] = np.arange(300, 300 + BLOCK_SIZE)
    tokens[3] = DATA_TOKEN_ID
    _write_tokens(tmp_path / "train.bin", tokens)
    dataset = CIFTokenDataset(tmp_path / "train.bin", block_size=BLOCK_SIZE, length=3)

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


def test_token_dataset_filters_out_of_range_starts(tmp_path):
    starts = [3, 40, 90, 120]
    _write_token_stream(tmp_path, starts=starts, num_tokens=130)
    dataset = CIFTokenDataset(tmp_path / "train.bin", block_size=BLOCK_SIZE)

    # 120 + 16 labels would reach past the end of the stream, so 3 starts remain.
    assert list(dataset.starts) == [3, 40, 90]


def test_token_dataset_cif_starts_are_drawn_with_replacement(tmp_path):
    starts = [3, 40, 90, 5, 8, 20, 60, 100, 110, 70]
    tokens = _write_token_stream(tmp_path, starts=starts, num_tokens=130)
    path = tmp_path / "train.bin"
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


def test_token_dataset_length(tmp_path):
    _write_token_stream(tmp_path, starts=[3, 40, 90], num_tokens=130)
    dataset = CIFTokenDataset(tmp_path / "train.bin", block_size=BLOCK_SIZE, length=5)
    assert len(dataset) == 5
    with pytest.raises(IndexError):
        dataset[5]
    # Without ``length`` an epoch covers every admissible start once.
    full = CIFTokenDataset(tmp_path / "train.bin", block_size=BLOCK_SIZE)
    assert len(full) == 3


def test_token_dataset_uniform_mode(tmp_path):
    np.random.seed(0)
    _write_tokens(tmp_path / "train.bin", np.arange(130))
    dataset = CIFTokenDataset(
        tmp_path / "train.bin", block_size=BLOCK_SIZE, length=200, start_mode="uniform"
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


def test_token_dataset_resolves_data_token_from_vocab(tmp_path):
    tokens = np.arange(130, dtype=np.uint16)
    tokens[9] = 7
    tokens[50] = 9
    _write_tokens(tmp_path / "train.bin", tokens)
    vocab = {"token": {"token_to_id": {"x": 0, "data_": 9}}}
    dataset = CIFTokenDataset(
        tmp_path / "train.bin", block_size=BLOCK_SIZE, length=4, vocab=vocab
    )
    assert list(dataset.starts) == [50]
    assert all(_window_start(tokens, dataset[i]["input_ids"]) == 50 for i in range(4))
    with pytest.raises(ValueError):
        CIFTokenDataset(
            tmp_path / "train.bin",
            block_size=BLOCK_SIZE,
            length=4,
            vocab={"token": {"token_to_id": {"x": 0}}},
        )


def test_token_dataset_invalid_arguments(tmp_path):
    path = tmp_path / "train.bin"
    _write_token_stream(tmp_path, starts=[3, 40, 90], num_tokens=130)
    with pytest.raises(ValueError):
        CIFTokenDataset(path, block_size=BLOCK_SIZE, start_mode="reverse")
        CIFTokenDataset(path, block_size=BLOCK_SIZE, length=0)
    with pytest.raises(ValueError):
        CIFTokenDataset(path, block_size=200)
    _write_tokens(path, np.arange(50))
    with pytest.raises(ValueError):
        CIFTokenDataset(path, block_size=BLOCK_SIZE, length=2)


def test_token_dataset_downloads_when_path_is_missing(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    package_dir = root / CIFTokenDataset.name
    package_dir.mkdir(parents=True)
    _write_token_stream(package_dir, starts=[3], num_tokens=40)
    calls = []

    def fake_download(url, md5sum=None):
        calls.append((url, md5sum))
        return str(root)

    monkeypatch.setattr(
        "ppmat.datasets.cif_token_dataset.download.get_datasets_path_from_url",
        fake_download,
    )
    dataset = CIFTokenDataset(
        tmp_path / "data" / "perov_5_tokens" / "train.bin",
        block_size=BLOCK_SIZE,
        length=2,
    )
    assert calls == [(CIFTokenDataset.url, CIFTokenDataset.md5)]
    assert dataset.path == str(package_dir / "train.bin")
    assert len(dataset.starts) == 1

    CIFTokenDataset(dataset.path, block_size=BLOCK_SIZE, length=2)
    assert len(calls) == 1


def test_token_dataset_through_dataloader(tmp_path):
    _write_token_stream(tmp_path, starts=[3, 40, 90], num_tokens=130)
    cfg = {
        "dataset": {
            "__class_name__": "CIFTokenDataset",
            "__init_params__": {
                "path": str(tmp_path / "train.bin"),
                "block_size": BLOCK_SIZE,
                "length": 4,
            },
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
    loader = build_dataloader(
        cfg, vocab={"token": {"token_to_id": {"data_": DATA_TOKEN_ID}}}
    )
    batches = list(loader)
    assert len(batches) == 2
    for batch in batches:
        assert tuple(batch["input_ids"].shape) == (2, BLOCK_SIZE)
        assert str(batch["input_ids"].dtype) == "paddle.int64"
        assert tuple(batch["labels"].shape) == (2, BLOCK_SIZE)
        np.testing.assert_array_equal(
            np.asarray(batch["labels"])[:, :-1], np.asarray(batch["input_ids"])[:, 1:]
        )
    assert [int(value) for value in batches[0]["id"]] == [0, 1]
    assert [int(value) for value in batches[1]["id"]] == [2, 3]


def _write_prompt_csv(path, rows, columns=("material_id", "cif")):
    lines = [",".join(columns)]
    for row in rows:
        values = []
        for value, column in zip(row, columns):
            if column == "cif":
                values.append('"' + value.replace('"', '""') + '"')
            else:
                values.append(str(value))
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n")


CIF_INDENTED_LAYOUT = (
    "# generated using pymatgen\n"
    "data_TiOsNOF\n"
    "_chemical_formula_structural   TiOsNOF\n"
    "loop_\n"
    " _symmetry_equiv_pos_as_xyz\n"
    "  'x, y, z'\n"
    "  _symmetry_space_group_name_H-M   'P 1'\n"
    "_cell_length_a   4.05\n"
)
CIF_PEROV_LAYOUT = (
    "data_TiOsNOF\n_symmetry_space_group_name_H-M   'P 1'\n_cell_length_a   4.05\n"
)


def test_prompt_dataset_first_line(tmp_path):
    csv_path = tmp_path / "test.csv"
    _write_prompt_csv(csv_path, [(3961, CIF_INDENTED_LAYOUT), (7, CIF_PEROV_LAYOUT)])
    dataset = CIFPromptDataset(str(csv_path))
    assert len(dataset) == 2
    assert dataset[0] == {"id": 3961, "prompt": "data_TiOsNOF\n"}
    assert dataset[1] == {"id": 7, "prompt": "data_TiOsNOF\n"}


@pytest.mark.parametrize(
    "cif, expected",
    [
        (
            CIF_INDENTED_LAYOUT,
            "data_TiOsNOF\n_chemical_formula_structural   TiOsNOF\nloop_\n"
            "_symmetry_equiv_pos_as_xyz\n'x, y, z'\n"
            "_symmetry_space_group_name_H-M   'P 1'\n",
        ),
        (CIF_PEROV_LAYOUT, "data_TiOsNOF\n_symmetry_space_group_name_H-M   'P 1'\n"),
    ],
)
def test_prompt_dataset_with_spacegroup(tmp_path, cif, expected):
    csv_path = tmp_path / "test.csv"
    _write_prompt_csv(csv_path, [(3961, cif)])
    dataset = CIFPromptDataset(str(csv_path), with_spacegroup=True)
    assert dataset[0] == {"id": 3961, "prompt": expected}


def test_prompt_dataset_unconditional(tmp_path):
    dataset = CIFPromptDataset(str(tmp_path / "missing.csv"), num_samples=3)
    assert len(dataset) == 3
    assert [dataset[i] for i in range(3)] == [
        {"id": "uncond_0", "prompt": "data_"},
        {"id": "uncond_1", "prompt": "data_"},
        {"id": "uncond_2", "prompt": "data_"},
    ]
    with pytest.raises(ValueError):
        CIFPromptDataset(
            str(tmp_path / "missing.csv"), num_samples=3, with_spacegroup=True
        )
    with pytest.raises(ValueError):
        CIFPromptDataset(str(tmp_path / "missing.csv"), num_samples=0)


def test_prompt_dataset_invalid_csv(tmp_path):
    csv_path = tmp_path / "test.csv"
    _write_prompt_csv(csv_path, [(3961, CIF_INDENTED_LAYOUT)], columns=("id", "cif"))
    with pytest.raises(ValueError):
        CIFPromptDataset(str(csv_path))
    _write_prompt_csv(csv_path, [(3961, "_cell_length_a 4.0\n")])
    with pytest.raises(ValueError):
        CIFPromptDataset(str(csv_path))
    _write_prompt_csv(csv_path, [(3961, "data_x\n_cell_length_a 4.0\n")])
    with pytest.raises(ValueError):
        CIFPromptDataset(str(csv_path), with_spacegroup=True)


def test_prompt_dataset_downloads_when_path_is_missing(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    package_dir = root / CIFPromptDataset.name
    package_dir.mkdir(parents=True)
    _write_prompt_csv(package_dir / "test.csv", [(3961, CIF_PEROV_LAYOUT)])
    calls = []

    def fake_download(url, md5sum=None):
        calls.append((url, md5sum))
        return str(root)

    monkeypatch.setattr(
        "ppmat.datasets.cif_prompt_dataset.download.get_datasets_path_from_url",
        fake_download,
    )
    dataset = CIFPromptDataset(str(tmp_path / "data" / "perov_5_tokens" / "test.csv"))
    assert calls == [(CIFPromptDataset.url, CIFPromptDataset.md5)]
    assert dataset.path == str(package_dir / "test.csv")
    assert dataset[0]["prompt"] == "data_TiOsNOF\n"

    CIFPromptDataset(dataset.path)
    assert len(calls) == 1


def test_prompt_dataset_through_dataloader(tmp_path):
    csv_path = tmp_path / "test.csv"
    _write_prompt_csv(csv_path, [(3961, CIF_INDENTED_LAYOUT), (7, CIF_PEROV_LAYOUT)])
    cfg = {
        "dataset": {
            "__class_name__": "CIFPromptDataset",
            "__init_params__": {"path": str(csv_path)},
        },
        "sampler": {
            "__class_name__": "BatchSampler",
            "__init_params__": {"batch_size": 2, "shuffle": False, "drop_last": False},
        },
        "loader": {"num_workers": 0, "use_shared_memory": False},
    }
    batch = next(
        iter(
            build_dataloader(
                cfg, vocab={"token": {"token_to_id": {"data_": DATA_TOKEN_ID}}}
            )
        )
    )
    assert batch["prompt"] == ["data_TiOsNOF\n", "data_TiOsNOF\n"]
    assert [int(value) for value in batch["id"]] == [3961, 7]


def test_package_layout_matches_download_convention(tmp_path):
    package = tmp_path / "perov_5_tokens.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("perov_5_tokens/", "")
        archive.writestr(
            "perov_5_tokens/train.bin", np.arange(20, dtype=np.uint16).tobytes()
        )

    # The suite locates an extracted package at ``cache/<package name>`` and the
    # datasets then append the package name and the file name.
    root = download._uncompress_file_zip(str(package))
    assert root == str(tmp_path / "perov_5_tokens") + osp.sep
    assert osp.join(root, CIFTokenDataset.name, "train.bin") == str(
        tmp_path / "perov_5_tokens" / "perov_5_tokens" / "train.bin"
    )
