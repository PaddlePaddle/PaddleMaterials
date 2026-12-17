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

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ppmat.datasets.binarymixture_dataset import BinaryMixtureDataset
from ppmat.datasets.split_binary_activity_data import prepare_splits
from ppmat.datasets.split_binary_activity_data import split_binary_activity
from ppmat.vocab import build_vocab


def activity_records():
    rows = []
    for group in range(3):
        for pair in range(5):
            for x in [0.2, 0.5, 0.8]:
                rows.append(
                    {
                        "solv1": f"A{group}_{pair}",
                        "solv2": "B",
                        "solv1_x": x,
                        "tpsa_binary_avg": group,
                        "solv1_gamma": 0.1,
                        "solv2_gamma": -0.2,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("mode", ["comp_inter", "system_extra"])
def test_reference_folds_partition_data_and_are_reproducible(mode):
    data = activity_records()
    held_out = []
    for fold in range(5):
        train, val = split_binary_activity(data, mode=mode, fold=fold)
        repeated = split_binary_activity(data, mode=mode, fold=fold)
        np.testing.assert_array_equal(train, repeated[0])
        np.testing.assert_array_equal(val, repeated[1])
        assert not set(train).intersection(val)
        assert sorted([*train, *val]) == list(range(len(data)))
        assert len(val) == 9
        assert set(data.iloc[val].tpsa_binary_avg) == {0, 1, 2}
        if mode == "system_extra":
            assert not set(
                zip(data.iloc[train].solv1, data.iloc[train].solv2)
            ).intersection(zip(data.iloc[val].solv1, data.iloc[val].solv2))
        held_out.extend(val)
    assert sorted(held_out) == list(range(len(data)))


def test_manifest_reconstructs_saved_rows_and_protects_existing_files():
    with tempfile.TemporaryDirectory() as root:
        source = Path(root) / "source.csv"
        output = Path(root) / "fold_0"
        data = activity_records()
        data.to_csv(source, index=False)
        result = prepare_splits(source, output)
        manifest = json.loads((output / "split.json").read_text())
        assert (
            manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        )
        assert manifest["counts"] == {"train": 36, "val": 9}
        pd.testing.assert_frame_equal(
            pd.read_csv(output / "train.csv"),
            data.iloc[result["train_indices"]].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(output / "val.csv"),
            data.iloc[result["val_indices"]].reset_index(drop=True),
        )
        before = (output / "train.csv").read_bytes()
        with pytest.raises(FileExistsError):
            prepare_splits(source, output, seed=42)
        assert (output / "train.csv").read_bytes() == before


@pytest.mark.parametrize("fold", [-1, 5])
def test_invalid_fold_is_rejected(fold):
    with pytest.raises(ValueError, match="fold"):
        split_binary_activity(activity_records(), fold=fold)


def test_missing_split_files_can_be_restored_without_overwriting(tmp_path):
    source = tmp_path / "source.csv"
    output = tmp_path / "fold_0"
    activity_records().to_csv(source, index=False)
    prepare_splits(source, output)
    before = {path.name: path.read_bytes() for path in output.iterdir()}

    (output / "val.csv").unlink()
    prepare_splits(source, output, reuse_existing=True)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before

    (output / "val.csv").unlink()
    with pytest.raises(FileExistsError, match="differs"):
        prepare_splits(source, output, seed=42, reuse_existing=True)
    assert not (output / "val.csv").exists()
    assert (output / "train.csv").read_bytes() == before["train.csv"]


def test_extra_data_excludes_seen_pairs_in_either_order(tmp_path):
    pd.DataFrame({"solv1_smiles": ["O"], "solv2_smiles": ["CO"]}).to_csv(
        tmp_path / "output_binary_with_inf_all.csv", index=False
    )
    metadata = tmp_path / "solvent_list.csv"
    pd.DataFrame({"solvent_id": [1, 2, 3], "smiles_can": ["O", "CO", "CC"]}).to_csv(
        metadata, index=False
    )
    path = tmp_path / BinaryMixtureDataset.extra_file
    pd.DataFrame(
        {
            "SMILES_x": ["O", "CO", "CC", "CC"],
            "SMILES_y": ["CO", "O", "O", "O"],
            "x(1)": [0.5, 0.5, 0.0, 1.0],
            "ln_gamma_1": [1, 2, 3, 4],
            "ln_gamma_2": [5, 6, 7, 8],
        }
    ).to_csv(path, index=False)
    dataset = BinaryMixtureDataset(
        path=str(path),
        solvent_list_path=str(metadata),
        vocab=build_vocab("gegnn_binary_activity"),
    )
    assert len(dataset) == 2
    assert dataset.solvent_ids == [3, 1]
    np.testing.assert_array_equal(dataset.compositions, [0, 1])
    np.testing.assert_array_equal(dataset[0]["gamma"], [3, 7])
    np.testing.assert_array_equal(dataset[1]["gamma"], [4, 8])


def test_default_download_uses_shared_dataset_directory(tmp_path, monkeypatch):
    from ppmat.utils import download

    vocab = build_vocab("gegnn_binary_activity")
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "datasets"
    cache.mkdir()
    source = cache / "output_binary_with_inf_all.csv"
    records = activity_records()
    records["solv1"] = "A"
    records.to_csv(source, index=False)
    pd.DataFrame({"solvent_id": ["A", "B"], "smiles_can": ["O", "CC"]}).to_csv(
        cache / "solvent_list.csv", index=False
    )

    def cached_file(url, md5sum):
        name = url.rsplit("/", 1)[-1]
        assert md5sum == BinaryMixtureDataset.md5[name]
        return str(cache / name)

    monkeypatch.setattr(download, "get_datasets_path_from_url", cached_file)
    root = Path("data/binary_activity")
    for role in ("train", "val"):
        dataset = BinaryMixtureDataset(
            path=str(root / "fold_0" / f"{role}.csv"),
            split_cfg={"input_path": str(root / source.name)},
            vocab=vocab,
        )
        assert (
            Path(dataset.path) == cache / "binary_activity" / "fold_0" / f"{role}.csv"
        )
        assert Path(dataset.solvent_list_path) == cache / "solvent_list.csv"
    assert not root.exists()

    # An unrelated local CSV must not override the shared default.
    root.mkdir(parents=True)
    (root / source.name).write_text("unrelated data")
    for dataset in (
        BinaryMixtureDataset(vocab=vocab),
        BinaryMixtureDataset(path=None, vocab=vocab),
    ):
        assert Path(dataset.path) == source
        assert len(dataset) == len(records)
        assert dataset[0]["g1"].num_nodes == 1
    with pytest.raises(ValueError, match="split_cfg"):
        BinaryMixtureDataset(split_cfg={"input_path": str(source)})
