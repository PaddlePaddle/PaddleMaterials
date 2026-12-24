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
import zipfile

import numpy as np
import pandas as pd
import pytest

from ppmat.datasets import split_binary_activity_data as split
from ppmat.datasets.binarymixture_dataset import BinaryActivityDataset
from ppmat.vocab import build_vocab


@pytest.fixture
def archive(tmp_path, monkeypatch):
    build_vocab("gegnn_binary_activity")
    pd.DataFrame(
        {
            "solv1": ["A"] * 10,
            "solv2": ["B"] * 10,
            "solv1_smiles": ["O"] * 10,
            "solv2_smiles": ["CO"] * 10,
            "solv1_x": np.linspace(0, 1, 10),
            "solv1_gamma": range(10),
            "solv2_gamma": range(10),
            "tpsa_binary_avg": [0] * 5 + [1] * 5,
        }
    ).to_csv(tmp_path / split.SOURCE, index=False)
    pd.DataFrame(
        {"solvent_id": ["A", "B", "C"], "smiles_can": ["O", "CO", "CC"]}
    ).to_csv(tmp_path / split.SOLVENTS, index=False)
    pd.DataFrame(
        {
            "SMILES_x": ["O", "CO", "CC", "CC"],
            "SMILES_y": ["CO", "O", "O", "O"],
            "x(1)": [0.5, 0.5, 0.0, 1.0],
            "ln_gamma_1": [1, 2, 3, 4],
            "ln_gamma_2": [5, 6, 7, 8],
        }
    ).to_csv(tmp_path / split.EXTRA, index=False)

    def cached_file(url, checksum):
        name = url.rsplit("/", 1)[-1]
        assert checksum == split.MD5[name]
        return str(tmp_path / name)

    monkeypatch.setattr(split.download, "get_datasets_path_from_url", cached_file)
    return split.prepare_dataset(tmp_path)


def test_archive_layout_and_folds(archive):
    root = archive.parent / "binary_activity"
    with zipfile.ZipFile(archive) as package:
        assert package.namelist()[0] == "binary_activity/"
        assert len(package.namelist()) == 19
        assert package.testzip() is None
    data = pd.read_csv(root / "all.csv")
    checksum = hashlib.sha256((root / "all.csv").read_bytes()).hexdigest()
    held_out = []
    for fold in range(5):
        directory = root / f"fold_{fold}"
        manifest = json.loads((directory / "split.json").read_text())
        assert manifest["source_sha256"] == checksum
        assert manifest["fold"] == fold
        assert manifest["counts"] == {"train": 8, "val": 2}
        assert not set(manifest["train_indices"]).intersection(manifest["val_indices"])
        held_out.extend(manifest["val_indices"])
        for role in ("train", "val"):
            pd.testing.assert_frame_equal(
                pd.read_csv(directory / f"{role}.csv"),
                data.iloc[manifest[f"{role}_indices"]].reset_index(drop=True),
            )
    assert sorted(held_out) == list(range(len(data)))


def test_archive_does_not_overwrite_local_data(archive):
    with pytest.raises(FileExistsError):
        split.prepare_dataset(archive.parent)


def test_extra_data_excludes_seen_pairs_in_either_order(archive):
    test = pd.read_csv(archive.parent / "binary_activity/test.csv")
    assert test["solv1"].tolist() == ["C", "C"]
    assert test["solv2"].tolist() == ["A", "A"]
    assert test["solv1_x"].tolist() == [0.0, 1.0]
    assert test[["solv1_gamma", "solv2_gamma"]].values.tolist() == [[3, 7], [4, 8]]


@pytest.mark.parametrize(
    "path", [None, "fold_0/train.csv", "fold_4/val.csv", "test.csv"]
)
def test_archive_download_preserves_fold_path(archive, monkeypatch, path):
    def cached_archive(url, md5sum):
        assert url.endswith("/binary_activity.zip")
        assert md5sum == BinaryActivityDataset.md5
        return str(archive.parent)

    monkeypatch.setattr(split.download, "get_datasets_path_from_url", cached_archive)
    monkeypatch.chdir(archive.parent)
    dataset = BinaryActivityDataset(
        path=path,
        vocab=build_vocab("gegnn_binary_activity"),
        property_names=["solv1_gamma", "solv2_gamma"],
    )
    expected = archive.parent / "binary_activity" / (path or "all.csv")
    assert dataset.path == str(expected)
    np.testing.assert_array_equal(
        dataset[0]["gamma"],
        pd.read_csv(expected).loc[0, dataset.property_names].to_numpy(dtype=float),
    )
