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

"""Prepare the binaryGamma dataset and binary_activity.zip offline.

Run from the repository root with
`python -m ppmat.datasets.split_binary_activity_data --output_dir data`.
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ppmat.utils import download

URL = (
    "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
    "thermodynamic_data_of_binary_mixtures/"
)
SOURCE = "output_binary_with_inf_all.csv"
EXTRA = "output_binary_with_inf_all_extra.csv"
SOLVENTS = "solvent_list.csv"
MD5 = {
    SOURCE: "67c7b4112cb248c7284004bab14398a4",
    EXTRA: "4121021da4fd2e324568b6f64d10d9b9",
    SOLVENTS: "5fdb2e2295b327cd111cea5e19db9fcf",
}


def prepare_test_data(data, extra, solvents):
    """Keep compositions of solvent pairs absent from the full training source."""
    seen = {frozenset(pair) for pair in zip(data["solv1_smiles"], data["solv2_smiles"])}
    keep = [
        frozenset(pair) not in seen
        for pair in zip(extra["SMILES_x"], extra["SMILES_y"])
    ]
    test = extra.loc[keep].copy()
    ids = solvents.drop_duplicates("smiles_can").set_index("smiles_can")["solvent_id"]
    test["solv1"] = test["SMILES_x"].map(ids)
    test["solv2"] = test["SMILES_y"].map(ids)
    if test[["solv1", "solv2"]].isna().any().any():
        raise ValueError("Unknown solvent in the binaryGamma test set.")
    test = test.rename(
        columns={
            "x(1)": "solv1_x",
            "ln_gamma_1": "solv1_gamma",
            "ln_gamma_2": "solv2_gamma",
        }
    )
    return test[["solv1", "solv2", "solv1_x", "solv1_gamma", "solv2_gamma"]]


def prepare_dataset(output_dir):
    """Write the full dataset, test set and five composition folds."""
    root = Path(output_dir) / "binary_activity"
    archive = root.with_suffix(".zip")
    if root.exists() or archive.exists():
        raise FileExistsError(f"Use a new output directory: {output_dir}")
    files = {
        name: Path(download.get_datasets_path_from_url(URL + name, checksum))
        for name, checksum in MD5.items()
    }
    data = pd.read_csv(files[SOURCE], low_memory=False)
    test = prepare_test_data(
        data, pd.read_csv(files[EXTRA]), pd.read_csv(files[SOLVENTS])
    )
    root.mkdir(parents=True)
    shutil.copyfile(files[SOURCE], root / "all.csv")
    shutil.copyfile(files[SOLVENTS], root / SOLVENTS)
    test.to_csv(root / "test.csv", index=False)
    source_hash = hashlib.sha256(files[SOURCE].read_bytes()).hexdigest()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=2021)
    for fold, (train, val) in enumerate(splitter.split(data, data["tpsa_binary_avg"])):
        directory = root / f"fold_{fold}"
        directory.mkdir()
        data.iloc[train].to_csv(directory / "train.csv", index=False)
        data.iloc[val].to_csv(directory / "val.csv", index=False)
        manifest = {
            "source_file": "all.csv",
            "source_sha256": source_hash,
            "mode": "comp_inter",
            "fold": fold,
            "num_splits": splitter.n_splits,
            "seed": splitter.random_state,
            "counts": {"train": len(train), "val": len(val)},
            "train_indices": train.tolist(),
            "val_indices": val.tolist(),
        }
        (directory / "split.json").write_text(json.dumps(manifest) + "\n")

    # Fixed timestamps keep the checksum independent of the packaging date.
    with zipfile.ZipFile(archive, "x") as package:
        package.writestr(zipfile.ZipInfo("binary_activity/"), b"")
        for path in sorted(root.rglob("*")):
            if path.is_file():
                entry = zipfile.ZipInfo(path.relative_to(root.parent).as_posix())
                package.writestr(
                    entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED
                )
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="data")
    archive = prepare_dataset(parser.parse_args().output_dir)
    print(archive, hashlib.md5(archive.read_bytes()).hexdigest())
