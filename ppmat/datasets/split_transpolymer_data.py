# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold


def split_transpolymer_csv(input_csv: Path, output_dir: Path) -> None:
    """Export the historical TransPolymer five-fold split of a single CSV."""
    data = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    n_splits = 5
    if len(data) < n_splits:
        raise ValueError(f"Expected at least {n_splits} data rows, got {len(data)}.")

    output_dir.mkdir(parents=True, exist_ok=False)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=1)
    for fold, (train_indices, val_indices) in enumerate(splitter.split(data), start=1):
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir()
        data.iloc[train_indices].to_csv(fold_dir / "train.csv", index=False)
        data.iloc[val_indices].to_csv(fold_dir / "val.csv", index=False)
        print(f"{fold_dir}: {len(train_indices)} train, {len(val_indices)} val")


def main() -> None:
    parser = argparse.ArgumentParser(description=split_transpolymer_csv.__doc__)
    parser.add_argument("--input-csv", type=Path, required=True, help="Source CSV file.")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for the fold CSVs."
    )
    args = parser.parse_args()
    try:
        split_transpolymer_csv(args.input_csv, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
