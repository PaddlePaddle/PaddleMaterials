# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ragged polymer records with numeric arrays; no PyTorch/PyG runtime dependency."""

from pathlib import Path

import numpy as np
import paddle


class PolyConFMDataset(paddle.io.Dataset):
    """Each line of the manifest names one polymer NPZ relative to the manifest."""

    def __init__(self, path, property_name="target", training=False):
        super().__init__()
        manifest = Path(path)
        self.paths = [
            manifest.parent / line.strip()
            for line in manifest.read_text().splitlines()
            if line.strip()
        ]
        self.property_name = property_name
        self.training = training
        if not self.paths:
            raise ValueError(f"Empty polymer manifest: {path}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index], allow_pickle=False) as data:
            record = dict(data)
        if "coords" in record and record["coords"].ndim == 4:
            # Evaluation uses the mean prediction across conformers (see sampling CLI);
            # the training loader draws one conformer per epoch visit.
            count = len(record["coords"])
            if self.training:
                record["coords"] = record["coords"][np.random.randint(count)]
        item = {"record": record}
        if "target" in record:
            item[self.property_name] = np.asarray(
                record.pop("target"), dtype="float32"
            ).reshape(1)
        return item


class PolyConFMCollator:
    def __call__(self, samples):
        keys = set(samples[0]) - {"record"}
        if any(set(s) - {"record"} != keys for s in samples):
            raise ValueError(
                "Labeled and unlabeled polymer samples cannot share a batch"
            )
        batch = {
            key: paddle.to_tensor(np.stack([s[key] for s in samples])) for key in keys
        }
        batch["records"] = [
            {k: paddle.to_tensor(v) for k, v in s["record"].items()} for s in samples
        ]
        return batch
