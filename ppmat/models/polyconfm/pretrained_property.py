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

"""Property regression using native Paddle and the authors' fold-1 weights."""

import paddle
from paddle import nn
from paddle.nn import functional as F

from ppmat.models.polyconfm.pretrained_encoder import PretrainedPolymerEncoder

# Label normalization in the authors' property task for the released heads.
PROPERTY_STATS = {
    "Egc": (4.523056519156519, 1.5609125115915392),
    "Egb": (4.247908749999999, 1.9480088440998657),
    "Eea": (2.3071345108695653, 1.0876226021491733),
    "Ei": (6.268143783783784, 0.9900736990459043),
    "Xc": (36.65307914023256, 23.733336526779983),
    "EPS": (4.586439790575916, 1.1178658122169747),
    "Nc": (1.9472968586387436, 0.24005882032381717),
    "Eat": (-5.938385009765625, 0.36132267117500305),
}


class _RegressionHead(nn.Layer):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(768, 768)
        self.out_proj = nn.Linear(768, 1)

    def forward(self, x):
        return self.out_proj(paddle.tanh(self.dense(x)))


class PretrainedPolyConFMProperty(PretrainedPolymerEncoder):
    """One released property head; outputs are in the original target's units."""

    task = "property"

    def __init__(self, property_name):
        if property_name not in PROPERTY_STATS:
            raise ValueError(f"Unknown published PolyConFM property: {property_name}")
        super().__init__()
        self.property_name = property_name
        self.head_name = f"dataset_{property_name}_fold_1"
        self.classification_heads = nn.LayerDict({self.head_name: _RegressionHead()})
        self.mean, self.std = PROPERTY_STATS[property_name]

    def normalized_value(self, record, buffer_size=None):
        coords = record["coords"]
        conformers = coords.unsqueeze(0) if coords.ndim == 3 else coords
        head = self.classification_heads[self.head_name]
        return paddle.stack(
            [
                head(self.encode_units(record, c, buffer_size).mean(0))
                for c in conformers
            ]
        ).mean(0)

    def forward(self, batch):
        records = batch["records"]
        count = max(min(int(r["num_units"].item()) for r in records) // 4, 1)
        values = paddle.stack([self.normalized_value(r, count) for r in records])
        result = {"pred_dict": {"target": values * self.std + self.mean}}
        if "target" in batch:
            target = (batch["target"].reshape(values.shape) - self.mean) / self.std
            result["loss_dict"] = {"loss": F.mse_loss(values, target)}
        return result

    @paddle.no_grad()
    def sample(self, record, num_atoms=None):
        return {"target": self.normalized_value(record) * self.std + self.mean}
