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

"""Extract representations of known conformers with the released pretraining weights."""

import math

import paddle
from paddle import nn

from ppmat.models.polyconfm.pretrained_encoder import PretrainedPolymerEncoder


def _frame_projection(input_width, output_width):
    return nn.Sequential(
        nn.Linear(input_width, output_width),
        nn.ReLU(),
        nn.Linear(output_width, output_width),
        nn.ReLU(),
        nn.Linear(output_width, output_width),
        nn.LayerNorm(output_width),
    )


class _FrameConditioner(nn.Layer):
    """Published node and pair features for the input to the rigid-frame network."""

    def __init__(self):
        super().__init__()
        self.node_embedder = _frame_projection(32 + 32 + 768, 256)
        self.edge_embedder = _frame_projection(32 + 32 + 32, 128)
        bands = paddle.arange(16, dtype="float32")
        self.register_buffer("index_scale", 2056 ** (bands / 16), persistable=False)
        self.register_buffer(
            "time_scale", paddle.exp(-math.log(10000) * bands / 15), persistable=False
        )

    def index_features(self, indices):
        angles = indices.astype("float32").unsqueeze(-1) * math.pi / self.index_scale
        return paddle.concat([angles.sin(), angles.cos()], axis=-1)

    def forward(self, seq_idx, time, context):
        units = context.shape[1]
        angles = time[:, None] * 10000 * self.time_scale
        time_features = paddle.concat([angles.sin(), angles.cos()], axis=-1)
        time_features = time_features[:, None, :].expand([-1, units, -1])
        nodes = paddle.concat(
            [time_features, self.index_features(seq_idx), context], axis=-1
        )
        offsets = seq_idx[:, :, None] - seq_idx[:, None, :]
        pairs = paddle.concat(
            [
                time_features[:, :, None, :].expand([-1, -1, units, -1]),
                time_features[:, None, :, :].expand([-1, units, -1, -1]),
                self.index_features(offsets),
            ],
            axis=-1,
        )
        return self.node_embedder(nodes), self.edge_embedder(pairs)


class PretrainedPolyConFMFeatures(PretrainedPolymerEncoder):
    """Pretrained representations for observed repeat-unit geometries."""

    task = "features"

    def __init__(self):
        super().__init__()
        self.frame_embedding_layer = _FrameConditioner()

    def frame_condition(self, unit_embeddings, time, seq_idx=None):
        """Build node [B,R,256] and pair [B,R,R,128] features for B conformers.

        unit_embeddings has shape [R,768] or [B,R,768]. Supply a scalar
        diffusion time or one time per conformer. Positions default to 1..R.
        """
        context = unit_embeddings
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context.ndim != 3 or context.shape[-1] != 768:
            raise ValueError("Expected [R,768] or [B,R,768] unit embeddings")
        batch, units, _ = context.shape
        if seq_idx is None:
            seq_idx = paddle.arange(1, units + 1, dtype="int64").expand([batch, -1])
        if list(seq_idx.shape) != [batch, units]:
            raise ValueError("seq_idx must contain one position per unit and conformer")
        times = paddle.to_tensor(time, dtype="float32").reshape([-1])
        if times.shape[0] == 1:
            times = times.expand([batch])
        if times.shape[0] != batch:
            raise ValueError("Supply a scalar diffusion time or one time per conformer")
        nodes, pairs = self.frame_embedding_layer(seq_idx, times, context)
        return {"node_embeddings": nodes, "pair_embeddings": pairs}

    @paddle.no_grad()
    def sample(self, record, num_atoms=None):
        """Preserve each geometry in [R,A,3] or [C,R,A,3] numeric coordinates."""
        if "coords" not in record:
            raise ValueError("Feature extraction requires known conformer coords")
        coords = record["coords"]
        if coords.ndim == 3:
            units = self.encode_units(record, coords)
        elif coords.ndim == 4 and coords.shape[0]:
            units = paddle.stack([self.encode_units(record, c) for c in coords])
        else:
            raise ValueError("coords must have shape [R,A,3] or [C,R,A,3]")
        return {"unit_embeddings": units, "chain_embedding": units.mean(axis=-2)}
