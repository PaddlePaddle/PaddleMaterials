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

"""Polymer graph, local conformation and repeat-unit sequence encoders."""

import math

import paddle
from paddle import nn
from paddle.nn import functional as F


class ChainGraphEncoder(nn.Layer):
    def __init__(self, width, depth):
        super().__init__()
        self.elements = nn.Embedding(120, width)
        self.chirality = nn.Embedding(4, width)
        self.bond = nn.LayerList([nn.Embedding(6, width) for _ in range(depth)])
        self.direction = nn.LayerList([nn.Embedding(4, width) for _ in range(depth)])
        self.updates = nn.LayerList(
            [
                nn.Sequential(
                    nn.Linear(width, width * 2),
                    nn.ReLU(),
                    nn.Linear(width * 2, width),
                    nn.LayerNorm(width),
                )
                for _ in range(depth)
            ]
        )

    def forward(self, record):
        atoms, edges, bonds = (
            record[k] for k in ("graph_x", "edge_index", "edge_attr")
        )
        h = self.elements(atoms[:, 0]) + self.chirality(atoms[:, 1])
        src, dst = edges[0], edges[1]
        for bond, direction, update in zip(self.bond, self.direction, self.updates):
            messages = h[src] + bond(bonds[:, 0]) + direction(bonds[:, 1])
            summed = paddle.scatter_nd_add(h, dst.unsqueeze(-1), messages)
            h = F.relu(update(summed))
        return h.mean(axis=0)


class GeometryEncoder(nn.Layer):
    """Per-unit atom attention with a learned radial bias on every atom pair."""

    def __init__(self, width, heads, depth):
        super().__init__()
        self.elements = nn.Embedding(119, width)
        self.register_buffer("centres", paddle.linspace(0, 12, 32))
        self.distance_bias = nn.Sequential(
            nn.Linear(32, width), nn.GELU(), nn.Linear(width, heads)
        )
        self.layers = nn.LayerList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    width * 4,
                    dropout=0.0,
                    activation="gelu",
                    normalize_before=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, atoms, coords):
        # coords: repeat units x atoms x xyz. Each record has its own atom template.
        delta = coords.unsqueeze(2) - coords.unsqueeze(1)
        distance = paddle.sqrt(paddle.sum(delta**2, axis=-1) + 1e-12)
        radial = paddle.exp(-((distance.unsqueeze(-1) - self.centres) ** 2))
        bias = self.distance_bias(radial).transpose([0, 3, 1, 2])
        h = self.elements(atoms).unsqueeze(0).expand([coords.shape[0], -1, -1])
        for layer in self.layers:
            h = layer(h, src_mask=bias)
        return self.norm(h)


class PolymerEncoder(nn.Layer):
    def __init__(self, width, heads, depth, geometry_depth, graph_depth):
        super().__init__()
        if width % 2 or width % heads:
            raise ValueError("width must be even and divisible by heads")
        self.graph = ChainGraphEncoder(width, graph_depth)
        self.geometry = GeometryEncoder(width, heads, geometry_depth)
        self.condition = nn.Linear(768, width)
        self.project = nn.Linear(2 * width, width)
        self.mask_token = self.create_parameter([1, width])
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            normalize_before=True,
        )
        self.sequence = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width))
        self.register_buffer(
            "frequencies",
            paddle.exp(
                -math.log(10000) * paddle.arange(0, width, 2, dtype="float32") / width
            ),
        )

    def forward(self, record, coords, visible=None):
        local = self.geometry(record["atoms"], coords).mean(axis=1)
        if visible is not None:
            local = paddle.where(visible[:, None], local, self.mask_token)
        chain = self.graph(record).expand([local.shape[0], -1])
        units = self.project(paddle.concat([local, chain], axis=-1))
        angles = (
            paddle.arange(units.shape[0], dtype=units.dtype)[:, None] * self.frequencies
        )
        positions = paddle.stack([angles.sin(), angles.cos()], axis=-1).flatten(1)
        condition = self.condition(record["psmi_rep"].reshape([1, 768]))
        sequence = paddle.concat([condition, units + positions], axis=0)
        return self.sequence(sequence.unsqueeze(0))[0, 1:]
