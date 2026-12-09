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

from __future__ import annotations

import paddle
from paddle.jit.sot import psdb

from .native_training import Linear
from .native_training import SiLU


class _LayerNorm(paddle.nn.LayerNorm):
    """Use composite operations for correct CPU input gradients."""

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        if self.training:
            # Preserve native reduction/backward ordering near zero gradients.
            # Message passing and adjacent tensor subgraphs still use CINN.
            psdb.fallback(recursive=True)
        axes = tuple(range(-len(self._normalized_shape), 0))
        centered = x - x.mean(axis=axes, keepdim=True)
        variance = centered.square().mean(axis=axes, keepdim=True)
        normalized = centered * paddle.rsqrt(variance + self._epsilon)
        return normalized * self.weight + self.bias


class RadialMLP(paddle.nn.Layer):
    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        layers = []
        for index, (in_features, out_features) in enumerate(
            zip(channels[:-1], channels[1:])
        ):
            layers.append(Linear(in_features, out_features, bias_attr=True))
            if index < len(channels) - 2:
                layers.extend(
                    [
                        _LayerNorm(out_features),
                        SiLU(),
                    ]
                )
        self.layers = paddle.nn.Sequential(*layers)

    def forward(self, features: paddle.Tensor) -> paddle.Tensor:
        if self.training:
            psdb.fallback(recursive=True)
        return self.layers(features)
