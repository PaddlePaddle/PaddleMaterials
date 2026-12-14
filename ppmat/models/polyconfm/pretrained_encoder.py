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

"""Architecture of the inference encoder in the published PolyConFM checkpoints."""

import math

import paddle
from paddle import nn
from paddle.nn import functional as F


def checkpoint_mapping(model):
    """Map each persistent Paddle tensor to its upstream name and linear layout."""
    layers = dict(model.named_sublayers())
    result = {}
    for target in model.state_dict():
        layer_name, _, field = target.rpartition(".")
        layer = layers.get(layer_name)
        source = target
        if isinstance(layer, nn.BatchNorm1D) and field in ("_mean", "_variance"):
            stat = {"_mean": "running_mean", "_variance": "running_var"}[field]
            source = layer_name + "." + stat
        result[target] = (source, isinstance(layer, nn.Linear) and field == "weight")
    return result


class _GraphConv(nn.Layer):
    def __init__(self):
        super().__init__()
        self.edge_embedding1 = nn.Embedding(5, 300)
        self.edge_embedding2 = nn.Embedding(3, 300)
        self.mlp = nn.Sequential(nn.Linear(300, 600), nn.ReLU(), nn.Linear(600, 300))

    def forward(self, h, edge_attr, source, destination):
        messages = (
            h[source]
            + self.edge_embedding1(edge_attr[:, 0])
            + self.edge_embedding2(edge_attr[:, 1])
        )
        aggregate = paddle.scatter_nd_add(
            paddle.zeros_like(h), destination.unsqueeze(-1), messages
        )
        return self.mlp(aggregate)


class _GraphEncoder(nn.Layer):
    def __init__(self):
        super().__init__()
        self.x_embedding1 = nn.Embedding(119, 300)
        self.x_embedding2 = nn.Embedding(3, 300)
        self.gnns = nn.LayerList([_GraphConv() for _ in range(5)])
        self.batch_norms = nn.LayerList([nn.BatchNorm1D(300) for _ in range(5)])
        self.feat_lin = nn.Linear(300, 512)
        self.out_lin = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256)
        )

    def forward(self, record):
        x = record["graph_x"]
        nodes = paddle.arange(x.shape[0], dtype="int64")
        loops = paddle.stack([paddle.full_like(nodes, 4), paddle.zeros_like(nodes)], -1)
        edge_attr = paddle.concat([record["edge_attr"], loops], 0)
        source, destination = [
            paddle.concat([edges, nodes]) for edges in record["edge_index"].unbind(0)
        ]
        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        for i, (conv, norm) in enumerate(zip(self.gnns, self.batch_norms)):
            h = norm(conv(h, edge_attr, source, destination))
            if i < len(self.gnns) - 1:
                h = F.relu(h)
        return self.out_lin(self.feat_lin(h.mean(0)))


class _Gaussian(nn.Layer):
    def __init__(self):
        super().__init__()
        self.means = nn.Embedding(1, 128)
        self.stds = nn.Embedding(1, 128)
        self.mul = nn.Embedding(31 * 31, 1)
        self.bias = nn.Embedding(31 * 31, 1)

    def forward(self, distances, pair_types):
        x = distances.unsqueeze(-1) * self.mul(pair_types) + self.bias(pair_types)
        std = self.stds.weight.abs() + 1e-5
        return paddle.exp(-0.5 * ((x - self.means.weight) / std).square()) / (
            math.sqrt(2 * 3.14159) * std
        )


class _DistanceProjection(nn.Layer):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(128, 128)
        self.linear2 = nn.Linear(128, 64)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


class _SelfAttention(nn.Layer):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.in_proj = nn.Linear(width, width * 3)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x, bias):
        batch, length, width = x.shape
        dim = width // self.heads
        q, k, v = [
            part.reshape([batch, length, self.heads, dim]).transpose([0, 2, 1, 3])
            for part in self.in_proj(x).chunk(3, axis=-1)
        ]
        logits = paddle.matmul(q * dim**-0.5, k, transpose_y=True) + bias
        attn = F.dropout(F.softmax(logits, axis=-1), 0.1, training=self.training)
        y = paddle.matmul(attn, v).transpose([0, 2, 1, 3]).reshape(x.shape)
        return self.out_proj(y), logits


class _EncoderLayer(nn.Layer):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attn = _SelfAttention(width, heads)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        self.final_layer_norm = nn.LayerNorm(width)

    def forward(self, x, bias):
        update, logits = self.self_attn(self.self_attn_layer_norm(x), bias)
        x = x + F.dropout(update, 0.1, training=self.training)
        update = self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x + F.dropout(update, 0.1, training=self.training), logits


class _Encoder(nn.Layer):
    def __init__(self, width, heads, depth, relative_bias=False):
        super().__init__()
        self.emb_layer_norm = nn.LayerNorm(width)
        self.layers = nn.LayerList([_EncoderLayer(width, heads) for _ in range(depth)])
        self.final_layer_norm = nn.LayerNorm(width)
        self.relative_attention_bias = (
            nn.Embedding(32, heads) if relative_bias else None
        )

    def position_bias(self, length):
        pos = paddle.arange(length, dtype="int64")
        distance = pos.unsqueeze(0) - pos.unsqueeze(1)
        absolute = distance.abs()
        large = 8 + paddle.ceil(
            paddle.log(absolute.clip(min=8).astype("float32") / 8)
            * (7 / math.log(127 / 8))
        ).astype("int64")
        bucket = paddle.where(absolute < 8, absolute, large.clip(max=15))
        index = 15 + distance.sign() * bucket
        return self.relative_attention_bias(index).transpose([2, 0, 1]).unsqueeze(0)

    def forward(self, x, bias=None):
        x = F.dropout(self.emb_layer_norm(x), 0.1, training=self.training)
        pair_encoder = self.relative_attention_bias is None
        if not pair_encoder:
            bias = (
                self.position_bias(x.shape[1])
                if bias is None
                else self.position_bias(x.shape[1]) + bias
            )
        for layer in self.layers:
            x, logits = layer(x, bias)
            if pair_encoder:
                # Uni-Mol carries the unnormalized attention scores into the next layer.
                bias = logits
        return self.final_layer_norm(x)


def mix_positions(x):
    """The authors rotate the input sequence once, before MAR attention."""
    width = x.shape[-1]
    rate = 1.0 / (10000.0 ** (paddle.arange(0, width, 2, dtype=x.dtype) / width))
    angle = paddle.arange(x.shape[1], dtype=x.dtype)[:, None] * rate
    factors = paddle.stack([angle.sin(), angle.cos()], axis=-1).reshape([-1, width])
    reordered = paddle.concat([x[..., 1::2], x[..., ::2]], axis=-1)
    return x * factors + reordered * factors


class PretrainedPolymerEncoder(nn.Layer):
    """Shared graph, atom and MAR encoders for the authors' released models."""

    def __init__(self):
        super().__init__()
        self.whole_pyg_encoder = _GraphEncoder()
        self.embed_tokens = nn.Embedding(31, 512, padding_idx=0)
        self.gbf = _Gaussian()
        self.gbf_proj = _DistanceProjection()
        self.repeat_unit_encoder = _Encoder(512, 64, 15)
        self.mar_z_proj = nn.Linear(768, 768)
        self.mar_class_embedding_proj = nn.Linear(768, 768)
        self.mar_z_proj_ln = nn.LayerNorm(768, epsilon=1e-6)
        self.mar_encoder = _Encoder(768, 12, 6, relative_bias=True)
        self.mar_encoder_norm = nn.LayerNorm(768, epsilon=1e-6)
        self.mar_fake_latent = self.create_parameter([1, 768])
        # Atomic numbers in the exact order of the published dict.txt, after
        # [PAD], [CLS], [SEP] and [UNK]. Unlisted elements map to [UNK].
        elements = (
            6,
            7,
            8,
            16,
            1,
            17,
            9,
            35,
            53,
            14,
            15,
            5,
            11,
            19,
            13,
            20,
            50,
            33,
            80,
            26,
            30,
            24,
            34,
            64,
            79,
            3,
        )
        lookup = [3] * 119
        for index, number in enumerate(elements, start=4):
            lookup[number] = index
        self.register_buffer(
            "token_lookup", paddle.to_tensor(lookup), persistable=False
        )

    def set_state_dict(self, state_dict, use_structured_name=True):
        expected = self.state_dict()
        if not use_structured_name:
            expected = {tensor.name: tensor for tensor in expected.values()}
        missing = sorted(set(expected) - set(state_dict))
        extra = sorted(set(state_dict) - set(expected))
        incompatible = []
        for key in expected.keys() & state_dict.keys():
            value = state_dict[key]
            if not paddle.is_tensor(value):
                incompatible.append(f"{key}: expected a Paddle tensor")
                continue
            expected_dtype = str(expected[key].dtype).removeprefix("paddle.")
            actual_dtype = str(value.dtype).removeprefix("paddle.")
            if tuple(expected[key].shape) != tuple(value.shape):
                incompatible.append(
                    f"{key}: expected shape {list(expected[key].shape)}, "
                    f"got {list(value.shape)}"
                )
            elif expected_dtype != actual_dtype:
                incompatible.append(
                    f"{key}: expected dtype {expected_dtype}, got {actual_dtype}"
                )
        if missing or extra or incompatible:
            raise ValueError(
                "Incompatible released PolyConFM checkpoint: "
                f"missing={missing}, unexpected={extra}, incompatible={incompatible}"
            )
        return super().set_state_dict(
            state_dict, use_structured_name=use_structured_name
        )

    def graph_features(self, record):
        return self.whole_pyg_encoder(record)

    def local_features(self, atoms, coords):
        """Encode complete units, omitting batch padding which is masked upstream."""
        tokens = self.token_lookup[atoms]
        tokens = paddle.concat(
            [paddle.ones([1], "int64"), tokens, paddle.full([1], 2, "int64")]
        )
        centered = coords - coords.mean(axis=1, keepdim=True)
        zero = paddle.zeros_like(centered[:, :1])
        centers = paddle.concat([zero, centered, zero], axis=1)
        d = paddle.linalg.norm(centers.unsqueeze(1) - centers.unsqueeze(2), axis=-1)
        types = tokens[:, None] * 31 + tokens[None, :]
        bias = self.gbf_proj(self.gbf(d, types)).transpose([0, 3, 1, 2])
        emb = self.embed_tokens(tokens).unsqueeze(0).expand([coords.shape[0], -1, -1])
        return self.repeat_unit_encoder(emb, bias)[:, 0, :]

    def encode_units(self, record, coords, buffer_size=None):
        local = self.local_features(record["atoms"], coords)
        graph = self.graph_features(record).unsqueeze(0).expand([coords.shape[0], -1])
        units = self.mar_z_proj(paddle.concat([local, graph], axis=-1))
        cond = self.mar_class_embedding_proj(record["psmi_rep"].reshape([1, -1]))
        if self.training:
            cond = paddle.where(paddle.rand([1]) < 0.1, self.mar_fake_latent, cond)
        count = max(coords.shape[0] // 4, 1) if buffer_size is None else buffer_size
        x = paddle.concat([cond.expand([count, -1]), units]).unsqueeze(0)
        x = self.mar_z_proj_ln(mix_positions(x))
        return self.mar_encoder_norm(self.mar_encoder(x))[0, count:, :]
