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

"""Conditional categorical diffusion over the atom and bond types of a repeat unit."""

import math

import paddle
from paddle import nn
from paddle.nn import functional as F


def symmetric(matrix):
    upper = paddle.triu(matrix, diagonal=1)
    return upper + upper.transpose([1, 0])


def draw(prob):
    samples = paddle.multinomial(prob.reshape([-1, prob.shape[-1]]), 1)
    return samples.reshape(prob.shape[:-1])


class DesignHead(nn.Layer):
    def __init__(
        self,
        width,
        heads,
        depth,
        steps,
        atom_classes,
        condition_dim,
        atom_prior,
        bond_prior,
    ):
        super().__init__()
        self.steps = steps
        self.atom_classes = atom_classes
        for name, values, size in [
            ("atom_prior", atom_prior, atom_classes),
            ("bond_prior", bond_prior, 5),
        ]:
            if values is None:
                values = [1.0] * size
            if len(values) != size or any(v < 0 for v in values) or not sum(values) > 0:
                raise ValueError(f"Invalid {name} categorical probabilities")
            prior = paddle.to_tensor(values, dtype="float32").clip(min=1e-8)
            self.register_buffer(name, prior / prior.sum())
        self.atom = nn.Embedding(atom_classes, width)
        self.bond = nn.Embedding(5, width)
        self.condition = nn.Linear(condition_dim, width)
        self.unconditional = self.create_parameter([width])
        self.time = nn.Linear(1, width)
        self.layers = nn.LayerList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    width * 4,
                    dropout=0,
                    activation="gelu",
                    normalize_before=True,
                )
                for _ in range(depth)
            ]
        )
        self.atom_out = nn.Linear(width, atom_classes)
        self.bond_out = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 5)
        )

    def retention(self, step):
        if step == self.steps:
            return 0.0
        return math.cos(math.pi * step / (2 * self.steps)) ** 2

    def forward(self, atoms, edges, condition, context, step, unconditional=False):
        time = paddle.full([1], step / self.steps, dtype=context.dtype)
        missing = ~paddle.isfinite(condition).all()
        dropped = (paddle.rand([]) < 0.01) if self.training else False
        use_null = missing | paddle.to_tensor(unconditional) | paddle.to_tensor(dropped)
        cond = paddle.where(
            use_null, self.unconditional, self.condition(paddle.nan_to_num(condition))
        )
        bias = cond + self.time(time) + context
        bonds = self.bond(edges)
        h = self.atom(atoms) + bias
        for layer in self.layers:
            # Pass bond-conditioned neighbour messages as well as node self-attention.
            msg = (
                (bonds + h.unsqueeze(0)) * (edges != 0).astype(h.dtype).unsqueeze(-1)
            ).sum(1)
            degree = (edges != 0).sum(1, keepdim=True).clip(min=1)
            h = layer((h + msg / degree.astype(h.dtype)).unsqueeze(0))[0]
        pair = h[:, None, :] + h[None, :, :]
        return self.atom_out(h), self.bond_out(paddle.concat([pair, bonds], axis=-1))

    def loss(self, record, context):
        atoms, bonds = record["design_atoms"], record["design_bonds"]
        step = int(paddle.randint(1, self.steps + 1, [1]).item())
        keep = self.retention(step)
        noisy_atoms = paddle.where(
            paddle.rand(atoms.shape) < keep,
            atoms,
            draw(self.atom_prior.expand([*atoms.shape, -1])),
        )
        noisy_bonds = symmetric(
            paddle.where(
                paddle.rand(bonds.shape) < keep,
                bonds,
                draw(self.bond_prior.expand([*bonds.shape, -1])),
            )
        )
        node_logits, edge_logits = self(
            noisy_atoms, noisy_bonds, record["condition"], context, step
        )
        mask = paddle.triu(paddle.ones(bonds.shape), diagonal=1).astype("bool")
        edge_loss = (
            F.cross_entropy(edge_logits[mask], bonds[mask])
            if atoms.shape[0] > 1
            else edge_logits.sum() * 0
        )
        return F.cross_entropy(node_logits, atoms) + 10 * edge_loss

    def reverse(self, logits, current, step, marginal):
        """Marginalize q(x_{t-1}|x_t,x_0) over the denoiser distribution."""
        classes = logits.shape[-1]
        prev, now = self.retention(step - 1), self.retention(step)
        onehot = F.one_hot(current, classes).astype(logits.dtype)
        mass = marginal[current].unsqueeze(-1)
        weights = F.softmax(logits, axis=-1) / (now * onehot + (1 - now) * mass)
        prior = prev * weights + (1 - prev) * weights.sum(-1, keepdim=True) * marginal
        likelihood = now / prev * onehot + (1 - now / prev) * mass
        prob = prior * likelihood
        return draw(prob / prob.sum(-1, keepdim=True))

    def sample(self, record, context, count):
        atoms = draw(self.atom_prior.expand([count, -1]))
        bonds = symmetric(draw(self.bond_prior.expand([count, count, -1])))
        for step in range(self.steps, 0, -1):
            a, b = self(atoms, bonds, record["condition"], context, step)
            null_a, null_b = self(
                atoms, bonds, record["condition"], context, step, unconditional=True
            )
            a = null_a + 2.0 * (a - null_a)
            b = null_b + 2.0 * (b - null_b)
            atoms = self.reverse(a, atoms, step, self.atom_prior)
            bonds = symmetric(self.reverse(b, bonds, step, self.bond_prior))
        return {"atom_types": atoms, "bond_types": bonds}
