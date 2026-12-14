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

"""Inference with the released PolyConFM O2/N2/CO2 design checkpoint."""

import json
import math
from pathlib import Path

import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ppmat.models.polyconfm.pretrained_encoder import PretrainedPolymerEncoder
from ppmat.models.polyconfm.pretrained_encoder import mix_positions

# The upstream loss slices the 118 atom classes to six active classes before
# indexing this table. Consequently class 0 is the first entry (He), not C.
_UPSTREAM_WEIGHT_TABLE = (4.003, 6.941, 9.012, 10.812, 12.011, 14.007)


def _adaptive(width, output):
    return nn.Sequential(nn.Linear(width, width), nn.Silu(), nn.Linear(width, output))


class _MLP(nn.Layer):
    def __init__(self, width, hidden, output):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, output)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _Attention(nn.Layer):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = nn.LayerNorm(self.dim)
        self.k_norm = nn.LayerNorm(self.dim)
        self.proj = nn.Linear(width, width)

    def forward(self, x, valid):
        b, n, width = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape([b, n, 3, self.heads, self.dim])
            .transpose([2, 0, 3, 1, 4])
            .unbind()
        )
        logits = paddle.matmul(self.q_norm(q), self.k_norm(k), transpose_y=True)
        logits = logits / math.sqrt(self.dim)
        allowed = valid[:, None, None, :] | ~valid[:, None, :, None]
        weights = F.softmax(
            paddle.where(allowed, logits, paddle.full_like(logits, -float("inf"))),
            axis=-1,
        )
        values = (weights @ v).transpose([0, 2, 1, 3]).reshape([b, n, width])
        return self.proj(values)


class _DesignBlock(nn.Layer):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = _Attention(width, heads)
        self.mlp = _MLP(width, 4 * width, width)
        self.adaLN_modulation = _adaptive(width, 6 * width)

    def forward(self, x, cond, valid):
        shifts = self.adaLN_modulation(cond).unsqueeze(1).chunk(6, axis=-1)
        h = F.layer_norm(self.attn(x, valid), [x.shape[-1]])
        x = x + shifts[2] * (h * (1 + shifts[1]) + shifts[0])
        h = F.layer_norm(self.mlp(x), [x.shape[-1]])
        return x + shifts[5] * (h * (1 + shifts[4]) + shifts[3])


class _Time(nn.Layer):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(256, width), nn.Silu(), nn.Linear(width, width)
        )

    def forward(self, time):
        freq = (-math.log(10000) * paddle.arange(128, dtype="float32") / 128).exp()
        angle = time.reshape([-1, 1]) * freq
        return self.mlp(paddle.concat([angle.cos(), angle.sin()], axis=-1))


class _Condition(nn.Layer):
    def __init__(self, size, width):
        super().__init__()
        self.embedding_drop = nn.Embedding(1, width)
        self.mlp = nn.Sequential(
            nn.Linear(size, width),
            nn.Softmax(axis=-1),
            nn.Linear(width, width, bias_attr=False),
        )

    def forward(self, labels, missing):
        if self.training:
            # The released configuration uses drop_condition=0.01. The same
            # force-drop decision is shared by all four condition embedders,
            # while each embedder draws its own training-time dropout mask.
            missing = missing | (paddle.rand(missing.shape) < 0.01)
        embedding = paddle.where(
            missing, self.embedding_drop.weight, self.mlp(paddle.nan_to_num(labels))
        )
        if self.training:
            embedding = embedding + paddle.randn(embedding.shape, dtype=embedding.dtype)
        return embedding


class _DesignOutput(nn.Layer):
    def __init__(self, width, size):
        super().__init__()
        self.xedecoder = _MLP(width, width, size)
        self.adaLN_modulation = _adaptive(width, 2 * size)

    def forward(self, hidden, cond):
        h = self.xedecoder(hidden)
        shift, scale = self.adaLN_modulation(cond).unsqueeze(1).chunk(2, axis=-1)
        return F.layer_norm(h, [h.shape[-1]]) * (1 + scale) + shift


class PublishedDesignDenoiser(nn.Layer):
    """Predict clean categorical graph logits for one published diffusion step."""

    def __init__(self, max_nodes=48, atom_classes=6, width=1152, heads=16, depth=6):
        super().__init__()
        self.max_nodes = max_nodes
        self.atom_classes = atom_classes
        size = atom_classes + 5 * max_nodes
        self.x_embedder = nn.Linear(size, width, bias_attr=False)
        self.t_embedder = _Time(width)
        self.y_embedding_list = nn.LayerList(
            [_Condition(n, width) for n in [2, 1, 1, 1]]
        )
        self.encoders = nn.LayerList([_DesignBlock(width, heads) for _ in range(depth)])
        self.out_layer = _DesignOutput(width, size)

    def forward(self, atoms, bonds, mask, labels, time, reference, unconditional=False):
        missing = paddle.isnan(labels.sum(axis=-1, keepdim=True))
        if unconditional:
            missing = paddle.ones_like(missing)
        labels = paddle.split(labels, [2, 1, 1, 1], axis=-1)
        prop = self.y_embedding_list[0](labels[0], missing)
        for layer, value in zip(self.y_embedding_list[1:], labels[1:]):
            prop = prop + layer(value, missing)
        cond = self.t_embedder(time) + prop + reference
        h = self.x_embedder(paddle.concat([atoms, bonds.flatten(2)], axis=-1))
        for layer in self.encoders:
            h = layer(h, cond, mask)
        delta = self.out_layer(h, cond)
        node = (atoms + delta[:, :, : self.atom_classes]) * mask.unsqueeze(-1).astype(
            atoms.dtype
        )
        edge = bonds + delta[:, :, self.atom_classes :].reshape(bonds.shape)
        diagonal = paddle.eye(self.max_nodes, dtype="int64").astype("bool")
        keep = (mask.unsqueeze(1) & mask.unsqueeze(2)) & ~diagonal
        return node, (edge + edge.transpose([0, 2, 1, 3])) * 0.5 * keep.unsqueeze(
            -1
        ).astype(bonds.dtype)


class PublishedDesignHead(nn.Layer):
    """Translated design head: consumes pooled 768-D reference embeddings."""

    def __init__(self):
        super().__init__()
        self.design_module_whole_condition = nn.Linear(768, 1152)
        self.design_module = nn.Layer()
        self.design_module.model = PublishedDesignDenoiser()
        self.design_module.noise_schedule = nn.Layer()
        angles = (np.linspace(0, 1, 502) + 0.008) * (np.pi / 2) / 1.008
        cumulative = np.cos(angles) ** 2
        betas = 1 - cumulative[1:] / cumulative[:-1]
        self.design_module.noise_schedule.register_buffer(
            "betas", paddle.to_tensor(betas, dtype="float32")
        )

    def forward(self, atoms, bonds, mask, labels, time, reference, unconditional=False):
        cond = self.design_module_whole_condition(reference)
        return self.design_module.model(
            atoms, bonds, mask, labels, time, cond, unconditional
        )

    @paddle.no_grad()
    def sample(self, reference, labels, metadata, num_atoms=None, guidance=2.0):
        """Sample one graph per pooled reference with the released schedule."""
        context = self.design_module_whole_condition(reference)
        return _sample_graphs(
            self.design_module, context, labels, metadata, num_atoms, guidance
        )


@paddle.no_grad()
def _sample_graphs(graph, context, labels, metadata, num_atoms, guidance):
    sampler = _DesignSampler(metadata, graph.noise_schedule.betas)
    batch = context.shape[0]
    if list(labels.shape) != [batch, 5]:
        raise ValueError("Expected five design conditions per reference")
    if num_atoms is None:
        counts = paddle.multinomial(sampler.node_counts, batch, replacement=True)
    else:
        counts = (
            paddle.to_tensor(num_atoms, dtype="int64").reshape([-1]).expand([batch])
        )
    if paddle.any((counts <= 0) | (counts > sampler.n)).item():
        raise ValueError("Requested graph size exceeds the training support")
    valid = paddle.arange(sampler.n)[None, :] < counts[:, None]
    x, e = sampler.initial(valid)
    for step in range(len(sampler.betas) - 1, 0, -1):
        t = paddle.full([batch, 1], step / (len(sampler.betas) - 1), dtype=x.dtype)
        factors = sampler.factors(x, e, step)
        pred = graph.model(x, e, valid, labels, t, context)
        px, pe = sampler.probabilities(*pred, factors)
        if guidance != 1:
            base = graph.model(x, e, valid, labels, t, context, True)
            bx, be = sampler.probabilities(*base, factors)
            px = sampler.guide(px, bx, guidance)
            pe = sampler.guide(pe, be, guidance)
        x, e = sampler.draw(px, pe, valid)
    return [
        {"atom_types": x[i, :n].argmax(-1), "bond_types": e[i, :n, :n].argmax(-1)}
        for i, n in enumerate(counts.tolist())
    ]


class _DesignSampler:
    def __init__(self, metadata, betas):
        self.n = metadata["max_node"]
        atoms = np.asarray(metadata["atom_type_dist"], dtype=np.float32)
        active = atoms > 0
        if self.n != 48 or active.sum() != 6 or len(metadata["active_atoms"]) != 6:
            raise ValueError("Expected metadata for the published O2-N2-CO2 checkpoint")
        atoms = atoms[active]
        edges = np.asarray(metadata["bond_type_dist"], dtype=np.float32)
        hist = np.asarray(metadata["transition_E"], dtype=np.float32)[active][
            :, active
        ].sum(1)
        atoms = atoms / atoms.sum()
        edges = edges / edges.sum()
        atom_edge = hist / hist.sum(1, keepdims=True)
        edge_atom = hist.T / hist.T.sum(1, keepdims=True)
        n = self.n
        kernel = np.block(
            [
                [np.tile(atoms, (6, 1)), np.tile(atom_edge, (1, n))],
                [np.tile(edge_atom, (n, 1)), np.tile(edges, (5 * n, n))],
            ]
        )
        self.kernel = paddle.to_tensor(kernel)
        self.identity = paddle.eye(len(kernel))
        self.atom_prior = paddle.to_tensor(atoms)
        self.bond_prior = paddle.to_tensor(edges)
        self.node_counts = paddle.to_tensor(
            metadata["n_atoms_per_mol_dist"], dtype="float32"
        )
        self.betas = betas
        self.alpha = paddle.exp(paddle.cumsum(paddle.log(1 - betas.clip(0, 1)), axis=0))

    def initial(self, mask):
        batch = mask.shape[0]
        px = self.atom_prior.expand([batch, self.n, 6])
        pe = self.bond_prior.expand([batch, self.n, self.n, 5])
        return self.draw(px, pe, mask, initial=True)

    def draw(self, px, pe, valid, initial=False):
        b = valid.shape[0]
        pair = valid.unsqueeze(1) & valid.unsqueeze(2)
        px = paddle.where(valid.unsqueeze(-1), px, paddle.ones_like(px))
        pe = paddle.where(pair.unsqueeze(-1), pe, paddle.ones_like(pe))
        xi = paddle.multinomial((px + 1e-12).reshape([-1, 6]), 1).reshape([b, self.n])
        edge = paddle.multinomial((pe + 1e-12).reshape([-1, 5]), 1).reshape(
            [b, self.n, self.n]
        )
        upper = paddle.triu(edge, diagonal=1)
        ei = upper + upper.transpose([0, 2, 1])
        if initial:
            pair = pair & ~paddle.eye(self.n, dtype="int64").astype("bool")
        return (
            F.one_hot(xi, 6).astype("float32") * valid.unsqueeze(-1).astype("float32"),
            F.one_hot(ei, 5).astype("float32") * pair.unsqueeze(-1).astype("float32"),
        )

    def factors(self, x, e, step):
        xt = paddle.concat([x, e.flatten(2)], axis=-1)
        beta, a, s = self.betas[step], self.alpha[step], self.alpha[step - 1]
        direct = beta * self.kernel + (1 - beta) * self.identity
        cumulative = a * self.identity + (1 - a) * self.kernel
        previous = s * self.identity + (1 - s) * self.kernel
        denominator = paddle.matmul(xt, cumulative, transpose_y=True)
        denominator = paddle.where(
            denominator == 0, paddle.ones_like(denominator), denominator
        )
        return paddle.matmul(xt, direct, transpose_y=True), previous, denominator

    def probabilities(self, x_logits, e_logits, factors):
        left, previous, denom = factors
        clean = paddle.concat(
            [F.softmax(x_logits, axis=-1), F.softmax(e_logits, axis=-1).flatten(2)],
            axis=-1,
        )
        # Marginalize the categorical posterior without allocating a [B,N,D,D] tensor.
        probs = ((clean / denom) @ previous) * left
        return self.normalize(probs[:, :, :6]), self.normalize(
            probs[:, :, 6:].reshape(e_logits.shape)
        )

    @staticmethod
    def normalize(p):
        s = p.sum(-1, keepdim=True)
        return paddle.where(
            s > 0, p / s.clip(min=1e-30), paddle.ones_like(p) / p.shape[-1]
        )

    @classmethod
    def guide(cls, p, base, scale):
        return cls.normalize(base * (p / base.clip(min=1e-10)) ** scale)


class PretrainedPolyConFMDesign(PretrainedPolymerEncoder):
    """Published reference encoder and O2/N2/CO2 graph diffusion model."""

    task = "design"

    def __init__(self, metadata_path=None, conformer_index=0, guidance=2.0):
        super().__init__()
        head = PublishedDesignHead()
        self.design_module = head.design_module
        self.design_module_whole_condition = head.design_module_whole_condition
        self.metadata_path = metadata_path
        self._metadata = None
        self.conformer_index = conformer_index
        self.guidance = guidance

    @property
    def head(self):
        return self.design_module.model

    def encode_reference(self, record, buffer_size=None):
        return self._encode_reference(record, None, buffer_size)

    def _encode_reference(self, record, graph_features, buffer_size, coords=None):
        if coords is None:
            coords = record["coords"]
            if coords.ndim == 4:
                coords = coords[self.conformer_index]
        if graph_features is None:
            graph_features = self.graph_features(record)
        local = self.local_features(record["atoms"], coords)
        graph = graph_features.reshape([1, -1]).expand([coords.shape[0], -1])
        units = self.mar_z_proj(paddle.concat([local, graph], axis=-1))
        condition = self.mar_class_embedding_proj(record["psmi_rep"].reshape([1, -1]))
        if self.training:
            condition = paddle.where(
                paddle.rand([1]) < 0.1, self.mar_fake_latent, condition
            )
        count = max(coords.shape[0] // 4, 1) if buffer_size is None else buffer_size
        tokens = paddle.concat([condition.expand([count, -1]), units]).unsqueeze(0)
        tokens = self.mar_z_proj_ln(mix_positions(tokens))
        encoded = self.mar_encoder_norm(self.mar_encoder(tokens))[0, count:, :]
        return encoded.mean(0).unsqueeze(0)

    def _batch_graph_features(self, records):
        """Run the chain GIN once and pool it separately for every record.

        Upstream batches the PyG chain graphs, so BatchNorm observes all nodes
        in the batch and ``global_mean_pool`` returns one vector per graph.
        """
        encoder = self.whole_pyg_encoder
        offsets = []
        total = 0
        for record in records:
            offsets.append(total)
            total += record["graph_x"].shape[0]
        edge_index = paddle.concat(
            [record["edge_index"] + offset for record, offset in zip(records, offsets)],
            axis=1,
        )
        nodes = paddle.arange(total, dtype="int64")
        loops = paddle.stack(
            [paddle.full_like(nodes, 4), paddle.zeros_like(nodes)], axis=-1
        )
        edge_attr = paddle.concat(
            [record["edge_attr"] for record in records] + [loops], axis=0
        )
        source, destination = [
            paddle.concat([edges, nodes]) for edges in edge_index.unbind(0)
        ]
        graph_ids = paddle.concat(
            [
                paddle.full([record["graph_x"].shape[0]], index, dtype="int64")
                for index, record in enumerate(records)
            ]
        )
        graph_record = {
            "graph_x": paddle.concat([record["graph_x"] for record in records]),
            "edge_index": paddle.stack([source, destination]),
            "edge_attr": edge_attr,
        }
        h = encoder.x_embedding1(graph_record["graph_x"][:, 0]) + encoder.x_embedding2(
            graph_record["graph_x"][:, 1]
        )
        for index, (conv, norm) in enumerate(zip(encoder.gnns, encoder.batch_norms)):
            h = norm(conv(h, graph_record["edge_attr"], source, destination))
            if index < len(encoder.gnns) - 1:
                h = F.relu(h)
        pooled = paddle.scatter_nd_add(
            paddle.zeros([len(records), h.shape[-1]], dtype=h.dtype),
            graph_ids.unsqueeze(-1),
            h,
        )
        sizes = paddle.to_tensor(
            [record["graph_x"].shape[0] for record in records], dtype=h.dtype
        ).reshape([-1, 1])
        return encoder.out_lin(encoder.feat_lin(pooled / sizes))

    @paddle.no_grad()
    def sample(self, record, num_atoms=None, metadata=None):
        """Sample using one reference conformation and its five target conditions."""
        if metadata is None:
            metadata = self._dataset_metadata()
        ref = self.encode_reference(record)
        labels = record["condition"].reshape([1, 5])
        context = self.design_module_whole_condition(ref)
        return _sample_graphs(
            self.design_module, context, labels, metadata, num_atoms, self.guidance
        )[0]

    def _dataset_metadata(self):
        if self._metadata is None:
            if self.metadata_path is None:
                raise ValueError("Provide the published design dataset metadata_path.")
            self._metadata = json.loads(Path(self.metadata_path).read_text())
        return self._metadata

    def forward(self, batch):
        # The upstream validation dataset exposes every conformer as its own
        # graph sample. Training already receives one randomly drawn conformer.
        samples = []
        for record in batch["records"]:
            coords = record["coords"]
            if coords.ndim == 3:
                samples.append((record, coords))
            elif coords.ndim == 4 and coords.shape[0]:
                samples.extend((record, conformer) for conformer in coords)
            else:
                raise ValueError("coords must have shape [R,A,3] or [C,R,A,3]")
        records = [record for record, _ in samples]
        sampler = _DesignSampler(
            self._dataset_metadata(), self.design_module.noise_schedule.betas
        )
        buf = max(min(int(r["num_units"].item()) for r in records) // 4, 1)
        with paddle.no_grad():
            graphs = self._batch_graph_features(records)
            ref = paddle.concat(
                [
                    self._encode_reference(record, graph, buf, coords)
                    for (record, coords), graph in zip(samples, graphs)
                ]
            )
        reference = self.design_module_whole_condition(ref)
        counts = [r["design_atoms"].shape[0] for r in records]
        if min(counts) < 1 or max(counts) > sampler.n:
            raise ValueError("Design graph size exceeds the checkpoint node capacity")
        valid = paddle.arange(sampler.n)[None, :] < paddle.to_tensor(counts)[:, None]
        pairs = valid.unsqueeze(1) & valid.unsqueeze(2)
        pairs = pairs & ~paddle.eye(sampler.n, dtype="int64").astype("bool")
        nodes = paddle.stack(
            [
                F.pad(r["design_atoms"], [0, sampler.n - n])
                for r, n in zip(records, counts)
            ]
        )
        edges = paddle.stack(
            [
                F.pad(r["design_bonds"], [0, sampler.n - n, 0, sampler.n - n])
                for r, n in zip(records, counts)
            ]
        )
        clean_x = F.one_hot(nodes, 6).astype("float32") * valid.unsqueeze(-1).astype(
            "float32"
        )
        clean_e = F.one_hot(edges, 5).astype("float32") * pairs.unsqueeze(-1).astype(
            "float32"
        )
        clean = paddle.concat([clean_x, clean_e.flatten(2)], axis=-1)
        idx = paddle.randint(
            0 if self.training else 1, len(sampler.betas), [len(records)]
        )
        weight = sampler.alpha[idx].reshape([-1, 1, 1])
        noisy = clean @ (weight * sampler.identity + (1 - weight) * sampler.kernel)
        x, e = sampler.draw(
            noisy[:, :, :6], noisy[:, :, 6:].reshape(clean_e.shape), valid
        )
        labels = paddle.stack([r["condition"].reshape([5]) for r in records])
        logits_x, logits_e = self.design_module.model(
            x,
            e,
            valid,
            labels,
            idx.astype("float32").unsqueeze(1) / (len(sampler.betas) - 1),
            reference,
        )
        loss = F.cross_entropy(logits_x[valid], nodes[valid])
        if pairs.any().item():
            loss = loss + 10 * F.cross_entropy(logits_e[pairs], edges[pairs])
        # Upstream indexes its weight table with the compressed class index,
        # including padded positions. The table starts at He, so this reproduces
        # the published loss rather than assigning the active elements' masses.
        # argmax is non-differentiable, as in the upstream metric.
        weights = paddle.to_tensor(_UPSTREAM_WEIGHT_TABLE)
        predicted = weights[logits_x.argmax(-1)].sum(-1)
        expected = weights[nodes].sum(-1)
        return {"loss_dict": {"loss": loss + (predicted - expected).abs().mean()}}
