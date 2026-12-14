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

"""Masked repeat-unit generation, torsional denoising and rigid-frame assembly."""

import math

import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F


def rotate_bonds(coords, edges, masks, angles):
    """Apply directed bond rotations to downstream atoms (Rodrigues' formula)."""
    for i in range(edges.shape[0]):
        start, end = (int(v) for v in edges[i].tolist())
        origin = coords[:, end : end + 1]
        axis = F.normalize(coords[:, start : start + 1] - origin, axis=-1)
        rel = coords - origin
        angle = angles[:, i, None, None]
        cross = paddle.cross(axis.expand_as(rel), rel, axis=-1)
        parallel = axis * (axis * rel).sum(axis=-1, keepdim=True)
        moved = (
            origin
            + rel * angle.cos()
            + cross * angle.sin()
            + parallel * (1 - angle.cos())
        )
        coords = paddle.where(masks[i][None, :, None], moved, coords)
    return coords


def quaternion_matrix(q):
    w, x, y, z = F.normalize(q, axis=-1).unbind(axis=-1)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    return paddle.stack(rows, axis=-1).reshape([-1, 3, 3])


def canonical_frames(coords, keys):
    """Local basis at each fragment, including the distinct terminal anchors."""
    a, b, c, d = keys.tolist()
    anchors = [[b, a, d] for _ in range(coords.shape[0])]
    anchors[0] = [a, c, d]
    if len(anchors) > 1:
        anchors[-1] = [b, a, c]
    points = paddle.take_along_axis(
        coords, paddle.to_tensor(anchors)[:, :, None].expand([-1, -1, 3]), axis=1
    )
    x = F.normalize(points[:, 1] - points[:, 0], axis=-1)
    y = points[:, 2] - points[:, 1]
    # For linear seed geometries the plane is underdetermined. Pick the
    # Cartesian axis least parallel to x to complete an orthonormal frame.
    y = y - x * (y * x).sum(axis=-1, keepdim=True)
    auxiliary = F.one_hot(paddle.argmin(x.abs(), axis=-1), 3).astype(x.dtype)
    fallback = auxiliary - x * (auxiliary * x).sum(axis=-1, keepdim=True)
    y = F.normalize(
        paddle.where(y.square().sum(-1, keepdim=True) < 1e-12, fallback, y), axis=-1
    )
    return paddle.stack([x, y, paddle.cross(x, y, axis=-1)], axis=-1)


def assemble(coords, keys, rotations):
    local = paddle.matmul(coords, canonical_frames(coords, keys))
    oriented = paddle.matmul(local, rotations.transpose([0, 2, 1]))
    left, head_overlap, _, right = keys.tolist()
    offsets = oriented[:-1, right] - oriented[1:, left]
    translation = paddle.concat(
        [paddle.zeros_like(oriented[:1, 0]), offsets], axis=0
    ).cumsum(0)
    placed = oriented + translation[:, None, :]
    keep = paddle.ones(placed.shape[:2], dtype="bool")
    keep[1:, head_overlap] = False
    keep[:-1, right] = False
    return placed[keep]


def quaternion_product(a, b):
    aw, av = a[:, :1], a[:, 1:]
    bw, bv = b[:, :1], b[:, 1:]
    return paddle.concat(
        [
            aw * bw - (av * bv).sum(-1, keepdim=True),
            aw * bv + bw * av + paddle.cross(av, bv, axis=-1),
        ],
        axis=-1,
    )


def rotation_increment(vector):
    angle = paddle.linalg.norm(vector, axis=-1, keepdim=True)
    return paddle.concat(
        [(angle / 2).cos(), vector * (angle / 2).sin() / angle.clip(min=1e-9)], axis=-1
    )


class RotationSchedule(nn.Layer):
    """Isotropic heat-kernel noise on SO(3), tabulated by diffusion time."""

    def __init__(self, steps):
        super().__init__()
        # Haar's radial volume element is (1-cos(theta))/pi. Multiplying by
        # the heat kernel gives the angle density, with a uniform axis.
        self.variance = np.geomspace(0.02, 10.0, steps + 1)
        angles = np.linspace(0, np.pi, 513)
        centres = (angles[:-1] + angles[1:]) / 2
        ell = np.arange(100)
        characters = np.sin((ell[:, None] + 0.5) * centres) / np.sin(centres / 2)
        weights = (2 * ell + 1) * np.exp(
            -0.5 * self.variance[:, None] * ell * (ell + 1)
        )
        density = np.maximum(weights @ characters, 0) * (1 - np.cos(centres))
        cdf = np.cumsum(density, axis=1)
        self.register_buffer(
            "angle_cdf", paddle.to_tensor(cdf / cdf[:, -1:], dtype="float32")
        )

    def perturb(self, q, step):
        u = paddle.rand([q.shape[0], 1])
        bin_index = (u > self.angle_cdf[step]).sum(-1, keepdim=True).astype(q.dtype)
        angle = (bin_index + paddle.rand(u.shape)) * math.pi / self.angle_cdf.shape[1]
        axis = F.normalize(paddle.randn([q.shape[0], 3]), axis=-1)
        return quaternion_product(q, rotation_increment(axis * angle))

    def reverse(self, q, clean, step):
        if step == 1:
            return clean
        # Shortest geodesic in the current frame. Use a tangent-space reverse
        # bridge between consecutive variances, then retract onto SO(3).
        conjugate = paddle.concat([q[:, :1], -q[:, 1:]], axis=-1)
        relative = quaternion_product(conjugate, clean)
        relative = paddle.where(relative[:, :1] < 0, -relative, relative)
        axis = relative[:, 1:]
        angle = 2 * paddle.atan2(
            paddle.linalg.norm(axis, axis=-1, keepdim=True), relative[:, :1]
        )
        variance, previous = self.variance[step], self.variance[step - 1]
        fraction = 1 - previous / variance
        delta = fraction * F.normalize(axis, axis=-1) * angle
        delta = delta + math.sqrt(previous * fraction) * paddle.randn(delta.shape)
        return F.normalize(quaternion_product(q, rotation_increment(delta)), axis=-1)


class ConformationHead(nn.Layer):
    def __init__(self, width, heads, steps):
        super().__init__()
        self.steps = steps
        self.rotation_schedule = RotationSchedule(steps)
        self.torsion = nn.Sequential(
            nn.Linear(3 * width + 1, width), nn.Silu(), nn.Linear(width, 1)
        )
        self.frame_input = nn.Linear(width + 5, width)
        self.frame_attention = nn.TransformerEncoderLayer(
            width, heads, width * 4, dropout=0.0, normalize_before=True
        )
        self.frame_output = nn.Linear(width, 4)

    def torsion_noise(self, encoder, record, coords, context, time):
        edge = record["torsion_edges"]
        h = encoder.geometry(record["atoms"], coords)
        k = edge.shape[0]
        inputs = paddle.concat(
            [
                h[:, edge[:, 0]],
                h[:, edge[:, 1]],
                context[:, None, :].expand([-1, k, -1]),
                time.expand([coords.shape[0], k, 1]),
            ],
            axis=-1,
        )
        return self.torsion(inputs).squeeze(-1)

    def clean_frame(self, context, noisy, time):
        inputs = paddle.concat(
            [context, noisy, time.expand([context.shape[0], 1])], axis=-1
        )
        hidden = self.frame_attention(self.frame_input(inputs).unsqueeze(0))[0]
        return F.normalize(self.frame_output(hidden) + noisy, axis=-1)

    def local_loss(self, encoder, record):
        coords, edges, masks = (
            record[k] for k in ("coords", "torsion_edges", "rotate_mask")
        )
        n = coords.shape[0]
        # At least one masked unit for a one-repeat chain.
        visible = paddle.rand([n]) > paddle.rand([1])
        visible[paddle.randint(n, shape=[1])] = False
        context = encoder(record, coords, visible)
        time = paddle.rand([1]).clip(min=0.001)
        torsion_loss = context.sum() * 0
        if edges.shape[0]:
            noise = paddle.randn([n, edges.shape[0]])
            sigma = 0.03 * (100.0**time)
            perturbed = rotate_bonds(coords, edges, masks, noise * sigma)
            estimate = self.torsion_noise(encoder, record, perturbed, context, time)
            torsion_loss = F.mse_loss(estimate[~visible], noise[~visible])
        return torsion_loss

    def frame_loss(self, encoder, record):
        coords = record["coords"]
        step = int(paddle.randint(1, self.steps + 1, [1]).item())
        time = paddle.full([1], step / self.steps)
        clean = F.normalize(record["quaternions"], axis=-1)
        noisy = self.rotation_schedule.perturb(clean, step)
        predicted = self.clean_frame(encoder(record, coords), noisy, time)
        return F.mse_loss(quaternion_matrix(predicted), quaternion_matrix(clean))

    def loss(self, encoder, record, phase):
        if phase == "local":
            return self.local_loss(encoder, record)
        if phase == "frame":
            return self.frame_loss(encoder, record)
        return self.local_loss(encoder, record) + self.frame_loss(encoder, record)

    def sample(self, encoder, record, num_units):
        edges, masks = record["torsion_edges"], record["rotate_mask"]
        coords = record["template"].unsqueeze(0).tile([num_units, 1, 1])
        visible = paddle.zeros([num_units], dtype="bool")
        for group in paddle.tensor_split(
            paddle.randperm(num_units), min(self.steps, num_units)
        ):
            context = encoder(record, coords, visible)[group]
            local = coords[group]
            if edges.shape[0]:
                angles = (paddle.rand([len(group), edges.shape[0]]) * 2 - 1) * math.pi
                local = rotate_bonds(local, edges, masks, angles)
                for step in range(self.steps, 0, -1):
                    time = paddle.full([1], step / self.steps)
                    sigma = 0.03 * 100.0**time
                    prev_sigma = (
                        0.03 * 100.0 ** ((step - 1) / self.steps) if step > 1 else 0.0
                    )
                    noise = self.torsion_noise(encoder, record, local, context, time)
                    local = rotate_bonds(
                        local, edges, masks, -(sigma - prev_sigma) * noise
                    )
            coords[group] = local
            visible[group] = True
        context = encoder(record, coords)
        q = F.normalize(paddle.randn([num_units, 4]), axis=-1)
        for step in range(self.steps, 0, -1):
            clean = self.clean_frame(context, q, paddle.full([1], step / self.steps))
            q = self.rotation_schedule.reverse(q, clean, step)
        rotations = quaternion_matrix(q)
        return {
            "local_coordinates": coords,
            "rotations": rotations,
            "coordinates": assemble(coords, record["key_points"], rotations),
        }
