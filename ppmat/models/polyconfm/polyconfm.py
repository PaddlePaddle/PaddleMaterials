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

"""Native Paddle conformation-centric modeling for linear polymers."""

import paddle
from paddle import nn
from paddle.nn import functional as F

from ppmat.models.polyconfm.conformation import ConformationHead
from ppmat.models.polyconfm.design import DesignHead
from ppmat.models.polyconfm.encoder import PolymerEncoder


class PolyConFM(nn.Layer):
    """Single-task models share encoder parameter names for pretraining transfer."""

    def __init__(
        self,
        task,
        width=128,
        heads=8,
        depth=6,
        geometry_depth=4,
        graph_depth=5,
        steps=32,
        condition_dim=5,
        atom_classes=119,
        property_name="target",
        encoder_checkpoint=None,
        conformation_phase="joint",
        atom_prior=None,
        bond_prior=None,
    ):
        super().__init__()
        if task not in ("conformation", "property", "design") or steps < 1:
            raise ValueError(
                "Expected conformation, property or design and positive steps."
            )
        if conformation_phase not in ("joint", "local", "frame"):
            raise ValueError("Unknown conformation_phase")
        self.conformation_phase = conformation_phase
        self.task = task
        self.property_name = property_name
        self.encoder = PolymerEncoder(width, heads, depth, geometry_depth, graph_depth)
        if encoder_checkpoint:
            weights = paddle.load(encoder_checkpoint)
            encoder_weights = {
                k.removeprefix("encoder."): v
                for k, v in weights.items()
                if k.startswith("encoder.")
            }
            missing, extra = self.encoder.set_state_dict(encoder_weights)
            if missing or extra:
                raise ValueError(
                    f"Incompatible encoder checkpoint: missing={missing}, extra={extra}"
                )
        if task == "conformation":
            self.head = ConformationHead(width, heads, steps)
        elif task == "design":
            self.head = DesignHead(
                width,
                heads,
                depth,
                steps,
                atom_classes,
                condition_dim,
                atom_prior,
                bond_prior,
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1)
            )

    def property_value(self, record):
        coords = record["coords"]
        conformers = coords if coords.ndim == 4 else coords.unsqueeze(0)
        return paddle.stack(
            [self.head(self.encoder(record, c).mean(0)) for c in conformers]
        ).mean(0)

    def design_context(self, record):
        coords = record["coords"]
        conformers = coords if coords.ndim == 4 else coords.unsqueeze(0)
        return paddle.stack([self.encoder(record, c).mean(0) for c in conformers]).mean(
            0
        )

    def forward(self, batch):
        records = batch["records"]
        if self.task == "property":
            predictions = paddle.stack([self.property_value(r) for r in records])
            result = {"pred_dict": {self.property_name: predictions}}
            if self.property_name in batch:
                labels = batch[self.property_name].reshape(predictions.shape)
                result["loss_dict"] = {"loss": F.mse_loss(predictions, labels)}
            return result
        if self.task == "conformation":
            losses = [
                self.head.loss(self.encoder, r, self.conformation_phase)
                for r in records
            ]
        else:
            losses = [self.head.loss(r, self.design_context(r)) for r in records]
        return {"loss_dict": {"loss": paddle.stack(losses).mean()}}

    @paddle.no_grad()
    def sample(self, record, num_atoms=None):
        """Sample a chain, property value or conditional repeat-unit graph."""
        if self.task == "conformation":
            return self.head.sample(
                self.encoder, record, int(record["num_units"].item())
            )
        if self.task == "property":
            return {self.property_name: self.property_value(record)}
        if num_atoms is None or num_atoms < 1:
            raise ValueError(
                "Design sampling requires a positive number of graph nodes."
            )
        return self.head.sample(record, self.design_context(record), num_atoms)
