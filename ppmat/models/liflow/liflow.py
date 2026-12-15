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

# This code is ported from https://github.com/learningmatter-mit/liflow
#
# Copyright (c) 2024 Learning Matter @ MIT
# Licensed under the MIT License:
#     https://github.com/learningmatter-mit/liflow/blob/main/LICENSE

from __future__ import annotations

import math

import numpy as np
import paddle
import paddle.nn as nn

from ppmat.losses.mse_loss import MSELoss
from ppmat.models.common.graph_converter import get_unit_vectors_and_lengths
from ppmat.models.common.runtime import RuntimeMixin
from ppmat.models.common.runtime import runtime_boundary
from ppmat.utils.scatter import scatter_sum


class GaussianFourierBasis(nn.Layer):
    def __init__(self, num_basis: int):
        super().__init__()
        assert num_basis % 2 == 0
        self.num_basis = num_basis
        freqs = paddle.randn([num_basis // 2]) * 2 * math.pi
        self.register_buffer(name="freqs", tensor=freqs)

    def forward(self, x):
        args = self.freqs * x[..., None]
        emb = paddle.concat((paddle.sin(args), paddle.cos(args)), axis=-1)
        return emb


class BesselBasis(nn.Layer):
    def __init__(self, num_basis: int, r_max: float):
        super().__init__()
        self.num_basis = num_basis
        freqs = paddle.arange(1, num_basis + 1, dtype=paddle.float32) * math.pi / r_max
        prefactor = paddle.to_tensor(math.sqrt(2.0 / r_max), dtype=paddle.float32)
        self.register_buffer(name="freqs", tensor=freqs)
        self.register_buffer(name="prefactor", tensor=prefactor)

    def forward(self, x):
        args = self.freqs * x[..., None]
        rbf = self.prefactor * paddle.sin(args) / x[..., None]
        return rbf


class CosineCutoff(nn.Layer):
    def __init__(self, r_max: float):
        super().__init__()
        self.register_buffer(
            name="r_max", tensor=paddle.to_tensor(r_max, dtype=paddle.float32)
        )

    def forward(self, x):
        x_cut = 0.5 * (1.0 + paddle.cos(x * math.pi / self.r_max))
        x_cut = x_cut * (x < self.r_max).astype("float32")
        return x_cut


class DualMessageBlock(nn.Layer):
    def __init__(self, num_features: int, num_radial_basis: int):
        super().__init__()
        self.num_features = num_features

        self.mlp_phi = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.Silu(),
            nn.Linear(num_features, num_features * 4),
        )
        self.linear_W = nn.Linear(num_radial_basis, num_features * 4)

    def forward(
        self,
        s,
        v,
        radial_embeddings_1,
        radial_embeddings_2,
        f_cut_1,
        f_cut_2,
        unit_vectors_1,
        unit_vectors_2,
        edge_index,
    ):
        idx_i, idx_j = edge_index[0], edge_index[1]
        n_nodes = s.shape[0]
        phi = self.mlp_phi(s)
        W = (
            self.linear_W(radial_embeddings_1) * f_cut_1[..., None]
            + self.linear_W(radial_embeddings_2) * f_cut_2[..., None]
        )
        x = phi[idx_j] * W
        x_s, x_vv, x_vs_1, x_vs_2 = paddle.chunk(x, 4, axis=-1)
        ds = scatter_sum(x_s, idx_i, dim=0, dim_size=n_nodes)
        x_v = (
            v[idx_j] * x_vv
            + x_vs_1 * unit_vectors_1[..., None]
            + x_vs_2 * unit_vectors_2[..., None]
        )
        dv = scatter_sum(x_v, idx_i, dim=0, dim_size=n_nodes)
        return s + ds, v + dv


class UpdateBlock(nn.Layer):
    def __init__(self, num_features: int):
        super().__init__()
        self.num_features = num_features
        self.mlp_a = nn.Sequential(
            nn.Linear(num_features * 2, num_features),
            nn.Silu(),
            nn.Linear(num_features, num_features * 3),
        )
        self.linear_UV = nn.Linear(num_features, num_features * 2, bias_attr=False)

    def forward(self, s, v):
        U_v, V_v = paddle.chunk(self.linear_UV(v), 2, axis=-1)
        a = self.mlp_a(
            paddle.concat(
                (s, V_v.norm(p=2, axis=-2, keepdim=True)),
                axis=-1,
            )
        )
        a_vv, a_sv, a_ss = paddle.chunk(a, 3, axis=-1)
        dv = a_vv * U_v
        ds = a_ss + a_sv * paddle.sum(U_v * V_v, axis=-2, keepdim=True)
        return s + ds, v + dv


class GatedEquivariantBlock(nn.Layer):
    def __init__(
        self,
        num_scalar_inputs: int,
        num_vector_inputs: int,
    ):
        super().__init__()
        self.num_scalar_inputs = num_scalar_inputs
        self.num_vector_inputs = num_vector_inputs
        self.linear_v = nn.Linear(num_vector_inputs, 2, bias_attr=False)
        self.mlp_s = nn.Sequential(
            nn.Linear(num_scalar_inputs + 1, num_scalar_inputs + 1),
            nn.Silu(),
            nn.Linear(num_scalar_inputs + 1, 1),
        )

    def forward(self, s, v):
        W_v1, W_v2 = paddle.chunk(self.linear_v(v), 2, axis=-1)
        s_out = self.mlp_s(
            paddle.concat((s, W_v2.norm(axis=-2, keepdim=True)), axis=-1)
        )
        v_out = W_v1 * s_out
        return v_out


class DualPaiNN(nn.Layer):
    def __init__(
        self,
        num_features: int,
        num_radial_basis: int,
        num_layers: int,
        num_elements: int,
        r_max: float,
        r_offset: float = 0.0,
        ref_temp: float = 1000.0,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_radial_basis = num_radial_basis
        self.num_layers = num_layers
        self.r_max = r_max
        self.r_offset = r_offset
        self.ref_temp = ref_temp

        assert num_features % 2 == 0, "Number of features must be even"
        self.atom_embedding = nn.Embedding(num_elements, num_features)
        self.time_embedding = GaussianFourierBasis(num_basis=num_features // 2)
        self.temp_embedding = GaussianFourierBasis(num_basis=num_features // 2)
        self.radial_embedding = BesselBasis(num_basis=num_radial_basis, r_max=r_max)
        self.cutoff_fn = CosineCutoff(r_max=r_max)
        self.linear_v = nn.Linear(1, num_features, bias_attr=False)

        messages, updates = [], []
        for _ in range(num_layers):
            messages.append(DualMessageBlock(num_features, num_radial_basis))
            updates.append(UpdateBlock(num_features))
        self.messages = nn.LayerList(messages)
        self.updates = nn.LayerList(updates)
        self.output_block = GatedEquivariantBlock(
            num_scalar_inputs=num_features,
            num_vector_inputs=num_features,
        )

    def forward(
        self,
        condition_positions,
        flow_positions,
        edge_index,
        shifts,
        elements,
        node_time,
        node_temperature,
    ):
        unit_vectors_1, lengths_1 = get_unit_vectors_and_lengths(
            condition_positions, edge_index, shifts
        )
        unit_vectors_2, lengths_2 = get_unit_vectors_and_lengths(
            flow_positions, edge_index, shifts
        )

        lengths_1 = (lengths_1 + self.r_offset).clip(max=self.r_max)
        lengths_2 = (lengths_2 + self.r_offset).clip(max=self.r_max)
        radial_embeddings_1 = self.radial_embedding(lengths_1)
        radial_embeddings_2 = self.radial_embedding(lengths_2)
        f_cut_1 = self.cutoff_fn(lengths_1)
        f_cut_2 = self.cutoff_fn(lengths_2)

        s_atom = self.atom_embedding(elements)
        s_time = self.time_embedding(node_time)
        s_temp = self.temp_embedding(node_temperature / self.ref_temp)
        s = s_atom + paddle.concat([s_time, s_temp], axis=-1)
        s = s[:, None, :]
        positions_diff = flow_positions - condition_positions
        v = self.linear_v(positions_diff[..., None])

        for message, update in zip(self.messages, self.updates):
            s, v = message(
                s,
                v,
                radial_embeddings_1,
                radial_embeddings_2,
                f_cut_1,
                f_cut_2,
                unit_vectors_1,
                unit_vectors_2,
                edge_index,
            )
            s, v = update(s, v)
        v_out = self.output_block(s, v).squeeze(-1)
        return v_out


class LiFlow(RuntimeMixin, DualPaiNN):
    """DualPaiNN flow-matching model.

    The dataset returns a ``pgl.Graph`` holding numpy node/edge features; this
    layer calls ``graph.tensor()`` so the whole graph is converted to Paddle
    tensors exactly once per batch.

    Args:
        num_features (int): Node feature width.
        num_radial_basis (int): Number of Bessel radial basis functions.
        num_layers (int): Number of message-passing layers.
        num_elements (int): Number of element embeddings.
        r_max (float): Cutoff radius in Angstrom.
        r_offset (float): Offset added to edge lengths before the cutoff.
        ref_temp (float): Reference temperature of the temperature embedding.
        prediction_mode (str): ``"velocity"`` or ``"data"``.
        execution_backend (str): ``"eager"`` or ``"cinn"``.
        runtime_options (Optional[dict]): Backend-specific options.
    """

    def __init__(
        self,
        num_features: int = 64,
        num_radial_basis: int = 20,
        num_layers: int = 3,
        num_elements: int = 77,
        r_max: float = 5.0,
        r_offset: float = 0.5,
        ref_temp: float = 1000.0,
        prediction_mode: str = "velocity",
        execution_backend: str = "eager",
        runtime_options: dict | None = None,
    ):
        super().__init__(
            num_features=num_features,
            num_radial_basis=num_radial_basis,
            num_layers=num_layers,
            num_elements=num_elements,
            r_max=r_max,
            r_offset=r_offset,
            ref_temp=ref_temp,
        )
        self._init_runtime(execution_backend, runtime_options)
        self.loss_fn = MSELoss(reduction="sum")
        if prediction_mode not in {"velocity", "data"}:
            raise ValueError("prediction_mode must be 'velocity' or 'data'")
        self.prediction_mode = prediction_mode

    def _graph_tensors(self, batch_data):
        graph = batch_data["graph"].tensor()
        edge_index = paddle.transpose(graph.edges, [1, 0]).astype("int64")
        return graph, edge_index

    @runtime_boundary("forward")
    def _runtime_forward(
        self,
        condition_positions: paddle.Tensor,
        flow_positions: paddle.Tensor,
        edge_index: paddle.Tensor,
        shifts: paddle.Tensor,
        elements: paddle.Tensor,
        node_time: paddle.Tensor,
        node_temperature: paddle.Tensor,
    ) -> paddle.Tensor:
        return DualPaiNN.forward(
            self,
            condition_positions,
            flow_positions,
            edge_index,
            shifts,
            elements,
            node_time,
            node_temperature,
        )

    def _forward(self, batch_data):
        graph, edge_index = self._graph_tensors(batch_data)
        node_feat = graph.node_feat
        shifts = graph.edge_feat["shifts"]

        start_positions = node_feat["start_positions"]
        end_positions = node_feat["end_positions"]
        prior = node_feat["prior"]
        elements = node_feat["elements"].astype("int64")
        num_nodes = int(start_positions.shape[0])
        node_time = node_feat["flow_time"].reshape([num_nodes])
        node_temperature = node_feat["temperature"].reshape([num_nodes])

        # ``x_0`` uses the shifted start frame; the network conditions on the
        # unshifted frame, exactly as in the reference ``training_step``.
        source = start_positions + prior
        t_node = node_time[:, None]
        flow_positions = (1.0 - t_node) * source + t_node * end_positions

        prediction = self._runtime_forward(
            start_positions,
            flow_positions,
            edge_index,
            shifts,
            elements,
            node_time,
            node_temperature,
        )

        if self.prediction_mode == "velocity":
            pred_key = "velocity"
            label = end_positions - source
        else:
            pred_key = "displacement"
            label = end_positions - start_positions
        return pred_key, prediction, label, num_nodes

    def forward(
        self,
        batch_data,
        return_loss: bool = True,
        return_prediction: bool = True,
    ) -> dict[str, dict]:
        assert (
            return_loss or return_prediction
        ), "At least one of return_loss or return_prediction must be True."

        pred_key, prediction, label, num_nodes = self._forward(batch_data)
        result = {"loss_dict": {}, "pred_dict": {}}
        if return_prediction:
            result["pred_dict"][pred_key] = prediction
        if return_loss:
            loss = self.loss_fn(prediction, label) / num_nodes
            result["loss_dict"][pred_key] = loss
            result["loss_dict"]["loss"] = loss
        return result

    @paddle.no_grad()
    def predict(self, batch_data) -> dict[str, paddle.Tensor]:
        graph, edge_index = self._graph_tensors(batch_data)
        node_feat = graph.node_feat
        condition_positions = node_feat["condition_positions"]
        flow_positions = node_feat["flow_positions"]
        elements = node_feat["elements"].astype("int64")
        shifts = graph.edge_feat["shifts"]
        num_nodes = int(condition_positions.shape[0])
        node_time = node_feat["flow_time"].reshape([num_nodes])
        node_temperature = node_feat["temperature"].reshape([num_nodes])

        prediction = self._runtime_forward(
            condition_positions,
            flow_positions,
            edge_index,
            shifts,
            elements,
            node_time,
            node_temperature,
        )
        pred_key = "velocity" if self.prediction_mode == "velocity" else "displacement"
        return {pred_key: prediction}

    @paddle.no_grad()
    def sample(
        self,
        batch_data,
        flow_steps: int = 10,
        solver: str = "euler",
        return_trajectory: bool = False,
    ) -> dict:
        """Integrate one flow from ``t=0`` to ``t=1``.

        This follows the ODE integration used by the reference LiFlow
        propagator/corrector: the network is evaluated at every Euler/Heun
        sub-step, and ``data`` predictions are converted to a velocity through
        ``(condition + prediction - flow) / (1 - t)``.

        Args:
            batch_data: Batch dictionary holding a ``pgl.Graph`` whose node
                features are ``condition_positions``, ``flow_positions``,
                ``elements`` and ``temperature``.
            flow_steps (int): Number of Euler/Heun sub-steps.
            solver (str): ``"euler"`` or ``"heun"``.
            return_trajectory (bool): Also return the intermediate frames.

        Returns:
            A dictionary with the final ``positions`` and, optionally, the
            ``trajectory`` of every sub-step.
        """
        if solver not in {"euler", "heun"}:
            raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}.")
        if flow_steps <= 0:
            raise ValueError("flow_steps must be positive.")

        graph, edge_index = self._graph_tensors(batch_data)
        node_feat = graph.node_feat
        condition_positions = node_feat["condition_positions"]
        flow_positions = node_feat["flow_positions"]
        elements = node_feat["elements"].astype("int64")
        shifts = graph.edge_feat["shifts"]
        num_nodes = int(condition_positions.shape[0])
        node_temperature = node_feat["temperature"].reshape([num_nodes])

        mode = self.prediction_mode
        t_list = np.linspace(0.0, 1.0, int(flow_steps) + 1, dtype=np.float32)
        step_dt = float(t_list[1] - t_list[0])
        flow = flow_positions
        trajectory = [flow.numpy()]

        for i, time in enumerate(t_list[:-1]):
            time = float(time)
            node_time = paddle.full([num_nodes], time, dtype="float32")
            prediction = self._runtime_forward(
                condition_positions,
                flow,
                edge_index,
                shifts,
                elements,
                node_time,
                node_temperature,
            )
            if mode == "velocity":
                dx_dt = prediction
            else:
                dx_dt = (condition_positions + prediction - flow) / (1.0 - time)

            if solver == "euler":
                flow = flow + dx_dt * step_dt
            else:
                next_time = time + step_dt
                next_flow = flow + dx_dt * step_dt
                next_node_time = paddle.full(
                    [num_nodes], next_time, dtype="float32"
                )
                next_prediction = self._runtime_forward(
                    condition_positions,
                    next_flow,
                    edge_index,
                    shifts,
                    elements,
                    next_node_time,
                    node_temperature,
                )
                if mode == "data" and i == int(flow_steps) - 1:
                    # ``1 - next_t`` is zero at the last step; the reference
                    # implementation returns the data prediction directly.
                    flow = condition_positions + next_prediction
                elif mode == "velocity":
                    flow = flow + 0.5 * (dx_dt + next_prediction) * step_dt
                else:
                    next_dx_dt = (
                        condition_positions + next_prediction - next_flow
                    ) / (1.0 - next_time)
                    flow = flow + 0.5 * (dx_dt + next_dx_dt) * step_dt
            trajectory.append(flow.numpy())

        result = {"positions": flow}
        if return_trajectory:
            result["trajectory"] = np.stack(trajectory, axis=0)
        return result
