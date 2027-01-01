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

import paddle
from rdkit.Chem import HybridizationType

from ppmat.models.common.runtime import RuntimeMixin
from ppmat.models.common.runtime import runtime_boundary
from ppmat.utils.scatter import scatter_mean
from ppmat.utils.scatter import scatter_sum


class HigherOrderGraphConv(paddle.nn.Layer):
    """GCN convolution equivalent to PGL ``GCNConv(norm=True)``."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.linear = paddle.nn.Linear(input_size, output_size, bias_attr=False)
        self.bias = self.create_parameter(
            shape=[output_size],
            is_bias=True,
            default_initializer=paddle.nn.initializer.Constant(0.0),
        )

    def forward(self, edges, feature):
        src, dst = edges[:, 0], edges[:, 1]
        num_nodes = feature.shape[0]
        degree = scatter_sum(
            paddle.ones_like(dst, dtype=feature.dtype), dst, dim=0, dim_size=num_nodes
        ).reshape([-1, 1])
        norm = paddle.rsqrt(paddle.clip(degree, min=1.0))
        transformed = self.linear(feature) * norm
        messages = paddle.index_select(transformed, src, axis=0)
        aggregated = scatter_sum(messages, dst, dim=0, dim_size=num_nodes)
        return aggregated * norm + self.bias


class NNConv(paddle.nn.Layer):
    def __init__(self, in_size, out_size, edge_network):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.edge_network = edge_network
        self.bias = self.create_parameter(
            shape=[out_size],
            is_bias=True,
            default_initializer=paddle.nn.initializer.Constant(0.0),
        )

    def forward(self, edges, num_nodes, node_feats, edge_feats):
        src = edges[:, 0]
        dst = edges[:, 1]

        edge_weight = self.edge_network(edge_feats)
        edge_weight = paddle.reshape(edge_weight, [-1, self.in_size, self.out_size])

        h_src = paddle.index_select(node_feats, src, axis=0).unsqueeze(1)
        msg = paddle.matmul(h_src, edge_weight).squeeze(1)

        aggregated = scatter_sum(msg, dst, dim=0, dim_size=num_nodes)
        return aggregated + self.bias


class HigherOrderGRUCell(paddle.nn.Layer):
    """One GRU step expressed with primitive ops for higher-order autograd."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_linear = paddle.nn.Linear(input_size, 3 * hidden_size)
        self.hidden_linear = paddle.nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, inputs, hidden):
        input_gates = self.input_linear(inputs)
        hidden_gates = self.hidden_linear(hidden)
        input_reset, input_update, input_new = paddle.split(
            input_gates, num_or_sections=3, axis=-1
        )
        hidden_reset, hidden_update, hidden_new = paddle.split(
            hidden_gates, num_or_sections=3, axis=-1
        )
        reset_gate = paddle.nn.functional.sigmoid(input_reset + hidden_reset)
        update_gate = paddle.nn.functional.sigmoid(input_update + hidden_update)
        new_gate = paddle.tanh(input_new + reset_gate * hidden_new)
        return new_gate + update_gate * (hidden - new_gate)


class MPNNconv(paddle.nn.Layer):
    def __init__(
        self,
        node_in_feats,
        edge_in_feats,
        node_out_feats=128,
        edge_hidden_feats=32,
    ):
        super().__init__()
        self.project_node_feats = paddle.nn.Sequential(
            paddle.nn.Linear(node_in_feats, node_out_feats),
            paddle.nn.ReLU(),
        )
        edge_network = paddle.nn.Sequential(
            paddle.nn.Linear(edge_in_feats, edge_hidden_feats),
            paddle.nn.ReLU(),
            paddle.nn.Linear(edge_hidden_feats, node_out_feats * node_out_feats),
        )
        self.gnn_layer = NNConv(
            in_size=node_out_feats,
            out_size=node_out_feats,
            edge_network=edge_network,
        )
        self.gru = HigherOrderGRUCell(node_out_feats, node_out_feats)

    def forward(self, edges, num_nodes, node_feats, edge_feats):
        node_feats = self.project_node_feats(node_feats)
        messages = paddle.nn.functional.relu(
            self.gnn_layer(edges, num_nodes, node_feats, edge_feats)
        )
        return self.gru(messages, node_feats)


class GEGNNBinary(RuntimeMixin, paddle.nn.Layer):
    """GE-GNN for binary activity coefficients."""

    @staticmethod
    def activity_coefficients(excess_gibbs_energy, x1, derivative):
        """Convert ``G^E`` and its composition derivative to ``ln(gamma)``."""
        gamma1 = excess_gibbs_energy + (1.0 - x1) * derivative
        gamma2 = excess_gibbs_energy - x1 * derivative
        return paddle.concat([gamma1, gamma2], axis=1)

    def __init__(
        self,
        in_dim=74,
        hidden_dim=256,
        mlp_activation="relu",
        property_name="gamma",
        edge_in_feats=1,
        execution_backend="eager",
        runtime_options=None,
    ):
        super().__init__()
        self._init_runtime(execution_backend, runtime_options)
        if edge_in_feats not in (1, 3):
            raise ValueError("edge_in_feats must be 1 or 3.")
        self.edge_in_feats = edge_in_feats
        self.conv1 = HigherOrderGraphConv(in_dim, hidden_dim)
        self.conv2 = HigherOrderGraphConv(hidden_dim, hidden_dim)
        self.global_conv1 = MPNNconv(
            node_in_feats=hidden_dim,
            edge_in_feats=edge_in_feats,
            node_out_feats=hidden_dim,
            edge_hidden_feats=32,
        )
        self.mlp_activation = getattr(paddle.nn.functional, mlp_activation)
        self.mfp_trans = paddle.nn.Linear(hidden_dim + 1, hidden_dim + 1)
        self.classify1 = paddle.nn.Linear(hidden_dim + 1, hidden_dim)
        self.classify2 = paddle.nn.Linear(hidden_dim, hidden_dim)
        self.classify3 = paddle.nn.Linear(hidden_dim, 1)
        if isinstance(property_name, (list, tuple)):
            property_name = property_name[0]
        self.property_name = property_name

    @staticmethod
    def _atom_features(symbol_features, properties):
        properties = paddle.to_tensor(properties, dtype="int64")
        degree, valence, charge, radicals, hybrid, aromatic, hydrogens = paddle.unbind(
            properties, axis=1
        )
        hybrid_types = paddle.to_tensor(
            [
                int(HybridizationType.SP),
                int(HybridizationType.SP2),
                int(HybridizationType.SP3),
                int(HybridizationType.SP3D),
                int(HybridizationType.SP3D2),
            ],
            dtype="int64",
        )

        def one_hot(values, size):
            # Values outside the reference vocabulary have all-zero encoding.
            indices = paddle.where((values >= 0) & (values < size), values, size)
            return paddle.nn.functional.one_hot(indices, size + 1)[:, :size]

        return paddle.concat(
            [
                symbol_features,
                one_hot(degree, 11).cast("float32"),
                one_hot(valence, 7).cast("float32"),
                charge.reshape([-1, 1]).cast("float32"),
                radicals.reshape([-1, 1]).cast("float32"),
                (hybrid.unsqueeze(1) == hybrid_types).cast("float32"),
                aromatic.reshape([-1, 1]).cast("float32"),
                one_hot(hydrogens, 5).cast("float32"),
            ],
            axis=1,
        )

    @staticmethod
    def _tensor_inputs(data):
        # Keep PGL objects outside the compiled composition derivative.
        inputs = {
            key: paddle.as_tensor(data[key])
            for key in (
                "x1",
                "hba1",
                "hbd1",
                "hba2",
                "hbd2",
                "atom_properties1",
                "atom_properties2",
            )
        }
        for key in ("g1", "g2"):
            graph = data[key].tensor()
            inputs[key] = (graph.edges, graph.node_feat["feat"], graph.graph_node_id)
        return inputs

    def _component_features(self, data, batch_size):
        edges1, features1, ids1 = data["g1"]
        edges2, features2, ids2 = data["g2"]
        h1 = self._atom_features(features1, data["atom_properties1"])
        h2 = self._atom_features(features2, data["atom_properties2"])
        h1 = paddle.nn.functional.relu(self.conv1(edges1, h1))
        h1 = paddle.nn.functional.relu(self.conv2(edges1, h1))
        h2 = paddle.nn.functional.relu(self.conv1(edges2, h2))
        h2 = paddle.nn.functional.relu(self.conv2(edges2, h2))
        hg1 = scatter_mean(h1, ids1, dim=0, dim_size=batch_size)
        hg2 = scatter_mean(h2, ids2, dim=0, dim_size=batch_size)

        hba1 = data["hba1"].astype("float32").reshape([-1, 1])
        hbd1 = data["hbd1"].astype("float32").reshape([-1, 1])
        hba2 = data["hba2"].astype("float32").reshape([-1, 1])
        hbd2 = data["hbd2"].astype("float32").reshape([-1, 1])
        inter_hb = paddle.minimum(hba1, hbd2) + paddle.minimum(hbd1, hba2)
        intra_hb1 = paddle.minimum(hba1, hbd1)
        intra_hb2 = paddle.minimum(hba2, hbd2)
        if self.edge_in_feats == 1:
            edge_features = paddle.stack(
                [inter_hb, inter_hb, intra_hb1, intra_hb2], axis=1
            ).reshape([-1, 1])
        else:
            edge_features = paddle.stack(
                [
                    paddle.concat([inter_hb, intra_hb1, intra_hb2], axis=1),
                    paddle.concat([inter_hb, intra_hb2, intra_hb1], axis=1),
                    paddle.concat([inter_hb, intra_hb1, intra_hb1], axis=1),
                    paddle.concat([inter_hb, intra_hb2, intra_hb2], axis=1),
                ],
                axis=1,
            ).reshape([-1, 3])
        pair_edges = paddle.to_tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype="int64")
        offsets = (2 * paddle.arange(batch_size, dtype="int64")).reshape([-1, 1, 1])
        edges = (pair_edges + offsets).reshape([-1, 2])
        node_features = paddle.stack([hg1, hg2], axis=1).reshape([2 * batch_size, -1])
        output = self.global_conv1(edges, 2 * batch_size, node_features, edge_features)
        output = output.reshape([batch_size, 2, -1])
        return paddle.concat([output[:, 0], output[:, 1]], axis=0)

    def _excess_gibbs_energy(self, x1, component_features):
        batch_size = x1.shape[0]
        component1 = paddle.concat([component_features[:batch_size], x1], axis=1)
        component2 = paddle.concat([component_features[batch_size:], 1.0 - x1], axis=1)
        component1 = self.mlp_activation(self.mfp_trans(component1))
        component2 = self.mlp_activation(self.mfp_trans(component2))
        pooled_features = 0.5 * (component1 + component2)
        output = self.mlp_activation(self.classify1(pooled_features))
        output = self.mlp_activation(self.classify2(output))
        return self.classify3(output)

    def _forward(self, data, create_graph=False):
        return self._forward_tensor(self._tensor_inputs(data), create_graph)

    @runtime_boundary("forward")
    def _forward_tensor(self, data, create_graph):
        x1 = paddle.to_tensor(data["x1"], dtype="float32").reshape([-1, 1])
        x1.stop_gradient = False
        if create_graph:
            component_features = self._component_features(data, x1.shape[0])
        else:
            with paddle.no_grad():
                component_features = self._component_features(data, x1.shape[0])
        # Evaluation still needs dG^E/dx1 under BaseTrainer's no_grad context.
        with paddle.enable_grad():
            excess_gibbs_energy = self._excess_gibbs_energy(x1, component_features)
            derivative = paddle.grad(
                outputs=excess_gibbs_energy,
                inputs=x1,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
        return self.activity_coefficients(excess_gibbs_energy, x1, derivative)

    def forward(self, data, return_loss=True, return_prediction=True):
        assert (
            return_loss or return_prediction
        ), "At least one of return_loss or return_prediction must be True."
        pred = self._forward(data, create_graph=self.training and return_loss)

        loss_dict = {}
        if return_loss:
            label = paddle.to_tensor(data[self.property_name], dtype=pred.dtype)
            loss_dict["loss"] = paddle.nn.functional.mse_loss(input=pred, label=label)

        prediction = {}
        if return_prediction:
            prediction[self.property_name] = pred
        return {"loss_dict": loss_dict, "pred_dict": prediction}

    def predict(self, samples):
        is_list = isinstance(samples, list)
        samples = samples if is_list else [samples]

        results = []
        for sample in samples:
            output = self._forward(sample).numpy()[0]
            results.append({self.property_name: output})

        return results if is_list else results[0]
