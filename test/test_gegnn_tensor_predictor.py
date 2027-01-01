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

import copy
import os
import unittest

import numpy as np
import paddle
import pgl

from ppmat.models.gegnn import GEGNNBinary


def batch():
    def graph():
        return pgl.Graph(
            num_nodes=2,
            edges=np.array([[0, 1], [1, 0], [0, 0], [1, 1]]),
            node_feat={"feat": np.eye(2, 43, dtype="float32")},
        )

    return {
        "g1": pgl.Graph.batch([graph(), graph()]).tensor(),
        "g2": pgl.Graph.batch([graph(), graph()]).tensor(),
        "atom_properties1": paddle.zeros([4, 7], dtype="int64"),
        "atom_properties2": paddle.zeros([4, 7], dtype="int64"),
        "x1": paddle.to_tensor([[0.0], [1.0]]),
        "hba1": paddle.ones([2, 1]),
        "hbd1": paddle.zeros([2, 1]),
        "hba2": paddle.ones([2, 1]),
        "hbd2": paddle.ones([2, 1]),
    }


@unittest.skipUnless(
    os.environ.get("GEGNN_TEST_CINN") == "1", "Optional GPU CINN check"
)
class TestGEGNNRuntime(unittest.TestCase):
    def setUp(self):
        paddle.set_device("gpu:0")
        paddle.seed(2021)

    def test_compiled_training_matches_eager(self):
        eager = GEGNNBinary(hidden_dim=8, mlp_activation="softplus")
        compiled = copy.deepcopy(eager)
        compiled.set_runtime_options({"cinn": {"full_graph": True}})
        compiled.set_execution_backend("cinn")
        data = batch()
        data["gamma"] = paddle.zeros([2, 2])
        expected = eager(data)["loss_dict"]["loss"]
        actual = compiled(data)["loss_dict"]["loss"]
        expected.backward()
        actual.backward()
        np.testing.assert_allclose(
            actual.numpy(), expected.numpy(), rtol=1e-4, atol=1e-5
        )
        for a, b in zip(eager.parameters(), compiled.parameters()):
            np.testing.assert_allclose(
                b.grad.numpy(), a.grad.numpy(), rtol=1e-4, atol=1e-5
            )

    def test_compiled_inputs_do_not_freeze_composition_or_features(self):
        for width in (1, 3):
            eager = GEGNNBinary(
                hidden_dim=8, edge_in_feats=width, mlp_activation="softplus"
            )
            eager.eval()
            compiled = copy.deepcopy(eager)
            compiled.set_runtime_options({"cinn": {"full_graph": True}})
            compiled.set_execution_backend("cinn")
            data = batch()
            for variant in range(3):
                if variant == 1:
                    data["x1"] = 1 - data["x1"]
                elif variant == 2:
                    features = data["g1"].node_feat
                    features["feat"] = paddle.roll(features["feat"], 1, axis=1)
                    data["hbd1"] = data["hbd1"] + 1
                np.testing.assert_allclose(
                    compiled(data, return_loss=False)["pred_dict"]["gamma"].numpy(),
                    eager(data, return_loss=False)["pred_dict"]["gamma"].numpy(),
                    rtol=0,
                    atol=1e-4,
                )
