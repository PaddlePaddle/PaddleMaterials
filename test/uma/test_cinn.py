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

"""Keep the new backend boundary transparent to the existing eager workflow."""

import numpy as np
import paddle

from ppmat.datasets.collate_fn import DefaultCollator
from ppmat.models import UMA


def test_tensor_boundary_preserves_graph_forward_and_gradients(uma_samples):
    paddle.seed(23)
    model = UMA(
        sphere_channels=16,
        edge_channels=16,
        hidden_channels=16,
        num_distance_basis=16,
        num_layers=1,
    )
    keys = set(model.state_dict())
    batch = DefaultCollator()(uma_samples)
    paddle.seed(71)
    expected = model(batch)
    calls = []

    def observe(name, function, *args, **kwargs):
        calls.append((name, [tuple(value.shape) for value in args]))
        return function(*args, **kwargs)

    model._run_runtime = observe
    paddle.seed(71)
    actual = model(batch)
    assert calls and calls[0][0] == "forward"
    for key, value in actual["pred_dict"].items():
        np.testing.assert_array_equal(value.numpy(), expected["pred_dict"][key].numpy())
        assert np.isfinite(value.numpy()).all()
    actual["loss_dict"]["loss"].backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert keys == set(model.state_dict())
    model.set_execution_backend("cinn")
    model.set_execution_backend("eager")
    assert keys == set(model.state_dict())
