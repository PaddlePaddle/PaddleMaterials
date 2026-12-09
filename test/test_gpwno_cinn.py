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

import numpy as np
import paddle
import pytest
from cinn_workflow_harness import gpu_cinn_or_skip
from cinn_workflow_harness import requires_gpu_cinn
from omegaconf import OmegaConf
from pymatgen.core import Lattice
from pymatgen.core import Structure
from test_gpwno import GPWNO
from test_gpwno import prepare_density_inputs
from test_gpwno import small_model_params

from ppmat.datasets.build_grid import BuildGrid
from ppmat.predictor import FieldPredictor
from ppmat.predictor import base as predictor_base
from ppmat.utils.execution import configure_execution_backend


@requires_gpu_cinn
@pytest.mark.parametrize("periodic", [False, True])
def test_gpu_cinn_training_checkpoint_and_prediction(periodic, tmp_path, monkeypatch):
    """Validate released FFNO configurations, gradients and restored inference."""
    gpu_cinn_or_skip()
    paddle.seed(42)
    params = small_model_params(
        pbc=periodic,
        use_max_cell=not periodic,
        equivariant_frame=not periodic,
        using_ff=True,
    )
    model = GPWNO(**params)
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    vocab = {"atom": {"num_embeddings": 3, "atomic_number_to_id": {1: 0, 6: 1, 8: 2}}}
    positions = np.asarray(
        [[0, 0.3, 0.4], [1.1, 0.3, 0.4], [0.2, 1.2, 0.4], [0.3, 0.4, 1.3]],
        dtype="float32",
    )
    grid = BuildGrid(format="array")(
        {
            "shape": [2, 2, 2],
            "origin": np.asarray([0.5, 0.6, 0.7]),
            "voxel_vectors": np.eye(3) * 2,
        }
    )
    data = prepare_density_inputs(
        model,
        paddle.to_tensor([1, 0, 2, 0], dtype="int64"),
        paddle.to_tensor(positions),
        paddle.to_tensor(grid.cartesian_coordinates(), dtype="float32").reshape(
            [1, 8, 3]
        ),
        paddle.zeros([4], dtype="int64"),
        {"cell": paddle.eye(3).unsqueeze(0) * 4},
    )
    data["density"] = paddle.ones([1, 8])
    optimizer = paddle.optimizer.SGD(learning_rate=1e-3, parameters=model.parameters())
    eager_loss = model(data)["loss_dict"]["loss"]
    eager_loss.backward()
    gradients = {
        name: parameter.grad.numpy().copy()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    optimizer.step()
    expected_weights = {
        name: value.numpy().copy() for name, value in model.state_dict().items()
    }
    model.eval()
    with paddle.no_grad():
        expected = model(data, return_loss=False)["pred_dict"]["density"].numpy()
    model.clear_gradients()
    model.set_state_dict(initial)
    configure_execution_backend(model, "cinn", owner="Test")
    model.train()
    actual_loss = model(data)["loss_dict"]["loss"]
    actual_loss.backward()
    np.testing.assert_allclose(
        actual_loss.numpy(), eager_loss.numpy(), rtol=2e-4, atol=2e-5
    )
    for name, parameter in model.named_parameters():
        if name not in gradients:
            assert parameter.grad is None
        else:
            assert np.isfinite(parameter.grad.numpy()).all(), name
            np.testing.assert_allclose(
                parameter.grad.numpy(),
                gradients[name],
                rtol=2e-4,
                atol=2e-5,
                err_msg=name,
            )
    optimizer.step()
    optimizer.clear_grad()
    assert tuple(model.state_dict()) == tuple(initial)
    for name, value in model.state_dict().items():
        np.testing.assert_allclose(
            value.numpy(), expected_weights[name], rtol=2e-4, atol=2e-5, err_msg=name
        )

    checkpoint = tmp_path / "best.pdparams"
    paddle.save(model.state_dict(), str(checkpoint))
    converter = {
        "__class_name__": "GPWNOGraphConverter",
        "__init_params__": {"pbc": periodic},
    }
    config = {
        "Model": {"__class_name__": "GPWNO", "__init_params__": params},
        "Execution": {"backend": "cinn", "__init_params__": {"full_graph": False}},
        "Predict": {
            "graph_converter": converter,
        },
    }
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(config), config_path)
    monkeypatch.setattr(predictor_base, "build_vocab", lambda name: vocab)
    paddle.seed(42)
    predictor = FieldPredictor(
        config_path=str(config_path), checkpoint_path=str(checkpoint), device="gpu:0"
    )
    structure = Structure(
        Lattice.cubic(4), ["C", "H", "O", "H"], positions, coords_are_cartesian=True
    )
    full = predictor.from_structures(structure, grid, grid_batch_size=8)["density"]
    chunked = predictor.from_structures(structure, grid, grid_batch_size=4)["density"]
    np.testing.assert_allclose(full.numpy(), expected[0], rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(chunked.numpy(), full.numpy(), rtol=2e-4, atol=2e-5)
    assert set(predictor.model._runtime_cache) == {("cinn", "eval", "forward")}
