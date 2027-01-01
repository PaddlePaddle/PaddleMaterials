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

"""Trainer/Predictor workflow contract for property models with a CINN boundary.

Each model contributes a WorkflowCase; the assertions themselves live in
cinn_workflow_harness so adding a model does not duplicate a test body.
"""

from __future__ import annotations

import numpy as np
import paddle
import pgl
import pytest
from cinn_workflow_harness import WorkflowCase
from cinn_workflow_harness import assert_gpu_cinn_matches_eager
from cinn_workflow_harness import assert_predictor_matches_checkpoint
from cinn_workflow_harness import assert_resume_parity
from cinn_workflow_harness import patch_cinn_runtime
from cinn_workflow_harness import requires_gpu_cinn

import ppmat.models.common.cinn as cinn_module
from ppmat.datasets.collate_fn import DefaultCollator
from ppmat.models.comformer.comformer import iComformer
from ppmat.models.dimenetpp.dimenetpp import DimeNetPlusPlus
from ppmat.models.megnet.megnet import MEGNetPlus
from ppmat.predictor import PropertyPredictor

PROPERTY = "formation_energy_per_atom"

MEGNET_PARAMS = {
    "dim_node_embedding": 4,
    "dim_edge_embedding": 6,
    "nblocks": 1,
    "hidden_layer_sizes_input": [8, 4],
    "hidden_layer_sizes_conv": [8, 8, 4],
    "hidden_layer_sizes_output": [8, 4],
    "nlayers_set2set": 1,
    "niters_set2set": 2,
    "bond_expansion_cfg": {
        "rbf_type": "Gaussian",
        "initial": 0.0,
        "final": 5.0,
        "num_centers": 6,
        "width": 0.5,
    },
}

DIMENETPP_PARAMS = {
    "out_channels": 1,
    "hidden_channels": 8,
    "num_blocks": 1,
    "int_emb_size": 4,
    "basis_emb_size": 2,
    "out_emb_channels": 8,
    "num_spherical": 2,
    "num_embeddings": 95,
    "num_radial": 2,
    "cutoff": 7.0,
    "num_before_skip": 1,
    "num_after_skip": 1,
    "num_output_layers": 1,
    "readout": "mean",
    "loss_type": "mse_loss",
}


def _loader(samples):
    return paddle.io.DataLoader(
        samples,
        batch_size=2,
        shuffle=False,
        collate_fn=DefaultCollator(),
        return_list=True,
    )


def _predictor_config(class_name, init_params, checkpoint_path, backend):
    return {
        "Model": {
            "__class_name__": class_name,
            "__init_params__": dict(init_params),
        },
        "Execution": {
            "backend": backend,
            "__init_params__": {"full_graph": False},
        },
        "Predict": {
            "checkpoint_path": str(checkpoint_path),
            "eval_with_no_grad": True,
            "graph_converter": {
                "__class_name__": "FindPointsInSpheres",
                "__init_params__": {"cutoff": 4.0, "num_cpus": 1},
            },
        },
    }


# ------------------------------------------------------------------- MEGNet


def _megnet_graph(atom_types):
    return pgl.Graph(
        np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        num_nodes=2,
        node_feat={"atom_types": np.asarray(atom_types, dtype=np.int64)},
        edge_feat={"bond_dist": np.asarray([1.0, 1.0], dtype=np.float32)},
    )


def _megnet_loader():
    return _loader(
        [
            {"graph": _megnet_graph([1, 8]), PROPERTY: np.float32([0.25])},
            {"graph": _megnet_graph([6, 7]), PROPERTY: np.float32([-0.75])},
        ]
    )


def _megnet_model(backend):
    with paddle.utils.unique_name.guard():
        paddle.seed(2026)
        return MEGNetPlus(**MEGNET_PARAMS, execution_backend=backend)


# --------------------------------------------------------------- DimeNet++


def _dimenetpp_graph(atom_types, coordinate_shift=0.0):
    num_nodes = len(atom_types)
    coordinates = (
        np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )[:num_nodes]
        + coordinate_shift
    )
    edges = np.asarray(
        [
            [source, destination]
            for source in range(num_nodes)
            for destination in range(num_nodes)
            if source != destination
        ],
        dtype=np.int64,
    )
    return pgl.Graph(
        edges=edges,
        num_nodes=num_nodes,
        node_feat={
            "atom_types": np.asarray(atom_types, dtype=np.int64),
            "frac_coords": coordinates / 10.0,
            "cart_coords": coordinates,
            "lattice": (np.eye(3, dtype=np.float32) * 10.0).reshape([1, 3, 3]),
            "num_atoms": np.asarray([num_nodes], dtype=np.int64),
        },
        edge_feat={
            "pbc_offset": np.zeros([edges.shape[0], 3], dtype=np.int64),
            "num_edges": np.asarray([edges.shape[0]], dtype=np.int64),
        },
    )


def _dimenetpp_loader():
    return _loader(
        [
            {"graph": _dimenetpp_graph([1, 8, 14]), PROPERTY: np.float32([0.25])},
            {
                "graph": _dimenetpp_graph([6, 7, 8], coordinate_shift=0.125),
                PROPERTY: np.float32([-0.75]),
            },
        ]
    )


def _dimenetpp_model(backend):
    with paddle.utils.unique_name.guard():
        paddle.seed(2026)
        model = DimeNetPlusPlus(**DIMENETPP_PARAMS, execution_backend=backend)
    # Deterministic Bessel frequencies keep eager and compiled runs comparable.
    model.rbf.freq.set_value(
        paddle.arange(1, model.rbf.freq.shape[0] + 1, dtype="float32") * np.pi
    )
    return model


CASES = [
    WorkflowCase(
        name="megnet",
        model_cls=MEGNetPlus,
        make_model=_megnet_model,
        make_loader=_megnet_loader,
        predictor_config=lambda checkpoint, backend: _predictor_config(
            "MEGNetPlus",
            {**MEGNET_PARAMS, "property_name": PROPERTY},
            checkpoint,
            backend,
        ),
        predictor_cls=PropertyPredictor,
        property_names={PROPERTY},
        optimizer_kwargs={"beta1": 0.9, "beta2": 0.999},
    ),
    WorkflowCase(
        name="dimenetpp",
        model_cls=DimeNetPlusPlus,
        make_model=_dimenetpp_model,
        make_loader=_dimenetpp_loader,
        predictor_config=lambda checkpoint, backend: _predictor_config(
            "DimeNetPlusPlus",
            {**DIMENETPP_PARAMS, "property_names": PROPERTY},
            checkpoint,
            backend,
        ),
        predictor_cls=PropertyPredictor,
        property_names={PROPERTY},
    ),
]


@pytest.fixture(params=CASES, ids=lambda case: case.name)
def case(request, monkeypatch):
    patch_cinn_runtime(monkeypatch, request.param.model_cls)
    return request.param


def test_trainer_checkpoint_resume_matches_uninterrupted_training(case, tmp_path):
    assert_resume_parity(case, tmp_path)


def test_property_predictor_loads_checkpoint_and_batches_cifs(case, tmp_path):
    assert_predictor_matches_checkpoint(case, tmp_path)


@pytest.fixture
def cpu_ast(monkeypatch):
    # Exercise AST capture with real gradients on CPU without a CINN build.
    def compile_on_cpu(function, *, full_graph, input_spec):
        return paddle.jit.to_static(
            function, input_spec=input_spec, full_graph=full_graph
        )

    monkeypatch.setattr(cinn_module, "compile_cinn", compile_on_cpu)
    monkeypatch.setattr(cinn_module.CINN_BACKEND, "validate", lambda *a, **k: None)


@pytest.mark.parametrize("workflow", CASES, ids=lambda case: case.name)
def test_dynamic_training_reuses_program_across_validation(workflow, cpu_ast):
    eager = workflow.make_model("eager")
    model = workflow.make_model("cinn")
    model.set_state_dict(eager.state_dict())
    model.set_runtime_options({"cinn": {"full_graph": True}})

    for training, atoms in [(True, [1, 8, 14]), (False, [6, 7, 8]), (True, [1, 8])]:
        # Keep two structures per batch while varying atom, edge and triplet counts.
        samples = []
        for species in (atoms, [6, 7, 8]):
            graph = _dimenetpp_graph(species)
            graph.edge_feat["bond_dist"] = np.ones(graph.num_edges, dtype="float32")
            samples.append({"graph": graph, PROPERTY: np.float32([0.25])})
        batch = next(iter(_loader(samples)))
        for layer in (eager, model):
            if training:
                layer.train()
            else:
                layer.eval()
            layer.clear_gradients()
        with paddle.set_grad_enabled(training):
            expected = eager(batch)["loss_dict"]["loss"]
            actual = model(batch)["loss_dict"]["loss"]
            np.testing.assert_allclose(
                actual.numpy(), expected.numpy(), rtol=1e-4, atol=1e-5
            )
            if training:
                expected.backward()
                actual.backward()
                for left, right in zip(eager.parameters(), model.parameters()):
                    assert (left.grad is None) == (right.grad is None)
                    if left.grad is not None:
                        np.testing.assert_allclose(
                            left.grad.numpy(), right.grad.numpy(), rtol=1e-4, atol=1e-5
                        )

    for mode in ("train", "eval"):
        runtime = model._runtime_cache[("cinn", mode, "forward")]
        assert len(runtime.programs) == 1
        assert next(iter(runtime.programs.values())).get_traced_count() == 1


def _comformer_graph(rng, n):
    basis = (4 * np.eye(3) + rng.normal(size=(3, 3)) * 0.3).astype("float32")
    edges = np.asarray([(i, j) for i in range(n) for j in range(n) if i != j], "int64")
    return pgl.Graph(
        edges=edges,
        num_nodes=n,
        node_feat={
            "node_feat": rng.normal(size=(n, 92)).astype("float32"),
            "atom_lat": np.repeat(basis[None], n, axis=0),
        },
        edge_feat={
            "r": rng.normal(size=(len(edges), 3)).astype("float32"),
            "nei": np.repeat(basis[None], len(edges), axis=0),
        },
    )


@pytest.mark.parametrize("backend", ["eager", "cinn"])
def test_comformer_reuse_projections_matches_checkpoint(backend, cpu_ast):
    paddle.seed(73)
    rng = np.random.default_rng(73)
    params = dict(
        conv_layers=2,
        node_features=32,
        edge_features=32,
        triplet_input_features=32,
        fc_features=32,
    )
    reference = iComformer(**params)
    # Nonzero offsets exercise the bias terms of both composed projections.
    for name, param in reference.named_parameters():
        if name.endswith(".bias"):
            param.set_value(paddle.randn(param.shape) * 0.06)
    model = iComformer(
        **params,
        reuse_projections=True,
        execution_backend=backend,
        runtime_options={"cinn": {"full_graph": True}},
    )
    assert model.state_dict().keys() == reference.state_dict().keys()
    model.set_state_dict(reference.state_dict())

    for training, sizes in [(False, (5, 4)), (True, (7, 6)), (True, (4, 4))]:
        batch = {
            "graph": pgl.Graph.batch(
                [_comformer_graph(rng, n) for n in sizes]
            ).tensor(),
            PROPERTY: paddle.to_tensor([[0.25], [-0.75]]),
        }
        for layer in (reference, model):
            layer.train() if training else layer.eval()
            layer.clear_gradients()
        with paddle.set_grad_enabled(training):
            expected, actual = reference(batch), model(batch)
            np.testing.assert_allclose(
                actual["pred_dict"][PROPERTY].numpy(),
                expected["pred_dict"][PROPERTY].numpy(),
                rtol=1e-4,
                atol=1e-4,
            )
            if training:
                expected["loss_dict"]["loss"].backward()
                actual["loss_dict"]["loss"].backward()
                for left, right in zip(reference.parameters(), model.parameters()):
                    assert (left.grad is None) == (right.grad is None)
                    if left.grad is not None:
                        np.testing.assert_allclose(
                            left.grad.numpy(), right.grad.numpy(), rtol=1e-3, atol=1e-4
                        )
    if backend == "cinn":
        runtime = model._runtime_cache[("cinn", "train", "forward")]
        assert len(runtime.programs) == 1
        assert next(iter(runtime.programs.values())).get_traced_count() == 1


def test_comformer_projection_reuse_requires_single_head():
    with pytest.raises(ValueError, match="single-head"):
        iComformer(reuse_projections=True, edge_layer_head=2)
    with pytest.raises(TypeError, match="boolean"):
        iComformer(reuse_projections="false")


@requires_gpu_cinn
@pytest.mark.parametrize("gpu_case", CASES, ids=lambda case: case.name)
def test_gpu_cinn_matches_eager(gpu_case, tmp_path):
    assert_gpu_cinn_matches_eager(gpu_case, tmp_path)
