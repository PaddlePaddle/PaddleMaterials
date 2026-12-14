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

"""End-to-end smoke tests on a short linear polymer, independent of Uni-Core/PyG."""

import json
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

from ppmat.datasets import build_dataloader
from ppmat.datasets.prepare_polyconfm_chain import make_record
from ppmat.models import build_model


def polymer(units):
    r = make_record("[*]CCOC[*]", units, np.linspace(-1, 1, 768))
    r["coords"] = np.tile(r["template"][None], (units, 1, 1))
    r["quaternions"] = np.tile(np.array([[1, 0, 0, 0]], dtype="float32"), (units, 1))
    r["target"] = np.float32(-2.3)
    r["condition"] = np.array([2.0, 1.0, 40.0, 2.0, 100.0], dtype="float32")
    r["design_atoms"] = np.array([0, 1, 2, 1, 0])
    r["design_bonds"] = np.diag(np.ones(4, dtype="int64"), k=1)
    r["design_bonds"] += r["design_bonds"].T.copy()
    return r


@pytest.mark.parametrize("task", ["conformation", "property", "design"])
def test_polyconfm(task, tmp_path):
    paddle.seed(17)
    root = Path(__file__).resolve().parents[1]
    family = "property_prediction" if task == "property" else "structure_generation"
    config = OmegaConf.to_container(
        OmegaConf.load(root / family / "configs" / "polyconfm" / f"{task}.yaml")
    )
    records = [polymer(2), polymer(3)]
    if task != "conformation":
        for r in records:
            r["coords"] = np.stack([r["coords"], r["coords"] + 1])
    for i, r in enumerate(records):
        np.savez(tmp_path / f"{i}.npz", **r)
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("0.npz\n1.npz\n")
    loader = config["Dataset"]["val"]
    loader["dataset"]["__init_params__"]["path"] = str(manifest)
    batch = next(iter(build_dataloader(loader)))
    cfg = config["Model"]
    cfg["__init_params__"].update(
        width=16, heads=2, depth=1, geometry_depth=1, graph_depth=1, steps=3
    )
    model = build_model(cfg)
    loss = model(batch)["loss_dict"]["loss"]
    assert paddle.isfinite(loss).item()
    loss.backward()
    assert any(
        p.grad is not None and paddle.abs(p.grad).max().item() > 0
        for p in model.encoder.parameters()
    )
    paddle.optimizer.Adam(learning_rate=1e-4, parameters=model.parameters()).step()
    model.eval()
    r = dict(batch["records"][0])
    if task == "conformation":
        # Generation from the template needs neither the clean geometry nor its frames.
        del r["coords"], r["quaternions"]
        out = model.sample(r)
        assert list(out["coordinates"].shape) == [len(r["graph_x"]), 3]
        assert paddle.isfinite(out["coordinates"]).all().item()
        eye = paddle.eye(3).expand(out["rotations"].shape)
        np.testing.assert_allclose(
            (out["rotations"] @ out["rotations"].transpose([0, 2, 1])).numpy(),
            eye.numpy(),
            atol=1e-5,
        )
    elif task == "design":
        del r["design_atoms"], r["design_bonds"]
        out = model.sample(r, num_atoms=7)
        assert list(out["atom_types"].shape) == [7]
        bonds = out["bond_types"].numpy()
        np.testing.assert_array_equal(bonds, bonds.T)
        assert not np.diag(bonds).any()
    else:
        expected = model(batch)["pred_dict"]["target"]
        assert list(expected.shape) == [2, 1]
        np.testing.assert_allclose(
            model.sample(r)["target"].numpy(), expected[0].numpy(), atol=1e-5
        )
        shifted = dict(r, coords=r["coords"] + 5)
        np.testing.assert_allclose(
            model.sample(shifted)["target"].numpy(), expected[0].numpy(), atol=1e-5
        )


def test_offline_record_conversion_and_transfer(tmp_path):
    from types import SimpleNamespace

    from ppmat.datasets.convert_polyconfm import convert

    source = polymer(2)
    row = {
        "repeat_unit_actual_num": 2,
        "repeat_unit_atom_coordinates": source["coords"],
        "repeat_unit_atom_symbols": [
            "C" if int(z) == 6 else "O" for z in source["atoms"]
        ],
        "psmi_rep": source["psmi_rep"],
        "whole_pyg": SimpleNamespace(
            x=source["graph_x"],
            edge_index=source["edge_index"],
            edge_attr=source["edge_attr"],
        ),
        "target": -1.5,
    }
    prop = convert(row, "property")
    np.testing.assert_array_equal(prop["coords"], source["coords"])
    assert prop["target"].item() == -1.5
    row["repeat_unit_pyg"] = SimpleNamespace(
        x=np.array([2, 17]),
        edge_index=np.array([[0, 1], [1, 0]]),
        edge_attr=np.array([1, 1]),
        y=source["condition"],
    )
    design = convert(row, "design", [2, 8, 17])
    np.testing.assert_array_equal(design["design_atoms"], [0, 2])
    np.testing.assert_array_equal(design["design_bonds"], [[0, 1], [1, 0]])

    params = dict(width=16, heads=2, depth=1, graph_depth=1, geometry_depth=1, steps=2)
    cfg = {
        "__class_name__": "PolyConFM",
        "__init_params__": dict(task="conformation", **params),
    }
    original = build_model(cfg)
    checkpoint = str(tmp_path / "pretrain.pdparams")
    paddle.save(original.state_dict(), checkpoint)
    cfg["__init_params__"].update(task="property", encoder_checkpoint=checkpoint)
    tuned = build_model(cfg)
    for key, value in original.encoder.state_dict().items():
        np.testing.assert_array_equal(
            value.numpy(), tuned.encoder.state_dict()[key].numpy()
        )


def test_categorical_last_step_and_single_unit():
    cfg = {
        "__class_name__": "PolyConFM",
        "__init_params__": {
            "task": "design",
            "width": 16,
            "heads": 2,
            "depth": 1,
            "geometry_depth": 1,
            "graph_depth": 1,
            "steps": 1,
            "atom_classes": 2,
            "atom_prior": [0.9, 0.1],
        },
    }
    model = build_model(cfg)
    logits = paddle.to_tensor([[100.0, -100.0], [-100.0, 100.0]])
    current = paddle.to_tensor([1, 0])
    sample = model.head.reverse(logits, current, 1, model.head.atom_prior)
    np.testing.assert_array_equal(sample.numpy(), [0, 1])
    r = {k: paddle.to_tensor(v) for k, v in polymer(1).items()}
    cfg["__init_params__"]["task"] = "conformation"
    chain = build_model(cfg).eval().sample(r)
    assert list(chain["coordinates"].shape) == list(r["template"].shape)


def test_polymer_sampler_legacy_checkpoint_and_geometry(tmp_path):
    from ppmat.sampler import PolymerSampler

    config = {
        "Model": {
            "__class_name__": "PolyConFM",
            "__init_params__": {
                "task": "conformation",
                "width": 16,
                "heads": 2,
                "depth": 1,
                "geometry_depth": 1,
                "graph_depth": 1,
                "steps": 3,
            },
        }
    }
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)
    model = build_model(config["Model"])
    checkpoint = tmp_path / "legacy.pdparams"
    legacy_state = {
        key: value
        for key, value in model.state_dict().items()
        if key != "head.rotation_schedule.angle_cdf"
    }
    paddle.save(legacy_state, str(checkpoint))
    sampler = PolymerSampler(config_path=config_path, checkpoint_path=checkpoint)
    source = polymer(2)
    source_path = tmp_path / "source.npz"
    np.savez(source_path, **source)
    output_path = tmp_path / "geometry.npz"
    result = sampler.sample_file(source_path, output_path, seed=5)
    assert list(result["coordinates"].shape) == [len(source["graph_x"]), 3]

    config["Model"]["__init_params__"]["task"] = "property"
    OmegaConf.save(config, config_path)
    paddle.save(
        build_model(config["Model"]).state_dict(), str(tmp_path / "property.pdparams")
    )
    sampler = PolymerSampler(
        config_path=config_path, checkpoint_path=tmp_path / "property.pdparams"
    )
    prediction = sampler.sample_file(
        source_path, tmp_path / "prediction.npz", geometry=output_path, seed=5
    )
    assert list(prediction["target"].shape) == [1]
    np.testing.assert_allclose(
        prediction["target"],
        sampler.model.sample(
            {
                **{
                    key: paddle.to_tensor(value)
                    for key, value in source.items()
                    if key not in ("coords", "quaternions")
                },
                "coords": paddle.to_tensor(result["local_coordinates"]),
            }
        )["target"].numpy(),
    )


def test_polymer_sampler_rejects_other_missing_parameters(tmp_path):
    from ppmat.sampler import PolymerSampler

    config = {
        "Model": {
            "__class_name__": "PolyConFM",
            "__init_params__": {
                "task": "property",
                "width": 16,
                "heads": 2,
                "depth": 1,
                "geometry_depth": 1,
                "graph_depth": 1,
            },
        }
    }
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)
    state = build_model(config["Model"]).state_dict()
    del state[next(iter(state))]
    checkpoint = tmp_path / "incomplete.pdparams"
    paddle.save(state, str(checkpoint))
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        PolymerSampler(config_path=config_path, checkpoint_path=checkpoint)


def test_polymer_sampler_design_metadata_and_geometry_errors(tmp_path):
    from ppmat.sampler import PolymerSampler

    metadata = {
        "active_atoms": ["C", "N", "O", "F", "S", "*"],
        "max_node": 7,
    }
    metadata_path = tmp_path / "design.json"
    metadata_path.write_text(json.dumps(metadata))
    config = {
        "Model": {
            "__class_name__": "PolyConFM",
            "__init_params__": {
                "task": "design",
                "width": 16,
                "heads": 2,
                "depth": 1,
                "geometry_depth": 1,
                "graph_depth": 1,
                "steps": 3,
                "atom_classes": 6,
                "condition_dim": 5,
            },
        }
    }
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(config, config_path)
    checkpoint = tmp_path / "design.pdparams"
    paddle.save(build_model(config["Model"]).state_dict(), str(checkpoint))
    sampler = PolymerSampler(config_path=config_path, checkpoint_path=checkpoint)
    source_path = tmp_path / "source.npz"
    np.savez(source_path, **polymer(2))
    result = sampler.sample_file(
        source_path,
        tmp_path / "design.npz",
        num_atoms=7,
        metadata=metadata_path,
        seed=5,
    )
    assert {"atom_types", "bond_types", "smiles", "valid_linear_repeat"} <= set(result)

    sampler.model.metadata_path = str(metadata_path)
    assert sampler._metadata()["active_atoms"] == metadata["active_atoms"]

    invalid_geometry = tmp_path / "invalid-geometry.npz"
    np.savez(invalid_geometry, coordinates=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="local_coordinates"):
        sampler.sample_file(
            source_path, tmp_path / "invalid.npz", geometry=invalid_geometry
        )
