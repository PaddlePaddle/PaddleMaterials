"""Small, path-independent SevenNet integration tests."""

import os
import subprocess
import sys
from pathlib import Path

import paddle
import pytest
from pymatgen.core import Lattice, Structure

from ppmat.models import SevenNet, SevenNetGraphConverter
from ppmat.models.sevennet.sevennet import init_model_config
from ppmat.utils.eager_comp_setting import setting_eager_mode


def _model_and_graph():
    setting_eager_mode(True, ["concat_grad"])
    config = init_model_config(
        {
            "chemical_species": "Hf, O",
            "channel": 4,
            "cutoff": 3.0,
            "num_convolution_layer": 3,
            "conv_denominator": 1.0,
        }
    )
    graph = SevenNetGraphConverter(cutoff=3.0)(
        Structure(Lattice.cubic(8.0), ["Hf", "O"], [[0, 0, 0], [0.1, 0, 0]])
    )
    return SevenNet(config), graph


def _check_forward_predict_and_backward():
    import numpy as np

    model, graph = _model_and_graph()
    data = {
        "graph": graph,
        "energy_per_atom": paddle.zeros([1, 1]),
        "force": paddle.zeros([2, 3]),
        "stress": paddle.zeros([1, 3, 3]),
    }
    result = model(data)
    assert set(result["pred_dict"]) == {"energy_per_atom", "force", "stress"}
    assert tuple(result["pred_dict"]["energy_per_atom"].shape) == (1, 1)
    assert tuple(result["pred_dict"]["stress"].shape) == (1, 3, 3)
    for name in data.keys() - {"graph"}:
        assert tuple(result["pred_dict"][name].shape) == tuple(data[name].shape)
    assert bool(paddle.isfinite(result["loss_dict"]["loss"]).item())

    result["loss_dict"]["loss"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())

    prediction = model.predict(graph)
    assert prediction["force"].shape == (2, 3)
    assert prediction["stress"].shape == (6,)

    standard = model._to_training_predictions(
        {"graph": graph},
        {
            "energy": paddle.to_tensor([2.0]),
            "force": paddle.zeros([2, 3]),
            "stress": paddle.to_tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        },
    )
    np.testing.assert_allclose(
        standard["stress"].numpy(),
        -160.21766208 * np.array([[[1, 4, 6], [4, 2, 5], [6, 5, 3]]]),
        rtol=1e-6,
    )

    translated = Structure(Lattice.cubic(8.0), ["Hf", "O"], [[0, 0, 0], [0.1, 0, 0]])
    translated.translate_sites(
        range(2),
        [123.123456, -20.876543, 17.12345],
        frac_coords=False,
        to_unit_cell=False,
    )
    translated_graph = SevenNetGraphConverter(cutoff=3.0)(translated)
    np.testing.assert_allclose(
        translated_graph.edge_feat["bond_vec"],
        graph.numpy().edge_feat["bond_vec"],
        atol=1e-6,
        rtol=0,
    )


def test_chemical_species_configuration_is_deterministic():
    config = init_model_config({"chemical_species": "O, Hf, O"})
    assert config["chemical_species"] == ["Hf", "O"]
    assert config["_type_map"] == {72: 0, 8: 1}


def test_forward_predict_and_backward():
    # Prim settings are process-wide. Run this check in its own interpreter.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])"
            "['_check_forward_predict_and_backward']()",
            str(Path(__file__).resolve()),
        ],
        env={**os.environ, "FLAGS_new_einsum": "0"},
        check=True,
        timeout=90,
    )


def test_parallel_mode_reports_unsupported():
    with pytest.raises(NotImplementedError, match="serial model"):
        SevenNet({}, parallel=True)


def test_mpf_configuration_matches_checkpoint_package():
    from omegaconf import OmegaConf

    from ppmat.models import build_model

    name = "sevennet0_22may2024"
    recipe = (
        Path(__file__).resolve().parents[3]
        / "interatomic_potentials"
        / "configs"
        / "sevennet"
        / f"{name}.yaml"
    )
    config = OmegaConf.to_container(OmegaConf.load(recipe), resolve=True)
    assert (
        config["Global"]["graph_converter"]["__init_params__"]["cutoff"]
        == config["Model"]["__init_params__"]["model_config"]["cutoff"]
    )
    assert config["Trainer"]["pretrained_model_path"].endswith(
        "/checkpoints/best.pdparams"
    )
    for split in ("train", "val", "test"):
        params = config["Dataset"][split]["dataset"]["__init_params__"]
        assert "/MPF_2021_2_8/" in params["path"]
        assert params["build_structure_cfg"]["canocial"] is False
    package_path = os.environ.get("SEVENNET_MPF_PACKAGE")
    if not package_path:
        pytest.skip("Set SEVENNET_MPF_PACKAGE to the extracted pretrained package")
    package = Path(package_path)
    packaged = OmegaConf.to_container(
        OmegaConf.load(package / f"{name}.yaml"), resolve=True
    )
    assert packaged["Model"] == config["Model"]
    previous = paddle.device.get_device()
    try:
        paddle.set_device("cpu")
        model = build_model(config["Model"])
        state = paddle.load(str(package / "checkpoints" / "best.pdparams"))
        missing, extra = model.set_state_dict(state)
        assert not missing and not extra
        assert set(model.state_dict()) == set(state)
        for key, value in model.state_dict().items():
            if value.numel():
                assert paddle.equal_all(value, state[key]).item(), key
    finally:
        paddle.set_device(previous)


def test_pretrained_predictions_match_upstream():
    asset_path = os.environ.get("SEVENNET_REVIEW_ASSETS")
    if not asset_path:
        pytest.skip("Set SEVENNET_REVIEW_ASSETS to the extracted review archives")

    import numpy as np
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor

    from ppmat.predictor import PotentialPredictor

    assets = Path(asset_path)
    model_dir = assets / "sevennet0"
    reference_dir = assets / "sevennet-validation-data" / "sevennet0_reference"
    predictor = PotentialPredictor(
        config_path=str(model_dir / "sevennet0.yaml"),
        checkpoint_path=str(model_dir / "checkpoints/latest.pdparams"),
        device="gpu:0",
    )
    tolerances = {"energy": 1e-4, "force": 1e-5, "stress": 1e-6}
    maximum = dict.fromkeys(tolerances, 0.0)
    structures = sorted(reference_dir.glob("*.extxyz"))
    assert len(structures) == 8, f"Expected eight references in {reference_dir}"
    for path in structures:
        structure = AseAtomsAdaptor.get_structure(read(path))
        predictions = predictor.from_structures(structure)
        with np.load(path.with_name(path.stem + "_torch.npz")) as reference:
            for name, tolerance in tolerances.items():
                prediction = np.asarray(predictions[name])
                target = reference[name].reshape(prediction.shape)
                assert np.isfinite(prediction).all(), f"{path.name}: nonfinite {name}"
                np.testing.assert_allclose(
                    prediction,
                    target,
                    atol=tolerance,
                    rtol=0,
                    err_msg=f"{path.name}: {name}",
                )
                maximum[name] = max(
                    maximum[name], float(np.max(np.abs(prediction - target)))
                )
    print(f"{len(structures)} structures. Maximum absolute errors: {maximum}")


def _check_isolated_atom():
    paddle.set_device("cpu")
    setting_eager_mode(True, ["concat_grad"])
    graph = SevenNetGraphConverter(cutoff=5.0)(
        Structure(Lattice.cubic(30.0), ["H"], [[0, 0, 0]])
    )
    assert graph.num_edges == 0
    model = SevenNet(
        {"chemical_species": ["H"], "channel": 4, "num_convolution_layer": 2}
    )
    result = model(
        {
            "graph": graph,
            "energy_per_atom": paddle.zeros([1]),
            "force": paddle.zeros([1, 3]),
            "stress": paddle.zeros([1, 3, 3]),
        }
    )
    assert paddle.isfinite(result["loss_dict"]["loss"]).item()
    assert paddle.equal_all(result["pred_dict"]["force"], paddle.zeros([1, 3])).item()
    assert paddle.equal_all(
        result["pred_dict"]["stress"], paddle.zeros_like(result["pred_dict"]["stress"])
    ).item()
    assert tuple(result["pred_dict"]["stress"].shape[-2:]) == (3, 3)
    result["loss_dict"]["loss"].backward()


def test_isolated_atom_forward_and_backward():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_isolated_atom']()",
            str(Path(__file__).resolve()),
        ],
        env={**os.environ, "FLAGS_new_einsum": "0"},
        check=True,
        timeout=90,
    )
