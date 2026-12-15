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

"""End-to-end download of a published HIENet model package from a local server.

The test builds a tiny synthetic package, serves it from ``127.0.0.1``, and
drives the real by-name loading path (download, unzip, YAML read, vocabulary
build, model build, weight load, prediction) without touching external network
or the user's cache directories.
"""

from __future__ import annotations

import hashlib
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import paddle
import pytest
import yaml
from ase.build import bulk
from pymatgen.io.ase import AseAtomsAdaptor

from ppmat.models import MODEL_REGISTRY
from ppmat.models import build_model
from ppmat.predictor.potential_predictor import PotentialPredictor
from ppmat.utils import download
from ppmat.vocab import VOCAB_MD5_REGISTRY
from ppmat.vocab import VOCAB_REGISTRY
from ppmat.vocab import _build_vocab_from_name

MODEL_NAME = "hienet_mptrj"
ENERGY_KEY = "uncorrected_total_energy"
TOKENS = [
    {"value": "H", "atomic_number": 1},
    {"value": "O", "atomic_number": 8},
    {"value": "Al", "atomic_number": 13},
    {"value": "Fe", "atomic_number": 26},
]
TYPE_MAP = {token["atomic_number"]: index for index, token in enumerate(TOKENS)}
NUM_SPECIES = len(TOKENS)


def _model_config() -> dict:
    return {
        "__class_name__": "HIENet",
        "__init_params__": {
            "property_names": [ENERGY_KEY, "force", "stress"],
            "config": {
                "cutoff": 5.0,
                "irreps_manual": ["4x0e", "4x0e+2x1e", "4x0e"],
                "inv_features": [4, 4],
                "num_invariant_conv": 1,
                "use_comf_embedding": False,
                "lmax": 1,
                "lmax_edge": -1,
                "is_parity": False,
                "radial_basis": {
                    "radial_basis_name": "bessel",
                    "bessel_basis_num": 4,
                },
                "cutoff_function": {
                    "cutoff_function_name": "poly_cut",
                    "poly_cut_p_value": 6,
                },
                "act_radial": "silu",
                "act_scalar": {"e": "silu", "o": "tanh"},
                "act_gate": {"e": "silu", "o": "tanh"},
                "conv_denominator": 1.0,
                "weight_nn_hidden_neurons": [8, 8],
                "use_bias_in_linear": False,
                "_normalize_sph": True,
                "dropout": 0.0,
                "dropout_attn": 0.0,
                "use_species_wise_shift_scale": True,
                "train_shift_scale": False,
                "train_denominator": False,
                "shift": [0.0] * NUM_SPECIES,
                "scale": [1.0] * NUM_SPECIES,
            },
            "loss_type": "huber",
            "huber_loss_delta": 0.01,
            "loss_weights_dict": {"energy": 1.0, "force": 1.0, "stress": 0.01},
        },
    }


def _vocabulary_payload() -> dict:
    return {
        "atom": {
            "type": "element",
            "num_embeddings": NUM_SPECIES,
            "tokens": TOKENS,
        }
    }


def _build_package(root: Path) -> tuple[Path, Path]:
    """Write the synthetic archive and vocabulary JSON under ``root``."""

    vocab_path = root / f"{MODEL_NAME}_vocab.json"
    vocab_path.write_text(json.dumps(_vocabulary_payload()), encoding="utf-8")

    config = {
        "Model": _model_config(),
        "Vocabulary": MODEL_NAME,
        "Predict": {
            "graph_converter": {
                "__class_name__": "HIENetGraphConverter",
                "__init_params__": {"cutoff": 5.0},
            },
            "eval_with_no_grad": False,
        },
    }
    yaml_path = root / f"{MODEL_NAME}.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    # HIENet reads only these two entries from the vocabulary when building the
    # model, so the weights can be generated before any download happens.
    vocab = {
        "atom": {
            "tokens": [token["value"] for token in TOKENS],
            "atomic_number_to_id": TYPE_MAP,
            "num_embeddings": NUM_SPECIES,
        }
    }
    rng_state = paddle.get_rng_state()
    try:
        paddle.seed(0)
        model = build_model(_model_config(), vocab=vocab)
        checkpoint_path = root / f"{MODEL_NAME}.pdparams"
        paddle.save(model.state_dict(), str(checkpoint_path))
    finally:
        paddle.set_rng_state(rng_state)

    zip_path = root / f"{MODEL_NAME}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(
            yaml_path, arcname=f"{MODEL_NAME}/{MODEL_NAME}.yaml"
        )
        archive.write(
            checkpoint_path,
            arcname=f"{MODEL_NAME}/checkpoints/best.pdparams",
        )
    return zip_path, vocab_path


@pytest.fixture
def package_server(tmp_path):
    payload_dir = tmp_path / "payload"
    payload_dir.mkdir()
    zip_path, vocab_path = _build_package(payload_dir)
    routes = {
        f"/{MODEL_NAME}.zip": zip_path.read_bytes(),
        f"/{MODEL_NAME}_vocab.json": vocab_path.read_bytes(),
    }
    requests_seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests_seen.append(self.path)
            content = routes.get(self.path)
            if content is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            f"http://127.0.0.1:{server.server_address[1]}",
            requests_seen,
            vocab_path.read_bytes(),
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _assert_loaded_weights_match(
    predictor: PotentialPredictor, saved_state: dict
) -> None:
    loaded_state = predictor.model.state_dict()
    assert set(loaded_state) == set(saved_state)
    for key, value in saved_state.items():
        assert np.array_equal(
            np.asarray(loaded_state[key]), np.asarray(value)
        ), f"weight mismatch for {key}"


def test_hienet_package_downloads_from_local_server(
    tmp_path, monkeypatch, package_server
):
    base_url, requests_seen, vocab_bytes = package_server
    weights_home = tmp_path / "weights"
    datasets_home = tmp_path / "datasets"
    monkeypatch.setattr(download, "WEIGHTS_HOME", str(weights_home))
    monkeypatch.setattr(download, "DATASETS_HOME", str(datasets_home))

    # Keep the local request off any proxy configured in the environment.
    for key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    vocab_md5 = hashlib.md5(vocab_bytes).hexdigest()
    monkeypatch.setitem(
        MODEL_REGISTRY, MODEL_NAME, f"{base_url}/{MODEL_NAME}.zip"
    )
    monkeypatch.setitem(
        VOCAB_REGISTRY, MODEL_NAME, f"{base_url}/{MODEL_NAME}_vocab.json"
    )
    monkeypatch.setitem(VOCAB_MD5_REGISTRY, MODEL_NAME, vocab_md5)

    _build_vocab_from_name.cache_clear()
    try:
        predictor = PotentialPredictor(
            model_name=MODEL_NAME, weights_name="best.pdparams", device="cpu"
        )
        checkpoints = list(
            (weights_home / MODEL_NAME).rglob("best.pdparams")
        )
        assert len(checkpoints) == 1
        saved_state = paddle.load(str(checkpoints[0]))
        _assert_loaded_weights_match(predictor, saved_state)

        structure = AseAtomsAdaptor.get_structure(
            bulk("Al", "fcc", a=4.05, cubic=True)
        )
        result = predictor.from_structures(structure)

        _assert_loaded_weights_match(predictor, saved_state)
        for key in ("energy", "force", "stress"):
            assert key in result
            assert np.isfinite(np.asarray(result[key])).all()
    finally:
        _build_vocab_from_name.cache_clear()

    # Download cache holds the archive, its extracted package, and the vocab.
    assert (weights_home / f"{MODEL_NAME}.zip").is_file()
    extracted = list((weights_home / MODEL_NAME).rglob(f"{MODEL_NAME}.yaml"))
    assert len(extracted) == 1
    best_checkpoint = extracted[0].parent / "checkpoints" / "best.pdparams"
    assert best_checkpoint.is_file()
    assert checkpoints == [best_checkpoint]
    assert (datasets_home / f"{MODEL_NAME}_vocab.json").is_file()

    expected_paths = {
        f"/{MODEL_NAME}.zip",
        f"/{MODEL_NAME}_vocab.json",
    }
    assert set(requests_seen) <= expected_paths
    assert requests_seen.count(f"/{MODEL_NAME}.zip") >= 1
    assert requests_seen.count(f"/{MODEL_NAME}_vocab.json") >= 1
