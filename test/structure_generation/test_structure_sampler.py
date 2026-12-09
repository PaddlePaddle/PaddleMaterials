# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the structure sampler."""
from __future__ import annotations

import json

import pytest
from omegaconf import OmegaConf
from pymatgen.core import Lattice
from pymatgen.core import Structure

import ppmat.models
import ppmat.sampler.structure_sampler as sampler_module
import ppmat.utils.download
import ppmat.vocab
from ppmat.sampler.structure_sampler import StructureSampler
from ppmat.vocab import VOCAB_MD5_REGISTRY
from ppmat.vocab import VOCAB_REGISTRY

VOCAB_JSON = {
    "token": {
        "type": "token",
        "tokens": ["<pad>", "<sos>", "Si1", "<eos>"],
    }
}

SI_CIF = (
    "data_Si\n_cell_length_a 3.84\n_cell_length_b 3.84\n_cell_length_c 3.84\n"
    "_cell_angle_alpha 60\n_cell_angle_beta 60\n_cell_angle_gamma 60\n"
    "Si1 Si1 1 0 0 0\n"
)


class FakeTextModel:
    """Model whose ``sample`` returns raw CIF text per generated item."""

    def __init__(self, vocab=None, num_items=3):
        self.vocab = vocab
        self.num_items = num_items
        self.sample_inputs = []

    def eval(self):
        return self

    def sample(self, data, **sample_params):
        self.sample_inputs.append((data, sample_params))
        return {
            "result": [
                {"id": f"mp-{idx}", "gen": 7 + idx, "cif": f"{SI_CIF}# gen {idx}\n"}
                for idx in range(self.num_items)
            ]
        }


@pytest.fixture
def recorders(monkeypatch):
    """Replace model loading and data loading with call recorders."""

    state = {"build_model_calls": [], "dataloader_calls": [], "batches": [[]]}

    def build_model(cfg, vocab=None, **kwargs):
        state["build_model_calls"].append((cfg, vocab, kwargs))
        return FakeTextModel(vocab=vocab)

    def build_dataloader(cfg, vocab=None):
        state["dataloader_calls"].append((cfg, vocab))
        return state["batches"]

    monkeypatch.setattr(ppmat.models, "build_model", build_model)
    monkeypatch.setattr(sampler_module, "build_model", build_model)
    monkeypatch.setattr(sampler_module, "build_dataloader", build_dataloader)
    monkeypatch.setattr(
        sampler_module.save_load, "load_pretrain", lambda model, path: None
    )
    monkeypatch.setattr(
        sampler_module,
        "configure_execution_backend",
        lambda model, backend, init_params=None, owner=None: "eager",
    )
    yield state


def write_config(tmp_path, with_vocabulary, with_build_structure_cfg=True):
    """Write a local model config with a ``Sample`` section."""

    config = OmegaConf.create(
        {
            "Model": {
                "__class_name__": "FakeTextModel",
                "__init_params__": {"hidden_dim": 4},
            },
            "Sample": {
                "data": {"dataset": {"name": "val"}},
                "model_sample_params": {"max_length": 20},
            },
        }
    )
    if with_build_structure_cfg:
        config["Sample"]["build_structure_cfg"] = {"format": "cif_str"}
    if with_vocabulary:
        config["Vocabulary"] = "test_structure_sampler_vocab"
    path = tmp_path / "model.yaml"
    OmegaConf.save(config, path)
    return path


def make_sampler(tmp_path, with_vocabulary, with_build_structure_cfg=True):
    config_path = write_config(tmp_path, with_vocabulary, with_build_structure_cfg)
    sampler = StructureSampler(
        config_path=str(config_path), checkpoint_path="fake.pdparams"
    )
    return sampler


@pytest.fixture
def local_vocab(monkeypatch, tmp_path):
    """Register a vocabulary name backed by a local JSON file, served without
    the network and the vocabulary cache."""

    name = "test_structure_sampler_vocab"
    json_path = tmp_path / "vocab.json"
    json_path.write_text(json.dumps(VOCAB_JSON), encoding="utf-8")
    monkeypatch.setitem(VOCAB_REGISTRY, name, "http://localhost/vocab.json")
    monkeypatch.setitem(VOCAB_MD5_REGISTRY, name, None)
    monkeypatch.setattr(
        ppmat.utils.download,
        "get_datasets_path_from_url",
        lambda url, md5sum=None: str(json_path),
    )
    ppmat.vocab._build_vocab_from_name.cache_clear()
    yield
    ppmat.vocab._build_vocab_from_name.cache_clear()


@pytest.mark.parametrize("with_vocabulary", [False, True])
def test_vocabulary_is_passed_to_model_and_loader(
    tmp_path, recorders, local_vocab, monkeypatch, with_vocabulary
):
    sampler = make_sampler(tmp_path, with_vocabulary)
    monkeypatch.setattr(
        sampler_module, "BuildStructure", lambda **kwargs: lambda items: []
    )
    sampler.sample_by_dataloader(save_path=None)

    ((cfg, model_vocab, kwargs),) = recorders["build_model_calls"]
    assert cfg["__class_name__"] == "FakeTextModel"
    assert kwargs == {}
    ((_, loader_vocab),) = recorders["dataloader_calls"]
    ((_, sample_params),) = sampler.model.sample_inputs
    assert sample_params == {"max_length": 20}
    if with_vocabulary:
        assert model_vocab["token"]["token_to_id"] == {
            "<pad>": 0,
            "<sos>": 1,
            "Si1": 2,
            "<eos>": 3,
        }
        assert loader_vocab["token"]["tokens"] == ["<pad>", "<sos>", "Si1", "<eos>"]
    else:
        assert model_vocab is None
        assert loader_vocab is None


class FakeBuildStructure:
    """Structure converter returning a fixed list and recording its calls."""

    instances = []

    def __init__(self, **kwargs):
        type(self).instances.append(self)
        self.kwargs = kwargs
        self.inputs = []

    def __call__(self, items):
        self.inputs.append(items)
        silicon = Structure(
            Lattice.cubic(3.0), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]]
        )
        salt = Structure(Lattice.cubic(5.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        return [silicon, silicon, salt]


def test_default_path_writes_structures_with_existing_naming(
    tmp_path, recorders, monkeypatch
):
    FakeBuildStructure.instances = []
    monkeypatch.setattr(sampler_module, "BuildStructure", FakeBuildStructure)
    sampler = make_sampler(tmp_path, with_vocabulary=False)
    save_path = tmp_path / "samples"
    results = sampler.sample_by_dataloader(save_path=str(save_path))

    (converter,) = FakeBuildStructure.instances
    assert converter.kwargs == {"format": "cif_str"}
    assert converter.inputs[0] == results
    assert [item["id"] for item in results] == ["mp-0", "mp-1", "mp-2"]

    assert sorted(p.name for p in save_path.iterdir()) == [
        "Na1-Cl1_1_3.cif",
        "Si2_1_1.cif",
        "Si2_1_2.cif",
    ]
    text = (save_path / "Si2_1_1.cif").read_text(encoding="utf-8")
    assert Structure.from_str(text, fmt="cif").composition.reduced_formula == "Si"


def test_text_path_writes_raw_cif_and_skips_build_structure(
    tmp_path, recorders, monkeypatch
):
    monkeypatch.setattr(
        sampler_module,
        "BuildStructure",
        lambda **kwargs: pytest.fail("BuildStructure must not be built"),
    )
    monkeypatch.setattr(
        sampler_module,
        "CifWriter",
        lambda *args, **kwargs: pytest.fail("CifWriter must not be used"),
    )
    sampler = make_sampler(
        tmp_path, with_vocabulary=False, with_build_structure_cfg=False
    )
    save_path = tmp_path / "samples"

    results = sampler.sample_by_dataloader(save_path=str(save_path))

    assert sorted(p.name for p in save_path.iterdir()) == [
        "mp-0__7.cif",
        "mp-1__8.cif",
        "mp-2__9.cif",
    ]
    for idx in range(3):
        assert (save_path / f"mp-{idx}__{7 + idx}.cif").read_text(
            encoding="utf-8"
        ) == f"{SI_CIF}# gen {idx}\n"
    assert results == [
        {"id": f"mp-{idx}", "gen": 7 + idx, "cif": f"{SI_CIF}# gen {idx}\n"}
        for idx in range(3)
    ]
