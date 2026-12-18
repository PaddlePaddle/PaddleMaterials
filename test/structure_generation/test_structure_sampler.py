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


class FakeModel:
    """Scripted model: ``sample`` records its inputs and returns three items."""

    def __init__(self, vocab=None):
        self.vocab = vocab
        self.sample_inputs = []

    def eval(self):
        return self

    def sample(self, data, **sample_params):
        self.sample_inputs.append((data, sample_params))
        return {"result": [self.item(idx) for idx in range(3)]}


class FakeTextModel(FakeModel):
    """Model whose ``sample`` returns raw CIF text per generated item."""

    sample_output_format = "cif"

    def item(self, idx):
        return {"id": f"mp-{idx}", "gen": 7 + idx, "cif": f"{SI_CIF}# gen {idx}\n"}


class FakeStructureModel(FakeModel):
    """Model whose ``sample`` returns structure arrays per generated item.

    Like the structure models of the suite, it does not declare
    ``sample_output_format``: the default applies.
    """

    def item(self, idx):
        return {"num_atoms": 2, "atom_types": ["Si", "Si"]}


FAKE_MODELS = {
    "FakeTextModel": FakeTextModel,
    "FakeStructureModel": FakeStructureModel,
}


@pytest.fixture
def recorders(monkeypatch):
    """Replace model loading and data loading with call recorders."""

    state = {"build_model_calls": [], "dataloader_calls": [], "batches": [[]]}

    def build_model(cfg, vocab=None, **kwargs):
        state["build_model_calls"].append((cfg, vocab, kwargs))
        return FAKE_MODELS[cfg["__class_name__"]](vocab=vocab)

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


def write_config(
    tmp_path, with_vocabulary, model_class_name, with_build_structure_cfg=True
):
    """Write a local model config with a ``Sample`` section."""

    config = OmegaConf.create(
        {
            "Model": {
                "__class_name__": model_class_name,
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


def make_sampler(
    tmp_path,
    with_vocabulary,
    model_class_name="FakeTextModel",
    with_build_structure_cfg=True,
):
    config_path = write_config(
        tmp_path, with_vocabulary, model_class_name, with_build_structure_cfg
    )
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
        return [silicon, None, salt]


def test_structure_model_keeps_file_names_and_skips_empty_items(
    tmp_path, recorders, monkeypatch
):
    FakeBuildStructure.instances = []
    monkeypatch.setattr(sampler_module, "BuildStructure", FakeBuildStructure)
    sampler = make_sampler(
        tmp_path, with_vocabulary=False, model_class_name="FakeStructureModel"
    )
    save_path = tmp_path / "samples"

    results = sampler.sample_by_dataloader(save_path=str(save_path))

    (converter,) = FakeBuildStructure.instances
    assert converter.kwargs == {"format": "cif_str"}
    assert converter.inputs == [results]
    assert len(results) == 3
    assert sorted(p.name for p in save_path.iterdir()) == [
        "Na1-Cl1_1_3.cif",
        "Si2_1_1.cif",
    ]
    text = (save_path / "Si2_1_1.cif").read_text(encoding="utf-8")
    assert Structure.from_str(text, fmt="cif").composition.reduced_formula == "Si"

    sampler.sample_by_chemical_formula("NaCl", save_path=str(save_path))

    assert sorted(p.name for p in save_path.iterdir()) == [
        "Na1-Cl1_1_3.cif",
        "Na1-Cl1_3.cif",
        "Si2_1.cif",
        "Si2_1_1.cif",
    ]

    sampler.sample_by_num_atoms(2, save_path=str(save_path))

    assert len(sampler.model.sample_inputs) == 3
    assert sampler.model.sample_inputs[-1][0]["structure_array"][
        "num_atoms"
    ].tolist() == [2]
    assert sorted(p.name for p in save_path.iterdir()) == [
        "Na1-Cl1_1_3.cif",
        "Na1-Cl1_3.cif",
        "Si2_1.cif",
        "Si2_1_1.cif",
    ]


def test_storage_is_prepared_once_before_sampling(tmp_path, recorders, monkeypatch):
    FakeBuildStructure.instances = []
    monkeypatch.setattr(sampler_module, "BuildStructure", FakeBuildStructure)
    messages = []
    monkeypatch.setattr(sampler_module.logger, "info", messages.append)
    recorders["batches"] = [[], []]
    sampler = make_sampler(
        tmp_path, with_vocabulary=False, model_class_name="FakeStructureModel"
    )
    save_path = tmp_path / "samples"

    results = sampler.sample_by_dataloader(save_path=str(save_path))

    # Two batches, one converter, one directory announcement.
    (converter,) = FakeBuildStructure.instances
    assert converter.inputs == [results[:3], results[3:]]
    assert [m for m in messages if m.startswith("Save results to")] == [
        f"Save results to {save_path}"
    ]
    assert sorted(p.name for p in save_path.iterdir()) == [
        "Na1-Cl1_1_3.cif",
        "Na1-Cl1_2_3.cif",
        "Si2_1_1.cif",
        "Si2_2_1.cif",
    ]

    # A structure model without ``build_structure_cfg``, or one of an unknown
    # output format, is rejected before anything is sampled.
    del sampler.sample_config["build_structure_cfg"]
    with pytest.raises(ValueError, match="build_structure_cfg"):
        sampler.sample_by_dataloader(save_path=str(save_path))
    sampler.sample_config["build_structure_cfg"] = {"format": "cif_str"}
    sampler.model.sample_output_format = "xyz"
    with pytest.raises(ValueError, match="sample_output_format"):
        sampler.sample_by_dataloader(save_path=str(save_path))
    with pytest.raises(ValueError, match="sample_output_format"):
        sampler.sample_by_chemical_formula("NaCl", save_path=str(save_path))
    assert len(sampler.model.sample_inputs) == 2


@pytest.mark.parametrize("with_build_structure_cfg", [False, True])
def test_text_model_writes_raw_cif_whatever_the_config(
    tmp_path, recorders, monkeypatch, with_build_structure_cfg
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
        tmp_path,
        with_vocabulary=False,
        with_build_structure_cfg=with_build_structure_cfg,
    )
    save_path = tmp_path / "samples"

    results = sampler.sample_by_dataloader(save_path=str(save_path))
    sampler.sample_by_chemical_formula("TlRuO2F", save_path=str(save_path))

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
    ((data, _),) = sampler.model.sample_inputs[1:]
    assert data["structure_array"]["atom_types"].tolist() == [81, 44, 8, 8, 9]
    assert data["structure_array"]["num_atoms"].tolist() == [5]

    sampler.model.condition_names = ["energy"]
    condition_results = sampler.sample_by_condition(
        2, {"energy": 0.5}, save_path=str(save_path)
    )

    assert condition_results["result"] == results
    ((condition_data, _),) = sampler.model.sample_inputs[2:]
    assert condition_data["structure_array"]["num_atoms"].tolist() == [2]
    assert condition_data["energy"].tolist() == [0.5]
    assert sorted(p.name for p in save_path.iterdir()) == [
        "mp-0__7.cif",
        "mp-1__8.cif",
        "mp-2__9.cif",
    ]
    for idx in range(3):
        assert (save_path / f"mp-{idx}__{7 + idx}.cif").read_text(
            encoding="utf-8"
        ) == f"{SI_CIF}# gen {idx}\n"
