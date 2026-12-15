import json
import subprocess
import sys
from pathlib import Path

import paddle
import pandas as pd
import pytest
from omegaconf import OmegaConf

from ppmat.datasets import build_dataloader
from ppmat.datasets.transpolymer_dataset import TransPolymerDataset
from ppmat.models.transpolymer.modeling import RobertaModel
from ppmat.models.transpolymer.transpolymer import TransPolymerRegressor
from ppmat.utils import download
from property_prediction import predict as predict_module
from property_prediction.predict import PropertyPredictor


def test_transpolymer_model_forward():
    model = RobertaModel(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        type_vocab_size=1,
    )
    input_ids = paddle.randint(0, 128, shape=[2, 16], dtype="int64")
    attention_mask = paddle.ones([2, 16], dtype="int64")
    hidden_states = model(input_ids=input_ids, attention_mask=attention_mask)
    assert list(hidden_states.shape) == [2, 16, 32]


def test_transpolymer_regressor_forward():
    model = TransPolymerRegressor(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        max_position_embeddings=32,
        num_attention_heads=4,
        num_hidden_layers=1,
        resize_vocab_size=128,
    )
    input_ids = paddle.randint(0, 128, shape=[2, 16], dtype="int64")
    attention_mask = paddle.ones([2, 16], dtype="int64")
    pred = model(input_ids, attention_mask)
    assert list(pred.shape) == [2, 1]


@pytest.mark.parametrize(
    ("filename", "name"),
    [
        ("vocab_sup_OPV.csv", "transpolymer_opv"),
        ("vocab_sup_PE_I.csv", "transpolymer_pe_i"),
        ("vocab_sup_PE_II.csv", "transpolymer_pe_ii"),
    ],
)
def test_transpolymer_vocab_keeps_checkpoint_and_token_ids(
    tmp_path, monkeypatch, filename, name
):
    import ppmat.models as models

    base_tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "C"]
    (tmp_path / "vocab.json").write_text(
        json.dumps(dict(zip(base_tokens, range(len(base_tokens))))), encoding="utf-8"
    )
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokens = ["[*]CO[*]", "[*]CC[*]"]
    vocab = {"polymer": {"tokens": tokens}}
    requested = []

    def load_registered_vocab(vocab_name):
        requested.append(vocab_name)
        return vocab

    monkeypatch.setattr(models, "build_vocab", load_registered_vocab)
    params = {
        "vocab_size": len(base_tokens),
        "hidden_size": 32,
        "intermediate_size": 64,
        "max_position_embeddings": 16,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "tokenizer_name_or_path": str(tmp_path),
        "blocksize": 8,
    }
    legacy = models.build_model(
        {
            "__class_name__": "TransPolymerRegressor",
            "__init_params__": dict(params, vocab_sup_file=f"./data/vocab/{filename}"),
        }
    )
    current = models.build_model(
        {"__class_name__": "TransPolymerRegressor", "__init_params__": params},
        vocab=vocab,
    )
    assert requested == [name]
    assert current.tokenizer.get_vocab() == legacy.tokenizer.get_vocab()
    assert current.tokenizer.convert_tokens_to_ids(tokens) == [6, 7]
    key = "encoder.embeddings.word_embeddings.weight"
    state = legacy.state_dict()
    assert tuple(current.state_dict()[key].shape) == tuple(state[key].shape) == (8, 32)
    current.set_state_dict(state)
    legacy.eval()
    current.eval()
    with paddle.no_grad():
        before = legacy.predict(tokens)[legacy.property_name]
        after = current.predict(tokens)[current.property_name]
    assert paddle.allclose(before, after).item()


def test_transpolymer_csv_prediction(tmp_path):
    class Predictor:
        def from_structures(self, smiles):
            assert smiles == ["[*]CC[*]", "[*]CO[*]"]
            return {"value": paddle.to_tensor([[0.1], [0.2]])}

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    pd.DataFrame({"polymer": ["[*]CC[*]", "[*]CO[*]"]}).to_csv(input_path, index=False)

    PropertyPredictor.from_csv_file(
        Predictor(), str(input_path), "polymer", str(output_path)
    )

    result = pd.read_csv(output_path)
    assert result["polymer"].tolist() == ["[*]CC[*]", "[*]CO[*]"]
    assert result["value"].tolist() == pytest.approx([0.1, 0.2])


def test_transpolymer_csv_requires_smiles_column(tmp_path):
    input_path = tmp_path / "input.csv"
    pd.DataFrame({"polymer": ["[*]CC[*]"]}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Input column 'smiles' is missing"):
        PropertyPredictor.from_csv_file(
            object(), str(input_path), save_path=str(tmp_path / "output.csv")
        )


@pytest.mark.parametrize("column_option", ["--input_column", "--smiles_column"])
def test_predict_cli_routes_csv(tmp_path, monkeypatch, column_option):
    class Predictor:
        def from_csv_file(self, path, column, save_path):
            calls.append((path, column, save_path))

    input_path = str(tmp_path / "input.csv")
    output_path = str(tmp_path / "output.csv")
    calls = []
    monkeypatch.setattr(predict_module, "PropertyPredictor", lambda **kwargs: Predictor())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            "--csv_file_path",
            input_path,
            column_option,
            "polymer",
            "--save_path",
            output_path,
        ],
    )

    predict_module.main()

    assert calls == [(input_path, "polymer", output_path)]


def test_predict_cli_keeps_default_cif_input(monkeypatch):
    calls = []

    class Predictor:
        def from_cif_file(self, path, save_path):
            calls.append((path, save_path))

    monkeypatch.setattr(predict_module, "PropertyPredictor", lambda **kwargs: Predictor())
    monkeypatch.setattr(sys, "argv", ["predict.py"])

    predict_module.main()

    assert calls == [("./property_prediction/example_data/cifs/", "result.csv")]


@pytest.mark.parametrize("local_csv", [True, False])
def test_transpolymer_dataset_resolves_csv(tmp_path, monkeypatch, local_csv):
    requested_path = tmp_path / "data" / "Eea.csv"
    archive_root = tmp_path / "extracted"
    csv_path = requested_path if local_csv else archive_root / requested_path.name
    csv_path.parent.mkdir()
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "smiles": ["[*]CC[*]", "[*]CO[*]", "[*]CCC[*]"],
            "value": [0.5, "invalid", 2.0],
        }
    ).to_csv(csv_path, index=False)
    calls = []

    def download_archive(url, md5):
        calls.append((url, md5))
        return str(archive_root)

    monkeypatch.setattr(download, "get_datasets_path_from_url", download_archive)
    dataset = TransPolymerDataset(path=str(requested_path), property_names=["value"])

    assert calls == (
        [] if local_csv else [(TransPolymerDataset.url, TransPolymerDataset.md5)]
    )
    assert dataset.path == str(csv_path)
    assert list(dataset.row_data["id"]) == [1, 3]
    assert dataset[0]["smiles"] == "[*]CC[*]"
    assert dataset[1]["value"].tolist() == [2.0]


def test_transpolymer_dataset_rejects_removed_fold_option():
    with pytest.raises(TypeError, match="cv_fold"):
        TransPolymerDataset(path="Eea.csv", cv_fold=1)


def test_transpolymer_single_csv_uses_shared_split(tmp_path):
    path = tmp_path / "Eea.csv"
    ids = list(range(20))
    pd.DataFrame(
        {"id": ids, "smiles": ["[*]CC[*]"] * len(ids), "value": ids}
    ).to_csv(path, index=False)
    config_path = (
        Path(__file__).resolve().parents[1]
        / "property_prediction/configs/transpolymer/transpolymer_eea_finetune.yaml"
    )
    config = OmegaConf.load(config_path)
    config.Dataset.dataset.__init_params__.path = str(path)
    config.Dataset.loader.num_workers = 0

    loaders = build_dataloader(OmegaConf.to_container(config, resolve=True)["Dataset"])
    split_ids = []
    for split, expected_size in (("train", 16), ("val", 2), ("test", 2)):
        dataset = loaders[split].dataset
        assert len(dataset) == expected_size
        split_ids.extend(dataset[i]["id"] for i in range(len(dataset)))

    assert sorted(split_ids) == ids


def test_transpolymer_offline_folds_match_legacy(tmp_path):
    script = (
        Path(__file__).resolve().parents[1] / "ppmat/datasets/split_transpolymer_data.py"
    )
    source = tmp_path / "Eea.csv"
    output = tmp_path / "folds"
    ids = [f"{index:03d}" for index in range(12)]
    data = pd.DataFrame(
        {"id": ids, "smiles": ["[*]CC[*]"] * len(ids), "value": ["0.125", "NA"] * 6}
    )
    data.to_csv(source, index=False)
    command = [
        sys.executable,
        str(script),
        "--input-csv",
        str(source),
        "--output-dir",
        str(output),
    ]
    subprocess.run(command, check=True)

    # Validation indices from the former TransPolymerDataset split.
    legacy_val_indices = ([2, 3, 4], [1, 6, 10], [0, 7], [9, 11], [5, 8])
    held_out = []
    for fold, val_indices in enumerate(legacy_val_indices, start=1):
        fold_dir = output / f"fold_{fold}"
        train = pd.read_csv(fold_dir / "train.csv", dtype=str, keep_default_na=False)
        val = pd.read_csv(fold_dir / "val.csv", dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(
            train, data.drop(index=val_indices).reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(val, data.iloc[val_indices].reset_index(drop=True))
        held_out.extend(val["id"])
    assert sorted(held_out) == ids

    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert len(list(output.glob("fold_*/*.csv"))) == 10


def test_transpolymer_registered_package_path(tmp_path, monkeypatch):
    import ppmat.models as models

    package_dir = tmp_path / "transpolymer_eea"
    package_dir.mkdir()
    (package_dir / "transpolymer_eea.yaml").write_text(
        "Model:\n  __class_name__: TransPolymerRegressor\n  __init_params__: {}\n",
        encoding="utf-8",
    )

    loaded = {}
    monkeypatch.setattr(
        models.download,
        "get_weights_path_from_url",
        lambda url: str(package_dir),
    )
    monkeypatch.setattr(models, "build_model", lambda config: object())
    monkeypatch.setattr(
        models.save_load,
        "load_pretrain",
        lambda model, path, weights_name: loaded.update(
            path=path, weights_name=weights_name
        ),
    )

    models.build_model_from_name("transpolymer_eea", "best.pdparams")

    assert loaded == {"path": str(package_dir), "weights_name": "best.pdparams"}
