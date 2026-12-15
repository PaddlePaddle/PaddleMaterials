# TransPolymer

[TransPolymer: a Transformer-based language model for polymer property predictions](https://arxiv.org/abs/2209.01307)

## Abstract

TransPolymer is a RoBERTa-style language model designed for polymer sequence
representation learning and downstream polymer property prediction. It tokenizes
polymer SMILES strings with a chemistry-aware tokenizer, encodes them with a
pretrained Transformer backbone, and finetunes a regression head for target
polymer properties.

![TransPolymer Pipeline](../../docs/transpolymer.png)

Reference implementation: https://github.com/ChangwenXu98/TransPolymer

## Datasets:

The TransPolymer downstream benchmarks cover polymer electronic, optical,
photovoltaic, and polymer electrolyte properties. The PE-I task uses the
provided train/test split. The other training configs use a single train,
validation, and test split.

| Dataset | Samples | SMILES column | Target column | Config |
| :---: | :---: | :---: | :---: | :---: |
| Eea | 368 | smiles | value | [transpolymer_eea_finetune.yaml](transpolymer_eea_finetune.yaml) |
| Egb | 561 | smiles | value | [transpolymer_egb_finetune.yaml](transpolymer_egb_finetune.yaml) |
| Egc | 3380 | smiles | value | [transpolymer_egc_finetune.yaml](transpolymer_egc_finetune.yaml) |
| Ei | 370 | smiles | value | [transpolymer_ei_finetune.yaml](transpolymer_ei_finetune.yaml) |
| EPS | 382 | smiles | value | [transpolymer_eps_finetune.yaml](transpolymer_eps_finetune.yaml) |
| Nc | 382 | smiles | value | [transpolymer_nc_finetune.yaml](transpolymer_nc_finetune.yaml) |
| Xc | 432 | smiles | value | [transpolymer_xc_finetune.yaml](transpolymer_xc_finetune.yaml) |
| OPV | 1203 | CSMILES | PCE_ave | [transpolymer_opv_finetune.yaml](transpolymer_opv_finetune.yaml) |
| PE-I | 34803 / 146 | smiles | Conductivity [S/cm] | [transpolymer_pe_i_finetune.yaml](transpolymer_pe_i_finetune.yaml) |
| PE-II | 271 | SMILES descriptor 1 | logCond60 | [transpolymer_pe_ii_finetune.yaml](transpolymer_pe_ii_finetune.yaml) |

### Automatic data download

When the configured CSV is absent, the dataset class uses the PaddleMaterials
downloader to fetch, cache, verify, and unpack the official archive under
`~/.paddlemat/datasets/`.

| Artifact | URL | MD5 |
| :---: | :---: | :---: |
| Downstream datasets | [transpolymer_data.tar.gz](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/TransPolymer_data/transpolymer_data.tar.gz) | `d483359a1607aecd4453ba286a66b6c9` |
| OPV supplementary vocabulary | [transpolymer_opv.json](https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/transpolymer_opv.json) | `a1e6ad99416525cb5b0ac573bb82a67a` |
| PE-I supplementary vocabulary | [transpolymer_pe_i.json](https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/transpolymer_pe_i.json) | `ce164cbda0f8a97f1126e0ff1da8420a` |
| PE-II supplementary vocabulary | [transpolymer_pe_ii.json](https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/transpolymer_pe_ii.json) | `75dc82768c88881234ed15847b1ac939` |

OPV, PE-I, and PE-II select a registered supplementary vocabulary with the
top-level `Vocabulary` setting. The suite handles download, caching, and MD5
verification. Published model packages with the old `vocab_sup_file` setting
for these tasks resolve to the same registered assets. The base RoBERTa
tokenizer files (`vocab.json` and `merges.txt`) are cached in
`~/.cache/transpolymer/roberta-base/`; Hugging Face is attempted first and
`hf-mirror` is used as a fallback.

The converted Paddle pretrained checkpoint is hosted in the model repository:

```text
https://git.aistudio.baidu.com/TransPolymer/TransPolymer123
```

The default configs do not fetch pretrained weights. For finetuning, prepare
the converted checkpoint locally and pass its directory to `train.py` as
shown below. To download it manually, authenticate with Git separately if
the repository requires access credentials:

```bash
git lfs install
git clone https://git.aistudio.baidu.com/TransPolymer/TransPolymer123.git /tmp/TransPolymer123
mkdir -p ./ckpt/pretrain.pt
cp /tmp/TransPolymer123/config.json ./ckpt/pretrain.pt/
cp /tmp/TransPolymer123/model_state.pdparams ./ckpt/pretrain.pt/
```

The expected local checkpoint layout is:

```text
PaddleMaterials/
`-- ckpt/
    `-- pretrain.pt/
        |-- config.json
        `-- model_state.pdparams
```

The training configs may use relative `./data` and `./data/vocab` paths, but a
manual extraction is not required. Missing files are resolved from the official
caches described above.

## Model

TransPolymer uses a polymer-specific SMILES tokenizer and a RoBERTa-style
Transformer encoder. The converted Paddle pretraining checkpoint is loaded as the
backbone, and a lightweight regression head is finetuned for each downstream
property prediction task. Tokenization and model input construction are handled
inside the model, while the dataset only loads raw SMILES strings and property
labels.

## Configuration

Key options are defined in the `transpolymer_*_finetune.yaml` files:

- `Dataset.dataset.__init_params__.path`: downstream CSV for a single split.
  PE-I instead sets the CSV paths under `Dataset.train`, `Dataset.val`, and
  `Dataset.test`.
- `Dataset.split_dataset_ratio`: train/validation/test ratios for a single CSV.
- Dataset `smiles_key`: input key expected by the model; the CSV column is
  selected by `build_sequence_cfg.column` when it differs from that key.
- `Model.__init_params__.blocksize`: maximum sequence length after tokenization.
- `Vocabulary`: registered supplementary vocabulary name, used by OPV, PE-I, and PE-II.
- `Optimizer.lr.__init_params__.learning_rate`: finetuning learning rate.
- `Trainer.max_epochs`: maximum finetuning epochs.

## Results

The 5-fold CV entries below are historical benchmark results. They are not
results from the current single-split training configs.

<table>
    <head>
        <tr>
            <th nowrap="nowrap">Model Name</th>
            <th nowrap="nowrap">Dataset</th>
            <th nowrap="nowrap">Property</th>
            <th nowrap="nowrap">RMSE / R2</th>
            <th nowrap="nowrap">Std RMSE / Std R2</th>
            <th nowrap="nowrap">Setting</th>
            <th nowrap="nowrap">GPUs</th>
            <th nowrap="nowrap">Training time</th>
            <th nowrap="nowrap">Config</th>
            <th nowrap="nowrap">Checkpoint | Log</th>
        </tr>
    </head>
    <body>
        <tr>
            <td nowrap="nowrap">transpolymer_pe_i_finetune</td>
            <td nowrap="nowrap">PE-I</td>
            <td nowrap="nowrap">Conductivity [S/cm]</td>
            <td nowrap="nowrap">0.8993 / 0.4508</td>
            <td nowrap="nowrap">- / -</td>
            <td nowrap="nowrap">Fixed split</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">~3 hours</td>
            <td nowrap="nowrap"><a href="transpolymer_pe_i_finetune.yaml">transpolymer_pe_i_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/14_2lIVvU5v2HlYOJZx9M9w">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_eea_finetune</td>
            <td nowrap="nowrap">Eea</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.3307 / 0.9000</td>
            <td nowrap="nowrap">0.0511 / 0.0351</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_eea_finetune.yaml">transpolymer_eea_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1ogiNbW7KBamiok59fLQTkA">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_egb_finetune</td>
            <td nowrap="nowrap">Egb</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.6188 / 0.8978</td>
            <td nowrap="nowrap">0.0582 / 0.0158</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_egb_finetune.yaml">transpolymer_egb_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1ogiNbW7KBamiok59fLQTkA">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_egc_finetune</td>
            <td nowrap="nowrap">Egc</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.4746 / 0.9074</td>
            <td nowrap="nowrap">0.0258 / 0.0105</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_egc_finetune.yaml">transpolymer_egc_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1ogiNbW7KBamiok59fLQTkA">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_ei_finetune</td>
            <td nowrap="nowrap">Ei</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.4298 / 0.8015</td>
            <td nowrap="nowrap">0.0564 / 0.0609</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_ei_finetune.yaml">transpolymer_ei_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/16AyhP-WmQYGRRhALNvpFPA">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_eps_finetune</td>
            <td nowrap="nowrap">EPS</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.5714 / 0.7153</td>
            <td nowrap="nowrap">0.0798 / 0.1114</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_eps_finetune.yaml">transpolymer_eps_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/16AyhP-WmQYGRRhALNvpFPA">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_nc_finetune</td>
            <td nowrap="nowrap">Nc</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">0.1047 / 0.7951</td>
            <td nowrap="nowrap">0.0197 / 0.0824</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_nc_finetune.yaml">transpolymer_nc_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1dq7zbf54NpM74CAKuCc2Aw">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_xc_finetune</td>
            <td nowrap="nowrap">Xc</td>
            <td nowrap="nowrap">value</td>
            <td nowrap="nowrap">18.0286 / 0.4124</td>
            <td nowrap="nowrap">0.8551 / 0.0556</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_xc_finetune.yaml">transpolymer_xc_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1dq7zbf54NpM74CAKuCc2Aw">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_opv_finetune</td>
            <td nowrap="nowrap">OPV</td>
            <td nowrap="nowrap">PCE_ave</td>
            <td nowrap="nowrap">1.9285 / 0.3176</td>
            <td nowrap="nowrap">0.0759 / 0.0568</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_opv_finetune.yaml">transpolymer_opv_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1zLA5xbm6xoEFMOyN679dxQ">checkpoint | log</a> (code: 1227)</td>
        </tr>
        <tr>
            <td nowrap="nowrap">transpolymer_pe_ii_finetune</td>
            <td nowrap="nowrap">PE-II</td>
            <td nowrap="nowrap">logCond60</td>
            <td nowrap="nowrap">0.7478 / 0.5961</td>
            <td nowrap="nowrap">0.0731 / 0.0665</td>
            <td nowrap="nowrap">5-fold CV</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">see log</td>
            <td nowrap="nowrap"><a href="transpolymer_pe_ii_finetune.yaml">transpolymer_pe_ii_finetune</a></td>
            <td nowrap="nowrap"><a href="https://pan.baidu.com/s/1zLA5xbm6xoEFMOyN679dxQ">checkpoint | log</a> (code: 1227)</td>
        </tr>
    </body>
</table>

### Training

Run from PaddleMaterials root. Keep the pretrained checkpoint override below
for finetuning; without it, training starts from random initialization.

```bash
python property_prediction/train.py \
  -c property_prediction/configs/transpolymer/transpolymer_pe_i_finetune.yaml \
  Model.__init_params__.pretrained_model_path=./ckpt/pretrain.pt
```

PE-I uses the provided fixed train/test CSVs. Its validation and test entries
both point to the provided held-out CSV. To train another task, replace the
config path in the command above. The other configs use
`Dataset.split_dataset_ratio` for a single 80%/10%/10% train/validation/test
split. Use the same dataset and `Trainer.seed` when training and evaluating
so the held-out samples are unchanged.

Each `train.py` run creates a framework-standard artifact directory:

```text
output/transpolymer_<task>_t_<timestamp>_s_1/
|-- <config>.yaml
|-- run.log
`-- checkpoints/
    |-- best.pdparams
    |-- best.pdopt
    `-- best.pdstates
```

### Historical five-fold data preparation

To reproduce the historical sample assignments, run the optional split script
from the repository root with a local copy of the original CSV. This is not
needed for the default 80/10/10 split or the fixed PE-I split.

```bash
python ppmat/datasets/split_transpolymer_data.py \
  --input-csv ./data/Eea.csv \
  --output-dir ./output/transpolymer_splits/eea
```

The script uses the original row order and
`KFold(n_splits=5, shuffle=True, random_state=1)`. It writes `train.csv` and
`val.csv` under `fold_1` through `fold_5`. It does not filter rows or run
training, and the output directory must not already exist.

To train one fold, make a local copy of the task YAML and use the pre-split
layout shown in [the PE-I config](transpolymer_pe_i_finetune.yaml):

1. Set `Dataset.split_dataset_ratio` to `null` and keep `Dataset.transform`.
2. Copy the task's `Dataset.dataset` and `Dataset.loader` blocks into both
   `Dataset.train` and `Dataset.val`. Copy `Dataset.train_sampler` into
   `Dataset.train.sampler` and `Dataset.val_sampler` into `Dataset.val.sampler`.
3. Set the `dataset.__init_params__.path` in each block to the selected fold's
   `train.csv` or `val.csv`, respectively. Keep `Global.do_test` set to
   `False`: these folds have no separate test CSV.

Pass that local YAML to `property_prediction/train.py -c` using the same
pretrained checkpoint override as above. Use a different `Trainer.output_dir`
for each fold.

### Validation

Evaluate a finetuned checkpoint on the validation split:

```bash
python property_prediction/train.py \
  -c property_prediction/configs/transpolymer/transpolymer_pe_i_finetune.yaml \
  Global.do_train=False \
  Global.do_eval=True \
  Trainer.pretrained_model_path=./output/transpolymer_pe_i_t_<timestamp>_s_1/checkpoints \
  Trainer.pretrained_weight_name=best.pdparams
```

### Testing

Evaluate a finetuned checkpoint on the test split:

```bash
python property_prediction/train.py \
  -c property_prediction/configs/transpolymer/transpolymer_pe_i_finetune.yaml \
  Global.do_train=False \
  Global.do_test=True \
  Trainer.pretrained_model_path=./output/transpolymer_pe_i_t_<timestamp>_s_1/checkpoints \
  Trainer.pretrained_weight_name=best.pdparams
```

### Prediction

Run from PaddleMaterials root:

```bash
python -m property_prediction.predict \
  --model_name transpolymer_eea \
  --weights_name best.pdparams \
  --csv_file_path ./property_prediction/example_data/transpolymer_predict.csv \
  --save_path ./output/transpolymer_eea_prediction.csv
```

This downloads the registered Eea model package automatically on first use.
For another dataset, replace `--model_name` with its `transpolymer_<task>` name.
To use a local checkpoint instead:

```bash
python -m property_prediction.predict \
  --config_path property_prediction/configs/transpolymer/transpolymer_pe_i_finetune.yaml \
  --checkpoint_path ./output/transpolymer_pe_i_t_<timestamp>_s_1/checkpoints/best.pdparams \
  --csv_file_path ./property_prediction/example_data/transpolymer_predict.csv \
  --save_path ./output/transpolymer_prediction.csv
```

The input CSV should contain a SMILES column. For a different column name, such
as `CSMILES` or `SMILES descriptor 1`, pass `--input_column` explicitly. The
prediction result is saved to the path specified by `--save_path`.

A standalone registry archive for Eea contains only
`transpolymer_eea/transpolymer_eea.yaml` and
`transpolymer_eea/checkpoints/best.pdparams`. Its inference config does not
reload the pretraining checkpoint; the finetuned weights remain unchanged.

## Citation

```bibtex
@article{xu2022transpolymer,
  title={TransPolymer: a Transformer-based language model for polymer property predictions},
  author={Xu, Changwen and Wang, Yuyang and Farimani, Amir Barati},
  journal={arXiv preprint arXiv:2209.01307},
  year={2022}
}
```
