# CrystaLLM

[CRYSTAL STRUCTURE GENERATION WITH AUTOREGRESSIVE LARGE LANGUAGE MODELING](https://www.nature.com/articles/s41467-024-54639-7)

## Abstract

Crystal structure prediction from a chemical composition is often the first step in predicting the structure and properties of a material, yet most current methods are computationally expensive. CrystaLLM is a methodology for the versatile generation of crystal structures, based on the autoregressive large language modeling of the Crystallographic Information File (CIF) format. Trained on millions of CIF files, it models crystal structures through text and produces plausible crystal structures for a wide range of inorganic compounds unseen in training, as shown by ab initio simulations.

![CrystaLLM Overview](../../docs/crystallm.png)

---

## Model Description

CrystaLLM treats a crystal as text: a CIF file is tokenized, and a decoder-only GPT performs standard language modeling on the token sequence, predicting the next token from the previous ones.

| Hyperparameter | Value | Source |
| --- | --- | --- |
| Number of layers | 8 | `n_layer` in [crystallm_perov_5_small.yaml](crystallm_perov_5_small.yaml) |
| Number of attention heads | 8 | `n_head` in the config |
| Embedding dimension | 512 | `n_embd` in the config |
| Context length | 1024 tokens | `block_size` in the config |
| Vocabulary size | 371 tokens | `vocab_size` in the config |
| Bias in linear and layer norm layers | none | `bias: False` in the config |
| Output head | tied to the token embedding | `ppmat/models/crystallm/crystallm.py`, `CrystaLLM._logits` |
| Feed-forward hidden dimension | 2048 (4 x 512) | `MLP.c_fc` in the model |
| Feed-forward activation | GELU | `gelu` in the model |

Each block holds a causal self-attention layer followed by a feed-forward layer, both with residual connections and pre-layer normalization. The output head shares its weights with the token embedding.

### Sampling

Structures are generated token by token. At every step the next token is drawn from the top-10 tokens of the distribution at a temperature of 1.0 (`temperature: 1.0`, `top_k: 10` in the config), and generation stops after two consecutive newlines, the separator between two CIF files. The sampling batch size is 8 in the config.

The attention dropout (`Model.__init_params__.dropout`, 0.1 in the config) is passed to the attention operator itself, so it stays active in evaluation and sampling as well as in training. Set `Model.__init_params__.dropout` to 0 to sample without attention dropout.

A generation is conditioned on a prompt, the head of a CIF file. By default the prompt is the `data_` line, which carries the composition; with the space group line added, the generation is conditioned on the space group too.

---

## Dataset Description

- **Perov-5**: 18,928 perovskite structures with 5 atoms in each unit cell (ABX$_3$-like). The released weights were trained on it.

### Data package

| Item | File | Content |
| --- | --- | --- |
| [perov_5_tokens.zip](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/perov_5_tokens/perov_5_tokens.zip) | `train.bin`, `val.bin` | Training and validation split as uint16 token streams |
| | `test.csv` | Preprocessed test set as a CSV with the columns `material_id` and `cif`; the `data_` line of each CIF is the prompt of the composition |
| [crystallm_cif.json](https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/crystallm_cif.json) | | Vocabulary of the CIF tokenizer, registered as `crystallm_cif` |
| [crystallm_perov_5_small.zip](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/structure_generation/crystallm/crystallm_perov_5_small.zip) | `best.pdparams` | Released weights, registered as `crystallm_perov_5_small` |

The data package, vocabulary and weights are downloaded automatically on first use. The structures of Perov-5 come from the Zenodo record [10642388](https://zenodo.org/records/10642388) (CC-BY 4.0).

### Using your own data

For training, give `CIFTokenDataset` the path of a CSV file with the two columns `material_id` and `cif` (replace the `path` of the training and validation datasets in the config). On first use the CSV is run through the preprocessing chain, symmetrization, augmentation, cleaning and tokenization, and the resulting token stream is cached next to the CSV.

For sampling, the prompts come from the `data_` line of each CIF. The line must carry the non-reduced formula, for example `data_K1Sb1N1O2`; the `test.csv` of the data package holds preprocessed CIFs whose `data_` lines are ready-to-use prompts.

---

## Results

Match rate and RMSD on the CSP benchmark of the paper (Table 3), small model, with n structures generated per test composition:

| Model | Dataset | Structures per composition | Match Rate (%) | RMSD (Å) | Config | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| crystallm_perov_5_small | Perov-5 | 1 | 47.95 | 0.0966 | [crystallm_perov_5_small.yaml](crystallm_perov_5_small.yaml) | [checkpoint](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/structure_generation/crystallm/crystallm_perov_5_small.zip) |
| crystallm_perov_5_small | Perov-5 | 20 | 98.26 | 0.0236 | [crystallm_perov_5_small.yaml](crystallm_perov_5_small.yaml) | [checkpoint](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/structure_generation/crystallm/crystallm_perov_5_small.zip) |

Validity of the small model on the main test set of the paper (Table 1), one structure per prompt without the space group: 93.8%.

The weights are converted from the checkpoint released by the authors and were not retrained. The metrics are quoted from the paper; a full evaluation was not rerun in this repository.

---

## Command

```bash
# Training (single GPU)
python structure_generation/train.py -c structure_generation/configs/crystallm/crystallm_perov_5_small.yaml

# Sample by the registered name: structures for the prompts of a CSV with the columns material_id and cif
# (omit --input_path to use the whole test set of the data package)
python structure_generation/sample.py --model_name crystallm_perov_5_small --weights_name best.pdparams --mode by_dataloader --input_path prompts.csv --output_path results/crystallm_perov_5_small

# Validity and CSP metrics of the sampled structures; the ground truth is the test set of the data package
python structure_generation/sample.py --model_name crystallm_perov_5_small --weights_name best.pdparams --mode compute_metric --input_path prompts.csv --output_path results/crystallm_perov_5_small_metric
```

---

## Citation

```
@article{antunes2024crystal,
  title={Crystal structure generation with autoregressive large language modeling},
  author={Antunes, Luis M. and Butler, Keith T. and Grau-Crespo, Ricardo},
  journal={Nature Communications},
  volume={15},
  pages={10570},
  year={2024},
  doi={10.1038/s41467-024-54639-7}
}
```
