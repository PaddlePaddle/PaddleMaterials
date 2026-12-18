# CrystaLLM

[CRYSTAL STRUCTURE GENERATION WITH AUTOREGRESSIVE LARGE LANGUAGE MODELING](https://www.nature.com/articles/s41467-024-54639-7)

## Abstract

Crystal structure prediction from a chemical composition is often the first step in predicting the structure and properties of a material, yet most current methods are computationally expensive. CrystaLLM is a methodology for the versatile generation of crystal structures, based on the autoregressive large language modeling of the Crystallographic Information File (CIF) format. Trained on millions of CIF files, it models crystal structures through text and produces plausible crystal structures for a wide range of inorganic compounds unseen in training, as shown by ab initio simulations.

![CrystaLLM Overview](../../docs/crystallm.png)

---

## Model Description

CrystaLLM treats a crystal as text: a CIF file is tokenized, and a decoder-only GPT performs standard language modeling on the token sequence, predicting the next token from the previous ones.

| Hyperparameter | Value |
| --- | --- |
| Number of layers | 8 |
| Number of attention heads | 8 |
| Embedding dimension | 512 |
| Context length | 1024 tokens |
| Vocabulary size | 371 tokens |
| Bias in linear and layer norm layers | none |
| Output head | tied to the token embedding |
| Feed-forward hidden dimension | 2048 (4 x 512) |
| Feed-forward activation | GELU |

Each block holds a causal self-attention layer followed by a feed-forward layer, both with residual connections and pre-layer normalization. The output head shares its weights with the token embedding.

### Sampling

Structures are generated token by token. At every step the next token is drawn from the 10 most likely tokens at a temperature of 1.0, and generation stops after two consecutive newlines, the separator between two CIF files.

The attention dropout, 0.1 for the released weights, is applied by the attention operator itself and therefore stays active in evaluation and sampling as well as in training. Set the dropout of the model to 0 to sample without attention dropout.

A generation is conditioned on a prompt, the head of a CIF file. By default the prompt is the `data_` line, which carries the composition; with the space group line added, the generation is conditioned on the space group too.

---

## Dataset Description

- **Perov-5**: 18,928 perovskite structures with 5 atoms in each unit cell (ABX$_3$-like). The released weights were trained on it. The structures come from the Zenodo record [10642388](https://zenodo.org/records/10642388) (CC-BY 4.0).

A crystal is stored as preprocessed CIF text whose `data_` line carries the non-reduced formula, for example `data_K1Sb1N1O2`; this line is the prompt of the composition. Training and validation read the CIFs as uint16 token streams, sampling reads a CSV with the columns `material_id` and `cif`; each `material_id` must be unique and free of `/` and `\`, as it names the sampled files. Other CIF data can be used for training when it is provided as such a CSV.

#### Downloads

| Item | Content |
| --- | --- |
| [perov_5_tokens.zip](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/perov_5_tokens/perov_5_tokens.zip) | `train.bin` and `val.bin` (token streams), `test.csv` (the test set: prompts and reference structures) |
| [crystallm_cif.json](https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/crystallm_cif.json) | Vocabulary of the CIF tokenizer |
| [crystallm_perov_5_small.zip](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/structure_generation/crystallm/crystallm_perov_5_small.zip) | Released weights (`best.pdparams`) with the config that loads them |

---

## Results

One structure per composition on the test set of Perov-5 (3,785 compositions, prompts without the space group), evaluated with the metric of this repository:

| Model | Dataset | Structures | Validity (%) | Match Rate (%) | RMSD (Å) |
| --- | --- | --- | ---: | ---: | ---: |
| crystallm_perov_5_small | Perov-5 | sampled in this repository | 76.3 | 17.8 | 0.1383 |
| crystallm_perov_5_small | Perov-5 | released by the authors | 76.5 | 18.8 | 0.1394 |

The weights are converted from the checkpoint released by the authors and were not retrained. Both rows are evaluated on the same test set with the metric of this repository: the first samples one structure per composition with the converted weights, the second uses the structures released by the authors. The two agree, so the sampling path of this repository matches the authors' implementation.

---

## Command

```bash
# Training (single GPU)
python structure_generation/train.py -c structure_generation/configs/crystallm/crystallm_perov_5_small.yaml

# Sample by the registered name: structures for the prompts of a CSV with the columns material_id and cif
# (omit --input_path to use the whole test set of the data package)
python structure_generation/sample.py --model_name crystallm_perov_5_small --weights_name best.pdparams --mode by_dataloader --input_path prompts.csv --output_path results/crystallm_perov_5_small

# Sample by the chemical formula: the structures of one composition, conditioned on its data_ line
python structure_generation/sample.py --model_name crystallm_perov_5_small --weights_name best.pdparams --mode by_chemical_formula --chemical_formula K1Sb1N1O2 --output_path results/crystallm_perov_5_small_formula

# Validity and CSP metrics of the sampled structures; the ground truth is the test set of the data package
python structure_generation/sample.py --model_name crystallm_perov_5_small --weights_name best.pdparams --mode compute_metric --input_path prompts.csv --output_path results/crystallm_perov_5_small_metric
```

---

## CINN execution

Sampling grows the token sequence by one at every step. When running this model with `Execution.backend=cinn`, set `Execution.__init_params__.full_graph=true` so that the whole boundary is captured as one graph:

```yaml
Execution:
  backend: cinn
  __init_params__:
    full_graph: true
    dynamic_shape: true  # default
```

Without `full_graph`, `sample()` raises an error, because the default SOT capture compiles again at every new sequence length; the training and validation forward pass can use the default capture.

The boundary declares the batch and sequence axes of the token ids as dynamic. In eval mode and sampling the prompt length can change between calls without a new compilation; training keeps static shapes. CINN does not support mixed precision, which the config enables, so turn `Trainer.use_amp` off when training with CINN. See [CINN execution backend](../../../docs/cinn.md) for details.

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
