# HIENet

[A Materials Foundation Model via Hybrid Invariant-Equivariant Architectures](https://arxiv.org/abs/2503.05771)

![HIENet Overview](../../docs/hienet.png)

## Abstract

HIENet is a machine learning interatomic potential for crystalline materials that predicts total energy, per-atom forces, and the stress tensor from a periodic crystal graph. Rather than committing to a fully invariant or fully equivariant design, it mixes the two: one invariant message-passing layer (graph-transformer style, gated attention over scalar features) is followed by four equivariant layers built from tensor products with spherical harmonics up to l = 3. The energy is read out from invariant scalars, and forces and stress are computed as position and strain derivatives of the energy, so force conservation, force equilibrium, and stress symmetry hold by construction. Trained on the Materials Project Trajectory dataset, HIENet reports state-of-the-art energy/force/stress MAE with higher inference throughput than fully equivariant models such as EquiformerV2 and SevenNet. This directory contains the PaddlePaddle implementation.

## Datasets

HIENet is trained on the [Materials Project Trajectory (MPtrj) dataset](https://figshare.com/articles/dataset/Materials_Project_Trajectory_MPtrj_Dataset/23713842). It collects GGA/GGA+U static and relaxation trajectories of inorganic crystals:

- 145,923 unique compounds
- 1,580,395 crystal structures

Each structure carries the labels used for training: the uncorrected total energy (eV), forces (eV/Å), and the stress tensor (kBar).

## Models

A crystal is converted to a periodic graph: nodes are atoms with one-hot species embeddings, and an edge j→i is created for every periodic image within the cutoff radius of 5.0 Å. Edge features are 8 radial Bessel basis functions damped by a polynomial envelope (p = 6):

$$
\bm{h}_{ji} = \frac{2\sin\left(\frac{n\pi}{R_{\text{cut}}}\|\bm{r}_{ji}\|_{2}\right)}{R_{\text{cut}}\|\bm{r}_{ji}\|_{2}} f_{\text{poly}}\left(\|\bm{r}_{ji}\|_{2}, R_{\text{cut}}\right).
$$

The hybrid stack then runs one invariant layer followed by four equivariant layers:

- The invariant layer updates scalar node features through gated attention, with key/query/value projections taken from concatenated node and edge features.
- Each equivariant layer carries node features as irreps `512x0e + 128x1e + 64x2e + 32x3e` and updates them with tensor products against spherical harmonics of the edge vectors (lmax = 3), followed by a gated skip connection.

The total energy is a sum of per-atom readouts of the invariant (l = 0) channels:

$$
E_{\text{tot}} = \sum_{i} \mathbf{W}_{e} \bm{f}_{i,0}.
$$

Forces and stress are derivative-based, which guarantees a conservative force field, zero net force in the absence of external influences, and a symmetric stress tensor:

$$
\mathbf{F}_i = -\frac{\partial E_{\text{tot}}}{\partial \mathbf{p}_i},
\qquad
\boldsymbol{\sigma}_{ij} = \frac{1}{V}\frac{\partial E_{\text{tot}}}{\partial \varepsilon_{ij}}.
$$

### Configuration constants

`hienet_mptrj.yaml` carries no per-element arrays:

- The species map is the registered vocabulary `hienet_mptrj`, named by the top-level `Vocabulary` entry of the config.
- `shift` holds the per-element reference energies. With the default entry `elemwise_reference_energies`, a run that trains from scratch fits them from the training set before the first step, with the same recipe as the original training entry.
- `scale` is the MPtrj force RMS, `0.799`, applied to every species; `force_rms` computes it from the training set instead.

When inferring or fine-tuning from released weights, both `shift` and `scale` are restored from the checkpoint. Explicit lists are used as they are.

## Results

| Model Name   | Dataset | Energy MAE (meV/atom) / Force MAE (meV/Å) / Stress MAE (kBar) | Config                            |
| :----------- | :------ | :------------------------------------------------------------ | :-------------------------------- |
| hienet_mptrj | MPtrj   | 6.77 / 24.82 / 2.31                                           | [hienet_mptrj](hienet_mptrj.yaml) |

**Note**: The model weights were converted from the [HIENet](https://github.com/divelab/AIRS) official torch implementation (the released checkpoint). We did not retrain the model on the full MPtrj dataset, so the MAE metrics in the table are cited from Table 2 of the original [paper](https://arxiv.org/abs/2503.05771) (validation split).

### Training

```bash
# multi-gpu training on MPtrj (the dataset archive downloads automatically)
python -m paddle.distributed.launch --gpus="0,1,2,3" interatomic_potentials/train.py -c interatomic_potentials/configs/hienet/hienet_mptrj.yaml
# single-gpu training on MPtrj
python interatomic_potentials/train.py -c interatomic_potentials/configs/hienet/hienet_mptrj.yaml
```

### Validation

```bash
# Adjust program behavior on-the-fly using command-line parameters, e.g. --Global.do_eval=True

python interatomic_potentials/train.py -c interatomic_potentials/configs/hienet/hienet_mptrj.yaml Global.do_eval=True Global.do_train=False Global.do_test=False Trainer.pretrained_model_path='your checkpoint path(*.pdparams)'
```

### Testing

```bash
# Evaluate the model's performance on the test dataset.

python interatomic_potentials/train.py -c interatomic_potentials/configs/hienet/hienet_mptrj.yaml Global.do_test=True Global.do_train=False Global.do_eval=False Trainer.pretrained_model_path='your checkpoint path(*.pdparams)'
```

### Prediction

```bash
# Predict energy, forces, and stress for new crystal structures.
# The prediction results will be saved in a CSV file specified by the save_path parameter. Default save_path is 'result.csv'.

# Mode 1: Leverage the registered pre-trained model. The implementation includes automated model download functionality, eliminating the need for manual configuration.
python interatomic_potentials/predict.py --model_name='hienet_mptrj' --input_format=cif --input_path='./interatomic_potentials/example_data/cifs/'

# Mode 2: Use a custom configuration file and checkpoint.
python interatomic_potentials/predict.py --config_path='interatomic_potentials/configs/hienet/hienet_mptrj.yaml' --checkpoint_path='./checkpoints/hienet_mptrj.pdparams' --input_format=cif --input_path='./interatomic_potentials/example_data/cifs/'
```

## CINN execution

Forces and stress are differentiated inside the forward boundary, so the whole boundary must run
in one eager frame: an empty tensor read at the start of the boundary makes SOT capture fall
back to eager, and the model runs eagerly when `Execution.backend=cinn` is selected. Keep the
default SOT capture (`full_graph: false`); the AST tier (`full_graph: true`) passes traced PIR
values to the message-passing layer, which rejects them. See [CINN execution
backend](../../../docs/cinn.md) for details.

## Citation

```bibtex
@misc{yan2025materialsfoundationmodelhybrid,
      title={A Materials Foundation Model via Hybrid Invariant-Equivariant Architectures},
      author={Keqiang Yan and Montgomery Bohde and Andrii Kryvenko and Ziyu Xiang and Kaiji Zhao and Siya Zhu and Saagar Kolachina and Doğuhan Sarıtürk and Jianwen Xie and Raymundo Arroyave and Xiaoning Qian and Xiaofeng Qian and Shuiwang Ji},
      year={2025},
      eprint={2503.05771},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2503.05771},
}
```
