# MACE-MP-0 medium

[MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://arxiv.org/abs/2206.07697)

## Abstract

MACE is an equivariant message passing neural network for interatomic
potentials. Each layer builds many-body messages from atomic cluster expansion
and couples them with two-body distances and spherical harmonics, so a small
number of layers already captures long-range angular information. The medium
MACE-MP-0 model predicts the energy, atomic forces and stress of a crystal
structure; forces and stress are obtained from the gradient of the energy with
respect to positions and strain.

## Datasets:

The Materials Project Trajectory dataset, MPtrj 2022.9, contains 1,580,395
structures from 145,923 compounds calculated at the GGA/GGA+U level. Splits
follow the mp-id partition used by CHGNet.

| Dataset | Train | Val | Test | Properties |
| :---: | :---: | :---: | :---: | :---: |
| [MPtrj_2022.9_full](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip) | 116,738 | 14,592 | 14,593 | Energy, Force, Stress |

The split counts above are compounds. The original release is available
[here](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842).
Evaluation uses a 754-frame validation subset and a 326-frame test subset.

## Model

Atomic numbers are embedded as node features. Pair distances and angles are
encoded with radial basis functions and spherical harmonics. Interaction blocks
aggregate many-body messages, and the readout predicts atomic energies. Total
energy is the sum of atomic contributions. Forces and stress are derived from
energy gradients with respect to positions and strain.

The graph is built with a 6.0 Å cutoff; the energy label is
`uncorrected_total_energy / natoms`, the force label is taken from MPtrj, and
the stress label is `-0.1 * stress_kBar`.

## Results

<table>
    <head>
        <tr>
            <th nowrap="nowrap">Model Name</th>
            <th nowrap="nowrap">Dataset</th>
            <th nowrap="nowrap">Energy MAE(meV/atom)</th>
            <th nowrap="nowrap">Force MAE(meV/Å)</th>
            <th nowrap="nowrap">Stress MAE(GPa)</th>
            <th nowrap="nowrap">GPUs</th>
            <th nowrap="nowrap">Config</th>
            <th nowrap="nowrap">Checkpoint | Log</th>
        </tr>
    </head>
    <body>
        <tr>
            <td nowrap="nowrap">mace_mp0_medium</td>
            <td nowrap="nowrap">MPtrj_2022.9_full</td>
            <td nowrap="nowrap">16.834 / 14.170</td>
            <td nowrap="nowrap">38.876 / 92.282</td>
            <td nowrap="nowrap">0.3123 / 0.3124</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap"><a href="mace_mp0_medium_finetune.yaml">mace_mp0_medium_finetune</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip">checkpoint | log</a></td>
        </tr>
        <tr>
            <td nowrap="nowrap">mace_mp0_medium_converted</td>
            <td nowrap="nowrap">MPtrj_2022.9_full</td>
            <td nowrap="nowrap">17.026 / 13.635</td>
            <td nowrap="nowrap">41.830 / 91.800</td>
            <td nowrap="nowrap">0.3106 / 0.3119</td>
            <td nowrap="nowrap">-</td>
            <td nowrap="nowrap"><a href="mace_mp0_medium_finetune.yaml">mace_mp0_medium_finetune</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip">checkpoint | log</a></td>
        </tr>
    </body>
</table>

`mace_mp0_medium/` in the package is trained for three epochs from the converted
weights; `mace_mp0_medium_converted/` is the starting point obtained by
converting the official PyTorch weights. Reproduction details are summarized in
the [PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260).

### Training

```bash
python interatomic_potentials/train.py -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml
```

### Validation

```bash
python interatomic_potentials/train.py -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml --Global.do_train=False --Global.do_eval=True
```

### Testing

```bash
python interatomic_potentials/train.py -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml --Global.do_train=False --Global.do_test=True
```

### Prediction

```bash
# Mode 1: download the registered model package automatically
python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/

# Mode 2: use a local configuration file and checkpoint
python interatomic_potentials/predict.py \
  --config_path=mace_mp0_medium/mace_mp0_medium.yaml \
  --checkpoint_path=mace_mp0_medium/checkpoints/best.pdparams \
  --device=cpu --input_format=cif \
  --input_path=./interatomic_potentials/example_data/cifs/
```

## Citation

```bibtex
@inproceedings{batatia2022mace,
  title={MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Batatia, Ilyes and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\'a}nyi, G{\'a}bor},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
