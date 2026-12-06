# MACE-MP-0 medium

## Abstract

MACE-MP-0 medium is an equivariant interatomic potential for crystalline
materials. It predicts energy, atomic forces and stress from a crystal
structure, using higher-order messages built from atomic cluster expansion.

## Data

MPtrj 2022.9 contains 1,580,395 structures from 145,923 compounds calculated at
the GGA/GGA+U level. Splits follow the mp-id partition used by CHGNet, with
116,738 / 14,592 / 14,593 compounds for train, validation and test.

The processed dataset is available
[here](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip);
the original release is available
[here](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842).

## Model

Atomic numbers are embedded as node features. Pair distances and angles are
encoded with radial basis functions and spherical harmonics. Interaction blocks
aggregate many-body messages, and the readout predicts atomic energies. Total
energy is the sum of atomic contributions. Forces and stress are derived from
energy gradients with respect to positions and strain.

## Results

The table reports validation and test mean absolute errors for the Paddle
checkpoint. Energy is in meV/atom, force in eV/Å, and stress in GPa.
Configuration, checkpoint and reproduction details are linked in the table.

| split | frames | Energy MAE | Force MAE | Stress MAE | Configuration | Checkpoint | Reproduction details |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| validation | 754 | 16.9411 | 0.061174 | 0.42211 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) | [PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260) |
| test | 326 | 14.0511 | 0.062653 | 0.46027 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) | [PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260) |

## Training

Training uses the repository training entry point and
[mace_mp0_medium_finetune.yaml](mace_mp0_medium_finetune.yaml).

## Prediction

Run from the repository root to download the registered model package and
predict CIF structures:

```bash
python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/
```

The package can also be loaded from local files:

```bash
python interatomic_potentials/predict.py \
  --config_path=mace_mp0_medium/mace_mp0_medium.yaml \
  --checkpoint_path=mace_mp0_medium/checkpoints/best.pdparams \
  --device=cpu --input_format=cif \
  --input_path=./interatomic_potentials/example_data/cifs/
```
