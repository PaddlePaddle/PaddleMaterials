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

Mean absolute errors on the 754-frame validation and 326-frame test splits.
Energy is in meV/atom, force in eV/Å, and stress in GPa. Both checkpoints are
distributed in the same model package: `mace_mp0_medium/` is trained for three
epochs from the converted weights, `mace_mp0_medium_converted/` is the
converted starting point.

| weights | split | frames | Energy MAE | Force MAE | Stress MAE | Configuration | Checkpoint |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 3 epochs | validation | 754 | 16.834 | 0.038876 | 0.312294 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) (`mace_mp0_medium/`) |
| converted | validation | 754 | 17.026 | 0.041830 | 0.310582 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) (`mace_mp0_medium_converted/`) |
| 3 epochs | test | 326 | 14.170 | 0.092282 | 0.312396 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) (`mace_mp0_medium/`) |
| converted | test | 326 | 13.635 | 0.091800 | 0.311856 | [YAML](mace_mp0_medium_finetune.yaml) | [model package](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip) (`mace_mp0_medium_converted/`) |

Reproduction details are summarized in the
[PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260).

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
