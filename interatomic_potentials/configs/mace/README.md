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

[MPtrj 2022.9](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip),
the Materials Project Trajectory dataset (the original release is available
[here](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842)),
contains 1,580,395 structures of 145,923 compounds calculated at the GGA/GGA+U
level. The energy label is `uncorrected_total_energy / natoms`, the force label
is taken from MPtrj, and the stress label is `-0.1 * stress_kBar`.

## Model

Atomic numbers are embedded as node features. Pair distances and angles are
encoded with radial basis functions and spherical harmonics. Interaction blocks
aggregate many-body messages, and the readout predicts atomic energies. Total
energy is the sum of atomic contributions. Forces and stress are derived from
energy gradients with respect to positions and strain.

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
            <td nowrap="nowrap">MPtrj_2022.9</td>
            <td nowrap="nowrap">16.834</td>
            <td nowrap="nowrap">38.876</td>
            <td nowrap="nowrap">0.3123</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap"><a href="mace_mp0_medium.yaml">mace_mp0_medium</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip">checkpoint</a></td>
        </tr>
        <tr>
            <td nowrap="nowrap">mace_mp0_medium_converted</td>
            <td nowrap="nowrap">MPtrj_2022.9</td>
            <td nowrap="nowrap">17.026</td>
            <td nowrap="nowrap">41.830</td>
            <td nowrap="nowrap">0.3106</td>
            <td nowrap="nowrap">-</td>
            <td nowrap="nowrap">-</td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium_converted.zip">checkpoint</a></td>
        </tr>
    </body>
</table>

`mace_mp0_medium` is trained from scratch on MPtrj for three epochs;
`mace_mp0_medium_converted` is the converted official MACE-MP-0 medium weights
before any PaddleMaterials training, evaluated with the same validation fold.
Both are registered in `MODEL_REGISTRY`, so inference can load either one by
name. Reproduction details are kept in the
[PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260).

### Training

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium.yaml
```

The configuration starts from random initialisation: both
`Trainer.pretrained_model_path` and `Trainer.resume_from_checkpoint` are empty.

### Evaluation

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium.yaml \
  Global.do_train=False Global.do_eval=True
```

### Prediction

```bash
python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/

python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium_converted --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/
```

Passing `--model_name` downloads the registered package to
`~/.paddlemat/weights/` and loads the YAML and `best.pdparams` inside it. Use
`--config_path` and `--checkpoint_path` for a local checkpoint.

## Citation

```bibtex
@inproceedings{batatia2022mace,
  title={MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Batatia, Ilyes and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\'a}nyi, G{\'a}bor},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
