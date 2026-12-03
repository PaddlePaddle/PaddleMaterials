# MACE-MP-0 medium

MACE is an equivariant interatomic potential that constructs higher-order
messages with atomic cluster expansion and predicts energies, forces and
stresses from a single model. This directory contains the PaddlePaddle
implementation of the MACE-MP-0 medium architecture (89 elements, H to Bi) and
the released `mace_mp0_medium` weights. The released weights are obtained by
fine-tuning the converted official MACE-MP-0 medium checkpoint on MPtrj for
2000 optimisation steps with PaddlePaddle.

## Model

The model follows the architecture of the original MACE paper; the schematic is
given in Figure 1 of [Batatia et al. (2024)](https://arxiv.org/abs/2401.00096),
and the implementation reproduces that computation graph without architectural
modifications. Atomic numbers are embedded as node features. Pair distances are
expanded in a Bessel radial basis and angles in spherical harmonics. Two
interaction blocks propagate many-body messages through symmetric tensor
contractions, and a non-linear readout produces the atomic energy. The total
energy is the sum of the atomic energies, while forces and stresses are obtained
by differentiating the total energy with respect to positions and strain.

The hyper-parameters are those of
[`mace_mp0_medium.yaml`](mace_mp0_medium.yaml):

| parameter | value |
| --- | --- |
| cutoff `r_max` | 6.0 Å |
| Bessel functions `num_bessel` | 10 |
| maximum degree `max_ell` | 3 |
| interaction blocks `num_interactions` | 2 |
| hidden irreps | `128x0e+128x1o` |
| radial MLP | `[64, 64, 64]` |
| correlation order | 3 |
| elements `num_elements` | 89 |

### Data and labels

Training and evaluation use the Materials Project Trajectory (MPtrj, 2022.9)
dataset, the same files as the CHGNet configuration:
`./data/MPtrj_2022.9_full/{train,val,test}.json`. The splits contain 145,923
compounds and 1,580,395 structures at the GGA/GGA+U level. The training subset
is material-disjoint from the validation and test subsets.

Labels are used unchanged from MPtrj, except for the stress unit:

- energy: `uncorrected_total_energy / natoms`, reported in meV/atom;
- force: the stored MPtrj forces, reported in eV/Å;
- stress: `-0.1 * stress_kBar`, reported in GPa, with aggregates over the six
  independent components of the symmetric tensor unless stated otherwise.

Graphs are built with a 6.0 Å cutoff, `canonical = False`, `primitive = False`
and `niggli = False`, matching the model configuration.

## Training

The released weights are the result of 2000 optimiser steps starting from the
official MACE-MP-0 medium weights converted to Paddle. Training uses Adam with
weight decay 0, a constant learning rate of `1e-6`, the model's SmoothL1 loss
with energy : force : stress weights `1 : 1 : 0.1`, global gradient clipping at
10 and seed 42. Batches are packed to at most 112 atoms and 8 frames. The run
used one Tesla V100-PCIE-16GB with a peak memory of 7,012 MB and took 11,791 s
including in-loop validation. The 40,010-frame training subset is drawn from the
MPtrj training split.

The training configuration is
[`mace_mp0_medium_finetune.yaml`](mace_mp0_medium_finetune.yaml):

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml
```

The converted starting weights are expected at
`./weights/mace_mp0_medium_converted.pdparams`.

## Results

The table reports the released Paddle weights only, in float32. Validation ran
on one Tesla V100-PCIE-16GB; 40 of the 326 test frames ran on CPU, with a
negligible difference (Section 9 of the report). The validation set is a fixed
subset of 754 frames from 60 materials of the MPtrj validation split; the test
set contains the 326 frames that fit in memory, out of 340, and was opened once
after checkpoint selection. All entries are MAEs in the units defined above.

| split | frames | Energy (meV/atom) | Force (eV/Å) | Stress (GPa) |
| --- | ---: | ---: | ---: | ---: |
| validation | 754 | 16.9411 | 0.061174 | 0.42211 |
| test | 326 | 14.0511 | 0.062653 | 0.46027 |

Per-step validation values, the pre-registered checkpoint-selection rule, the
held-out test evaluation, the cross-framework parity checks and the reload
verification are documented in the
[validation report](mace_mp0_medium_validation_report.md).

Cross-framework parity was measured on the converted starting weights, not on
the fine-tuned checkpoint. On the same 754 validation frames and labels, the
PyTorch and Paddle implementations give the same accuracy: energy
17.0261 meV/atom on both sides, force 0.061427 eV/Å on both sides and
six-component stress 0.422468 GPa on both sides. The largest per-frame
prediction differences are 1.58e-5 eV/atom, 1.53e-5 eV/Å and 6.56e-5 GPa
(Section 13 of the report).

## Checkpoint and prediction

`--model_name=mace_mp0_medium` downloads the released archive:

https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip

| artifact | SHA256 |
| --- | --- |
| `mace_mp0_medium.zip` | `ef2eef766e4d485ed99507a1014d3cab704dd7a73e7cf5ee4393bf5a65dbbb08` |
| packaged `checkpoints/best.pdparams` | `6182192a55304de567c9c544dce8568f2a37d8881e113e91a96c76ce461ccb96` |

Run from the repository root after installing the project dependencies:

```bash
python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/
```

Alternatively, after extracting `mace_mp0_medium.zip` into the repository root:

```bash
python interatomic_potentials/predict.py \
  --config_path=mace_mp0_medium/mace_mp0_medium.yaml \
  --checkpoint_path=mace_mp0_medium/checkpoints/best.pdparams \
  --device=cpu --input_format=cif \
  --input_path=./interatomic_potentials/example_data/cifs/
```

The archive contains its own YAML and checkpoint, so both entry points run
without further preparation.

## Validation

The released checkpoint loads strictly into the model (63/63 tensors), and a
save–reload–predict round trip reproduces the predictions to within 0, 3.81e-6
eV/Å and 2.12e-5 GPa for energy, force and stress. Cross-framework checks
against the original PyTorch implementation, on the converted checkpoint and a
fixed sample, agree to 1.29e-5 eV/Å for forces, 6.74e-6 GPa for stresses and
3.84e-6 for the largest parameter-gradient difference; the converted weights
themselves differ from the PyTorch tensors by at most 6.47e-7. The limits of
this evidence are stated in the validation report.

## Citation

```bibtex
@article{batatia2024mace,
  title={MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Batatia, Ilyes and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\'a}nyi, G{\'a}bor},
  journal={arXiv preprint arXiv:2401.00096},
  year={2024}
}
```
