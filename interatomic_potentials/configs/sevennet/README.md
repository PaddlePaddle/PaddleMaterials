# SevenNet

[Original implementation](https://github.com/MDIL-SNU/SevenNet)

## Abstract

SevenNet is an equivariant graph neural network for interatomic potentials. It learns a local atomic energy function from atomic species and neighboring environments, then obtains forces and stresses by differentiating the total energy. The checkpoint used here is SevenNet-0 (22May2024), pretrained on MPF.2021.2.8.

## Datasets

### MPF

[MPF.2021.2.8](https://figshare.com/articles/dataset/MPF_2021_2_8/19470599) contains 187,687 structures from 62,783 materials and covers 89 elements. The reconstructed material-grouped partition uses seed 1:

| Split | Size |
| --- | ---: |
| Train | 168,909 |
| Val | 9,388 |
| Test | 9,390 |
| **Total** | **187,687** |

The supplied data archive contains `train_sample.json` (3 training structures for a short workflow check), `val_256.json` (256 validation structures covering 86 elements) and `large_force.json` (2 additional boundary cases). Extract the data archive at the repository root to create `data/MPF_2021_2_8/`. The results below use `val_256.json`. This reconstructed split may overlap checkpoint pretraining and is not an independent paper benchmark.

The MPF records are normalized to the existing `MPTrjDataset` JSON schema so that its structure construction, graph caching and collation can be reused. The data remains MPF. Atomic coordinates and cell orientations are preserved; raw stress is converted once from kbar to tensile-positive GPa with a factor of -0.1. No further stress-label conversion is applied by this configuration.

## Model

SevenNet builds a periodic graph with atoms as nodes and neighboring pairs within a cutoff radius as edges. Atomic species initialize scalar node features. Interatomic distances are expanded in a radial basis, while spherical harmonics encode the directions of neighboring atoms.

Each interaction block combines radial weights and angular features with equivariant tensor products to update scalar, vector and higher-order atomic features. Gated nonlinearities and self-connections propagate these features through successive blocks. Under rotations, the features transform according to their angular orders, while the final scalar energy remains invariant.

The readout predicts an energy contribution for each atom and sums these contributions:

```math
E_{\mathrm{total}} = \sum_i E_i, \qquad
\mathbf{F}_i = -\frac{\partial E_{\mathrm{total}}}{\partial \mathbf{r}_i}.
```

Stress is obtained from the response of the total energy to cell strain. The converted SevenNet-0 checkpoint uses five interaction blocks, a maximum spherical-harmonic degree of 2 and a 5 Angstrom cutoff, with 842,623 trainable parameters. The submitted configuration and weight-package configuration describe this same model.

## Results

| Model Name | Dataset | Property | MAE | GPUs | Training time | Config | Checkpoint / Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sevennet0_22may2024 | MPF, 256 validation structures | Energy (eV/atom) | 0.009667384 | 1 | Pretrained weight conversion | [config](./sevennet0_22may2024.yaml) | Pending upload |
| sevennet0_22may2024 | MPF, 256 validation structures | Force (eV/Angstrom) | 0.031314170 | 1 | Pretrained weight conversion | [config](./sevennet0_22may2024.yaml) | Pending upload |
| sevennet0_22may2024 | MPF, 256 validation structures | Stress (GPa) | 0.18778436 | 1 | Pretrained weight conversion | [config](./sevennet0_22may2024.yaml) | Pending upload |

> **Note:** Results use the unchanged converted checkpoint on one A40. MAE is averaged per structure; stress includes all nine matrix entries. The two additional large-force cases contain four force components exceeding the strict 1e-4 eV/Angstrom conversion tolerance; details are retained in the verification archive. The short training check does not produce the checkpoint used for this table.

### Training

Run from the repository root after following the [installation guide](../../../Install.md). Extract the matching weight and data archives first. This command checks one epoch of fine-tuning on the three MPF training fixtures and saves its results separately:

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet0_22may2024.yaml \
  Global.do_train=True Global.do_eval=False Global.do_test=False \
  Trainer.max_epochs=1 Trainer.save_freq=1 \
  Trainer.best_metric_indicator=train_loss \
  Trainer.output_dir=./output/mpf_training_check
```

### Validation

Evaluate the converted checkpoint on the supplied 256 MPF validation structures:

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet0_22may2024.yaml
```

### Testing

Evaluate the two additional large-force structures. This command is a boundary check, not the full 9,390-structure test split:

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet0_22may2024.yaml \
  Global.do_train=False Global.do_eval=False Global.do_test=True
```

### Prediction

Extract `sevennet0_22may2024.zip` at the repository root and use the paired configuration and checkpoint:

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.predict \
  --config_path sevennet0_22may2024/sevennet0_22may2024.yaml \
  --checkpoint_path sevennet0_22may2024/checkpoints/best.pdparams \
  --input_format cif \
  --input_path interatomic_potentials/example_data/cifs/mp-18767-LiMnO2.cif
```

Native prediction returns total energy in eV, forces in eV/Angstrom and compressive-positive stress in eV/Angstrom^3. The standard training interface returns energy per atom and tensile-positive stress matrices in GPa. Input derivatives remain enabled for force and stress prediction.

## Citation

See the [original citation instructions](https://github.com/MDIL-SNU/SevenNet#citation).
