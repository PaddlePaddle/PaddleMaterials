# SevenNet

[Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations](https://doi.org/10.1021/acs.jctc.4c00190)

## Abstract

SevenNet predicts energies, atomic forces and stresses for periodic structures. Atoms and neighboring pairs form a graph. Radial basis functions encode distances, while spherical harmonics encode directions. Equivariant message-passing blocks combine these features to update atomic representations. An invariant readout predicts atomic energies, which are summed to obtain the total energy. Automatic differentiation gives forces and stresses.

![NequIP network architecture](https://raw.githubusercontent.com/zyy-123-zyy/PaddleMaterials/4836d01e44be3ecc4ccaac8aa63475cd54b359ac/interatomic_potentials/docs/nequip-figure1.png)

NequIP architecture, Figure 1 from Batzner et al., [Nature Communications 13, 2453 (2022)](https://doi.org/10.1038/s41467-022-29939-5). This illustrates the architecture underlying SevenNet; the current model uses five interaction blocks.

## Datasets

[MPF.2021.2.8](https://figshare.com/articles/dataset/MPF_2021_2_8/19470599) contains 187,687 structures. Download the [MPF archive](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/MPF/MPF.zip).

| Split | Size |
| --- | ---: |
| Train | 150,395 |
| Val | 18,910 |
| Test | 18,382 |
| **Total** | **187,687** |

Extract the archive under `data/` to obtain `data/MPF/train.json`, `val.json` and `test.json`. Missing files can also be downloaded automatically by `MPFDataset`. The configuration converts raw stress labels from kbar to tensile-positive GPa once.

## Results

| Model Name | Dataset | Property | MAE (Test) | GPUs | Training time | Config | Checkpoint / Log |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| sevennet0_mpf_2epoch | MPF | Energy (eV/atom) | 0.01714008 | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending BCE URL |
| sevennet0_mpf_2epoch | MPF | Force (eV/Angstrom) | 0.04211311 | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending BCE URL |
| sevennet0_mpf_2epoch | MPF | Stress (GPa) | 0.31295353 | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending BCE URL |

The final checkpoint after two fine-tuning epochs is evaluated on all 18,382 MPF test structures. MAEs are accumulated over structures for energy, Cartesian components for force and six independent components for stress.

### Training

Run commands from the repository root. Extract `sevennet0_22may2024.zip` and `sevennet0_mpf_2epoch.zip` there, and place `sevennet0_22may2024.json` alongside them. The command below fine-tunes the converted pretrained model for two epochs.

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  -c interatomic_potentials/configs/sevennet/sevennet0_mpf_2epoch.yaml \
  Global.do_train=True Global.do_eval=False Global.do_test=False \
  Dataset.val=null \
  Trainer.pretrained_model_path=./sevennet0_22may2024/checkpoints/best.pdparams
```

### Validation

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  -c interatomic_potentials/configs/sevennet/sevennet0_mpf_2epoch.yaml \
  Global.do_train=False Global.do_eval=True Global.do_test=False \
  Trainer.pretrained_model_path=./sevennet0_mpf_2epoch/checkpoints/best.pdparams
```

### Testing

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  -c interatomic_potentials/configs/sevennet/sevennet0_mpf_2epoch.yaml \
  Global.do_train=False Global.do_eval=False Global.do_test=True \
  Trainer.pretrained_model_path=./sevennet0_mpf_2epoch/checkpoints/best.pdparams
```

### Prediction

Use the configuration and weights from the same archive.

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.predict \
  --config_path=sevennet0_mpf_2epoch/sevennet0_mpf_2epoch.yaml \
  --checkpoint_path=sevennet0_mpf_2epoch/checkpoints/best.pdparams \
  --input_format=cif \
  --input_path=interatomic_potentials/example_data/cifs/mp-18767-LiMnO2.cif
```

Use CUDA for prediction; an extreme close-contact structure produced nonfinite forces on CPU.

## Citation

```bibtex
@article{park_scalable_2024,
  title={Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations},
  author={Park, Yutack and Kim, Jaesun and Hwang, Seungwoo and Han, Seungwu},
  journal={Journal of Chemical Theory and Computation},
  volume={20},
  number={11},
  pages={4857--4868},
  year={2024},
  doi={10.1021/acs.jctc.4c00190}
}
```
