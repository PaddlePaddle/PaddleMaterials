# SevenNet

[Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations](https://doi.org/10.1021/acs.jctc.4c00190)

## Abstract

SevenNet is an equivariant graph neural network for interatomic potentials. It represents a periodic structure as atoms and neighbors within a cutoff radius. Radial basis functions encode pair distances and spherical harmonics encode directions. Equivariant tensor products, gated nonlinearities and self-connections update atomic features. An invariant readout predicts atomic energies, whose sum gives the total energy; differentiation gives forces and stresses.

The SevenNet-0 (22May2024) architecture uses 128 channels, five interaction blocks, maximum angular degree 2 and a 5 Angstrom cutoff.

## Datasets

[MPF.2021.2.8](https://figshare.com/articles/dataset/MPF_2021_2_8/19470599) contains 187,687 structures. Use the maintainer-provided [MPF archive](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/MPF/MPF.zip), MD5 `d71e5f886400b08964914afcf6cc8421`.

| Split | Size |
| --- | ---: |
| Train | 150,395 |
| Val | 18,910 |
| Test | 18,382 |
| **Total** | **187,687** |

Extract under `data/` to obtain `data/MPF/{train,val,test}.json`, or let `MPFDataset` download missing files through the shared downloader. The class inherits `MPTrjDataset` in `ppmat/datasets/mptrj_dataset.py`. Energy is in eV/atom, force in eV/Angstrom and raw stress in kbar. The existing `Scale(-0.1)` transform converts stress once to tensile-positive GPa; Cartesian axes are preserved.

## Results

Independent validation/test MAEs have not been measured. The test columns remain unreported rather than substituting training losses.

| Model Name | Dataset | Property | MAE (Test) | GPUs | Training time | Config | Checkpoint / Log |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| sevennet0_mpf_2epoch | MPF | Energy (eV/atom) | Not evaluated | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending model URL |
| sevennet0_mpf_2epoch | MPF | Force (eV/Angstrom) | Not evaluated | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending model URL |
| sevennet0_mpf_2epoch | MPF | Stress (GPa) | Not evaluated | 1 | 29.56 h | [config](./sevennet0_mpf_2epoch.yaml) | Pending model URL |

Two fine-tuning epochs completed on the supplied training split, with 300,790 updates. The following are Paddle Huber training losses on a shared A40; component losses are unweighted and total loss is energy + force + 0.01 * stress. The pretrained checkpoint may have seen these structures.

| Epoch | Energy loss | Force loss | Stress loss | Total loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.000154418463 | 0.000322091868 | 0.002504318884 | 0.000501553519 |
| 2 | 0.000152949806 | 0.000316970197 | 0.002518541169 | 0.000495105415 |

The separately fine-tuned Torch/Paddle checkpoints are not strictly output-equivalent; selected high-force cases differ. The comparison and CPU limitations are recorded in the verification report. The fine-tuned package uses the final epoch-2 weights as `checkpoints/best.pdparams`, not a validation-selected best checkpoint.

### Training

From the repository root, extract the official converted model package and place `sevennet0_22may2024.json` at the root. The two-epoch config uses Adam with lr=1e-4, batch size 1, float32, Huber delta=0.01, and saves every epoch. Both configs require explicit operation flags.

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  -c interatomic_potentials/configs/sevennet/sevennet0_mpf_2epoch.yaml \
  Global.do_train=True Global.do_eval=False Global.do_test=False \
  Dataset.val=null \
  Trainer.pretrained_model_path=./sevennet0_22may2024/checkpoints/best.pdparams
```

The recorded paired experiment used the same saved sample order and per-structure graph construction in both frameworks. The standard trainer command above demonstrates the shared workflow; its sampler traversal need not reproduce the exact paired loss trace.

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

Use the YAML and checkpoint from the same model archive. Named loading will be available after the two model ZIP URLs and vocabulary URL are registered. The official initial conversion also has a paired [config](./sevennet0_22may2024.yaml).

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.predict \
  --config_path=sevennet0_mpf_2epoch/sevennet0_mpf_2epoch.yaml \
  --checkpoint_path=sevennet0_mpf_2epoch/checkpoints/best.pdparams \
  --input_format=cif \
  --input_path=interatomic_potentials/example_data/cifs/mp-18767-LiMnO2.cif
```

Numerical verification uses A40 CUDA. CPU replay of the close-contact case `mp-583071-1-0` produced nonfinite force/loss; CPU numerical parity is not claimed. The local vocabulary JSON is supported; published name-based loading still needs real BCE registry URLs.

## Citation

See the [original citation instructions](https://github.com/MDIL-SNU/SevenNet#citation).
