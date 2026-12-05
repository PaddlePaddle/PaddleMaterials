# SevenNet

[Original implementation](https://github.com/MDIL-SNU/SevenNet)

## Abstract

SevenNet is an equivariant graph neural network for interatomic potentials. It uses atomic species and periodic neighborhoods to predict total energy, with forces and stresses obtained by differentiating the energy. This integration provides the standard PaddleMaterials training and prediction interfaces.

## Datasets

### MPF

[MPF.2021.2.8](https://figshare.com/articles/dataset/MPF_2021_2_8/19470599) contains 187,687 structures from 62,783 materials, covering 89 elements. The local material-grouped split uses seed 1:

| Dataset | Train | Validation | Test |
| --- | --- | --- | --- |
| MPF.2021.2.8 | 168,909 | 9,388 | 9,390 |

Weight conversion is evaluated on 256 validation structures from different materials, covering 86 elements. Two additional large-force structures are reported separately. Cartesian orientations are preserved, and raw VASP stresses are converted from kbar to tensile-positive GPa by multiplying by -0.1 once. This split differs from the authors' original split. Released weights may have seen these structures during training, so the reported MAE is a migration check rather than an independent paper benchmark.

### MPtrj

The [MPtrj dataset](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842) provides crystal structures with energy, force and stress labels. The example training configuration reuses `MPTrjDataset` and its existing structure and graph caches. Download the [PaddleMaterials dataset archive](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip) and extract it under `data/MPtrj_2022.9_full/` to obtain `train.json`, `val.json` and `test.json`. The standard dataset interface uses energy per atom in eV/atom, forces in eV/Angstrom and tensile-positive stresses in GPa. MPtrj is used for the example training workflow; the conversion results below use MPF.

## Model

SevenNet reuses the repository's e3nn tensor products, linear layers, spherical harmonics, activations and fully connected networks, as well as its scatter and loss functions. Periodic graphs use `FindPointsInSpheres`; training and prediction use `BaseTrainer` and `PotentialPredictor`. The `forward`, `_forward` and `predict` methods follow the existing model interfaces. Public e3nn modules are unchanged; the necessary feature selection is confined to the existing SevenNet gate layer.

The converted checkpoint is **SevenNet-0 (22May2024)** with 842,623 parameters, five interaction blocks, `lmax=2` and a 5 Angstrom cutoff. Use the configuration shipped with this checkpoint for inference. The [example training configuration](./sevennet_mptrj.yaml) is a separate, smaller model with 32 channels, three interaction blocks, `lmax=1` and a 4.5 Angstrom cutoff. All training parameters remain in that YAML.

## Results

The following results compare the official PyTorch checkpoint with its Paddle conversion on the same 256 MPF validation structures in float32. The weights were converted without retraining or parameter updates.

| Model Name | Dataset | Energy MAE (eV/atom) | Force MAE (eV/Angstrom) | Stress MAE (GPa) | GPUs | Training time | Config | Checkpoint / Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SevenNet-0 PyTorch (22May2024) | MPF, 256 validation structures | 0.009667357 | 0.037297744 | 0.25384758 | 1 (inference) | Not retrained | Official checkpoint configuration | [Official release](https://github.com/MDIL-SNU/SevenNet); reference outputs in verification package |
| SevenNet-0 Paddle | Same structures | 0.009667383 | 0.037297740 | 0.25384761 | 1 (inference) | Not retrained | `sevennet0_22may2024/sevennet0_22may2024.yaml` in weight package | [Checkpoint, validation data and logs](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699), extraction code: `6699` |

Energy MAE is computed per atom, force MAE over Cartesian components, and stress MAE over six independent components. These are conversion results, not results from a new full-dataset training run. The official checkpoint's epoch metadata is 493; no new 450-epoch run is claimed.

| Property | Maximum absolute PyTorch/Paddle difference | Absolute tolerance |
| --- | --- | --- |
| Energy per atom (eV/atom) | 1.27157e-6 | 1e-4 |
| Force (eV/Angstrom) | 2.28882e-5 | 1e-4 |
| Stress (GPa) | 3.05176e-5 | 1e-3 |

All 256 validation structures satisfy these tolerances. The two additional large-force structures have two force components exceeding the absolute tolerance, with a maximum difference of 1.22070e-4 eV/Angstrom. These exceptions are retained in the verification package. All 70 checkpoint entries load without parameter differences. Regression verification passed 20 SevenNet/scatter checks and 25 existing SphereNet/CHGNet checks.

Download the [materials archive](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) from Baidu Netdisk with extraction code `6699`. Extract the downloaded archive to obtain `sevennet0_22may2024.zip` (Paddle weights and paired configuration) and `sevennet0_22may2024_verification.zip` (validation inputs, both prediction arrays, metrics and logs).

The normalized weight package has been tested through the unchanged registry, downloader, configuration resolver, weight loader and PotentialPredictor using a temporary loopback URL. The Baidu Netdisk link supports manual download; automatic model registration still requires a direct ZIP download URL from the maintainers. Use the local-checkpoint prediction command below until that URL is available. Earlier 9,390-structure reports are not results of this candidate.

### Training

Run commands from the repository root after following the [installation guide](../../../Install.md). Training with force losses requires `FLAGS_new_einsum=0`.

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet_mptrj.yaml
```

### Validation

The example YAML defines the training dataset. The commands below reuse that dataset configuration for the validation or test split, with separate cache paths, no shuffling and no dropped batches. Replace `path/to/sevennet_mptrj.pdparams` with a checkpoint trained using this YAML; the converted SevenNet-0 checkpoint has a different architecture.

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet_mptrj.yaml \
  Global.do_train=False Global.do_eval=True Global.do_test=False \
  Trainer.pretrained_model_path=path/to/sevennet_mptrj.pdparams \
  'Dataset.val=${Dataset.train}' \
  Dataset.train.dataset.__init_params__.path=./data/MPtrj_2022.9_full/val.json \
  Dataset.train.dataset.__init_params__.cache_path=./output/sevennet_mptrj_val_cache \
  Dataset.train.sampler.__init_params__.shuffle=False \
  Dataset.train.sampler.__init_params__.drop_last=False
```

### Testing

```bash
FLAGS_new_einsum=0 python -m interatomic_potentials.train \
  --config interatomic_potentials/configs/sevennet/sevennet_mptrj.yaml \
  Global.do_train=False Global.do_eval=False Global.do_test=True \
  Trainer.pretrained_model_path=path/to/sevennet_mptrj.pdparams \
  'Dataset.test=${Dataset.train}' \
  Dataset.train.dataset.__init_params__.path=./data/MPtrj_2022.9_full/test.json \
  Dataset.train.dataset.__init_params__.cache_path=./output/sevennet_mptrj_test_cache \
  Dataset.train.sampler.__init_params__.shuffle=False \
  Dataset.train.sampler.__init_params__.drop_last=False
```

### Prediction

Extract `sevennet0_22may2024.zip` in the repository root and use its paired configuration and checkpoint:

```bash
FLAGS_new_einsum=1 python -m interatomic_potentials.predict \
  --config_path sevennet0_22may2024/sevennet0_22may2024.yaml \
  --checkpoint_path sevennet0_22may2024/checkpoints/latest.pdparams \
  --input_format cif \
  --input_path interatomic_potentials/example_data/cifs/mp-18767-LiMnO2.cif
```

Native `predict` returns total energy in eV, forces in eV/Angstrom and compressive-positive stress in eV/Angstrom^3 ordered as xx, yy, zz, xy, yz, xz. Standard `forward` returns energy per atom and tensile-positive stress matrices in GPa. Keep `Predict.eval_with_no_grad=False`, since forces and stresses require input derivatives.

## Citation

See the [original citation instructions](https://github.com/MDIL-SNU/SevenNet#citation).
