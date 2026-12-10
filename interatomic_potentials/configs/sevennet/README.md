# SevenNet

[Original implementation](https://github.com/MDIL-SNU/SevenNet)

## Abstract

SevenNet is an equivariant graph neural network for interatomic potentials. Atomic species and periodic neighborhoods are used to predict total energy. Forces and stresses are obtained by differentiating the energy with respect to atomic coordinates and strain. This implementation supports the standard PaddleMaterials training and prediction interfaces.

## Datasets

### MPF

[MPF.2021.2.8](https://figshare.com/articles/dataset/MPF_2021_2_8/19470599) contains 187,687 structures from 62,783 materials and covers 89 elements. Each structure includes energy, force and stress labels. A material-grouped partition with seed 1 is used for the conversion check:

| Split | Size |
| --- | ---: |
| Train | 168,909 |
| Val | 9,388 |
| Test | 9,390 |
| **Total** | **187,687** |

The reported results use 256 structures from the validation partition, covering 86 elements. Two additional large-force structures are evaluated separately. Cartesian orientations are preserved. Raw VASP stress labels are converted once from kbar to tensile-positive GPa by multiplying by -0.1. This reconstructed partition differs from the authors' original split and may overlap the checkpoint's pretraining data; the reported MAE is a migration check rather than an independent paper benchmark.

### MPtrj

The [MPtrj dataset](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842) provides crystal structures with energy, force and stress labels. Download the [PaddleMaterials archive](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip) and extract it under `data/MPtrj_2022.9_full/` to obtain `train.json`, `val.json` and `test.json`.

The example training configuration uses the existing `MPTrjDataset` structure and graph caches. Labels follow the standard interface: energy per atom in eV/atom, force in eV/Angstrom and tensile-positive stress in GPa. MPtrj is used for the example training workflow; the results below are evaluated on MPF.

## Model

SevenNet represents periodic structures as graphs of atoms and their neighbors within a cutoff radius. Equivariant message-passing layers update atomic features, and the readout sums atomic contributions to obtain total energy. Energy derivatives provide forces and stresses.

The model reuses the repository's e3nn layers, scatter operations, loss functions and `FindPointsInSpheres` graph construction. Training and inference use `BaseTrainer` and `PotentialPredictor`. Public e3nn modules are unchanged.

The converted **SevenNet-0 (22May2024)** checkpoint has 842,623 parameters, five interaction blocks, `lmax=2` and a 5 Angstrom cutoff. Its paired configuration is included in the weight archive. The separate [MPtrj training example](./sevennet_mptrj.yaml) uses 32 channels, three interaction blocks, `lmax=1` and a 4.5 Angstrom cutoff; it must not be used to load the converted checkpoint.

## Results

| Model Name | Dataset | Property | MAE | GPUs | Training time | Config | Checkpoint / Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sevennet0_22may2024 | MPF, 256 validation structures | Energy (eV/atom) | 0.009667383 | 1 | Pretrained weight conversion | [config](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) | [checkpoint / log](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) |
| sevennet0_22may2024 | MPF, 256 validation structures | Force (eV/Angstrom) | 0.037297740 | 1 | Pretrained weight conversion | [config](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) | [checkpoint / log](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) |
| sevennet0_22may2024 | MPF, 256 validation structures | Stress (GPa) | 0.25384761 | 1 | Pretrained weight conversion | [config](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) | [checkpoint / log](https://pan.baidu.com/s/1m6W3oWy7fFgF_Jhb5gIF8Q?pwd=6699) |

> **Note:** Converted-weight results on 256 MPF validation structures; stress MAE uses six independent components. Two additional large-force cases contain two force components exceeding 1e-4 eV/Angstrom; details are in the verification archive.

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
