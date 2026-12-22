# UMA

[UMA: A Family of Universal Models for Atoms](https://github.com/facebookresearch/fairchem/tree/main/src/fairchem/core/models/uma)

## Abstract

UMA is a family of equivariant interatomic potentials. This implementation
supports single-task eSCN energy and force prediction in PaddleMaterials.

![UMA architecture from the original paper](../../docs/uma.png)

Original UMA framework ([paper, Figure 2](https://arxiv.org/html/2506.23971v1#S2.F2)).

## Datasets

[OMat24](https://huggingface.co/datasets/facebook/OMAT24) contains inorganic
crystal structures from perturbed geometries, molecular dynamics and structural
relaxations. `OMat24Dataset` supports all 11 AIMD/rattled subsets, the
Alexandria-derived `sAlex` fine-tuning data, and the `1M` release (251210).
Configurations are provided for every subset listed below. Reported results
use OMat24 `rattled-500` and OC20 S2EF. Counts refer to records in the released
archives.

| Dataset / subset | Train | Validation | Test |
| :-- | --: | --: | --: |
| OC20 `train_200K` / `val_id` | 200,000 | 25,000 | — |
| [`aimd-from-PBE-1000-npt`](uma_omat24_aimd_from_pbe_1000_npt.yaml) | 21,269,486 | 212,737 | — |
| [`aimd-from-PBE-1000-nvt`](uma_omat24_aimd_from_pbe_1000_nvt.yaml) | 20,256,650 | 205,165 | — |
| [`aimd-from-PBE-3000-npt`](uma_omat24_aimd_from_pbe_3000_npt.yaml) | 6,076,290 | 62,130 | — |
| [`aimd-from-PBE-3000-nvt`](uma_omat24_aimd_from_pbe_3000_nvt.yaml) | 7,839,846 | 79,977 | — |
| [`rattled-1000-subsampled`](uma_omat24_rattled_1000_subsampled.yaml) | 3,879,741 | 39,785 | — |
| [`rattled-1000`](uma_omat24_rattled_1000.yaml) | 11,388,510 | 117,004 | — |
| [`rattled-300-subsampled`](uma_omat24_rattled_300_subsampled.yaml) | 3,464,007 | 35,579 | — |
| [`rattled-300`](uma_omat24_rattled_300.yaml) | 6,319,139 | 65,235 | — |
| [`rattled-500-subsampled`](uma_omat24_rattled_500_subsampled.yaml) | 3,975,416 | 41,021 | — |
| [`rattled-500`](uma_omat24_r500.yaml) | 6,922,197 | 71,522 | — |
| [`rattled-relax`](uma_omat24_rattled_relax.yaml) | 9,433,303 | 95,206 | — |
| [`sAlex`](uma_omat24_salex.yaml) | 10,447,765 | 553,218 | — |
| [`1M`](uma_omat24_1m.yaml) (251210) | 1,009,850 | 107,732 | 53,727 |

Data are stored as ASE-LMDB shards with atomic numbers, Cartesian positions,
lattice vectors and periodic boundary conditions. This implementation reads
total energies in eV and atomic forces in eV/Å.

Set `subset`, `split` and `path` under `Dataset.<split>.dataset.__init_params__`;
`path: null` downloads the selected archive and verifies its MD5. Train and
validation archives are mirrored under
`https://paddle-org.bj.bcebos.com/paddlematerials/datasets/OMat24/<subset>/<split>.tar.gz`.
The `1M` archive is
[omat24_1M_251210.tar.gz](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/OMat24/1M/omat24_1M_251210.tar.gz)
and contains train/val/test directories. Local split directories load all nested
ASE-LMDB shards. The OMat24 configurations evaluate on `val`; the `1M`
configuration also evaluates on `test`.

## Models

eSCN combines radial distance features with equivariant SO(2) message passing.
Separate scalar and L=1 heads predict energies and forces.

## Results

<table>
    <thead>
        <tr>
            <th nowrap="nowrap">Model Name</th>
            <th nowrap="nowrap">Dataset</th>
            <th nowrap="nowrap">Epochs</th>
            <th nowrap="nowrap">Energy MAE (eV/atom)</th>
            <th nowrap="nowrap">Force vector L2 (eV/Å)</th>
            <th nowrap="nowrap">GPUs</th>
            <th nowrap="nowrap">Training time</th>
            <th nowrap="nowrap">Config</th>
            <th nowrap="nowrap">Checkpoint | Log</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td nowrap="nowrap">uma_oc20_200k_s2ef</td>
            <td nowrap="nowrap">OC20 <code>train_200K</code> / <code>val_id</code></td>
            <td nowrap="nowrap">3</td>
            <td nowrap="nowrap">0.008893</td>
            <td nowrap="nowrap">0.100804</td>
            <td nowrap="nowrap">8 × RTX 3090</td>
            <td nowrap="nowrap">2 h 56 min</td>
            <td nowrap="nowrap"><a href="uma_oc20_200k_s2ef.yaml">uma_oc20_200k_s2ef</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/uma/uma_oc20_200k_s2ef.zip">checkpoint | log</a></td>
        </tr>
        <tr>
            <td nowrap="nowrap">uma_omat24_r500</td>
            <td nowrap="nowrap">OMat24 <code>rattled-500</code></td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">0.015218</td>
            <td nowrap="nowrap">0.179509</td>
            <td nowrap="nowrap">8 × RTX 3090</td>
            <td nowrap="nowrap">5 h 15 min</td>
            <td nowrap="nowrap"><a href="uma_omat24_r500.yaml">uma_omat24_r500</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/uma/uma_omat24_r500.zip">checkpoint | log</a></td>
        </tr>
    </tbody>
</table>

Energy MAE is the mean absolute error in energy per atom. Force vector L2
averages per-atom Euclidean errors within each structure, then across structures.

## Training

Run from the repository root and set the dataset paths in the configuration as
needed.

```bash
python -m paddle.distributed.launch --gpus=0,1,2,3,4,5,6,7 \
  interatomic_potentials/train.py \
  -c interatomic_potentials/configs/uma/uma_omat24_r500.yaml \
  Trainer.max_epochs=1 Trainer.eval_freq=1
```

```bash
python -m paddle.distributed.launch --gpus=0,1,2,3,4,5,6,7 \
  interatomic_potentials/train.py \
  -c interatomic_potentials/configs/uma/uma_oc20_200k_s2ef.yaml \
  Trainer.max_epochs=3 Global.do_test=False
```

## Evaluation

Evaluate the validation split with a trained checkpoint:

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/uma/uma_omat24_r500.yaml \
  Global.do_train=False Global.do_eval=True Global.do_test=False \
  Trainer.pretrained_model_path="path/to/epoch_1.pdparams"
```

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/uma/uma_oc20_200k_s2ef.yaml \
  Global.do_train=False Global.do_eval=True Global.do_test=False \
  Trainer.pretrained_model_path="path/to/epoch_3.pdparams"
```

## Prediction

Use a registered model package:

```bash
python interatomic_potentials/predict.py \
  --model_name=uma_omat24_r500 \
  --input_format=cif \
  --input_path=interatomic_potentials/example_data/cifs/
```

Use a custom configuration and checkpoint:

```bash
python interatomic_potentials/predict.py \
  --config_path=interatomic_potentials/configs/uma/uma_omat24_r500.yaml \
  --checkpoint_path="path/to/epoch_1.pdparams" \
  --input_format=cif \
  --input_path=interatomic_potentials/example_data/cifs/
```

Predicted energies and atomic forces are saved to `results/result.csv`.

## Citation

```bibtex
@misc{fairchem_uma,
  title = {UMA: A Family of Universal Models for Atoms},
  author = {FAIR Chemistry Team},
  howpublished = {\url{https://github.com/facebookresearch/fairchem}},
  year = {2025}
}
```
