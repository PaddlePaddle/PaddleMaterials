# UMA

[UMA: A Family of Universal Models for Atoms](https://github.com/facebookresearch/fairchem/tree/main/src/fairchem/core/models/uma)

## Abstract

UMA is a family of equivariant interatomic potentials. This implementation
supports single-task eSCN energy and force prediction in PaddleMaterials.

![UMA architecture from the original paper](../../docs/uma.png)

Original UMA framework ([paper, Figure 2](https://arxiv.org/html/2506.23971v1#S2.F2)).

## Datasets

Configurations are provided for OMat24 `rattled-500` and OC20 S2EF, with total
energies in eV and atomic forces in eV/Å. Missing local data are downloaded
automatically. OMat24 uses its validation split for evaluation. To select an
AIMD/rattled subset, `sAlex`, or `1M`, set `subset` and the matching `path` in
both splits; `path: null` enables automatic download. A local split directory
loads all nested ASE-LMDB shards. The `1M` release also provides a test split.

| Dataset | Train structures | Validation structures |
| :-- | --: | --: |
| OC20 `train_200K` / `val_id` | 200,000 | 25,000 |
| OMat24 `rattled-500` | 6,922,197 | 71,522 |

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
            <td nowrap="nowrap">UMA</td>
            <td nowrap="nowrap">OC20 <code>train_200K</code> / <code>val_id</code></td>
            <td nowrap="nowrap">3</td>
            <td nowrap="nowrap">0.008893</td>
            <td nowrap="nowrap">0.100804</td>
            <td nowrap="nowrap">8 × RTX 3090</td>
            <td nowrap="nowrap">2 h 56 min</td>
            <td nowrap="nowrap"><a href="uma_oc20_200k_s2ef.yaml">uma_oc20_200k_s2ef</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/uma_oc20_200k_s2ef.zip">checkpoint | log</a></td>
        </tr>
        <tr>
            <td nowrap="nowrap">UMA</td>
            <td nowrap="nowrap">OMat24 <code>rattled-500</code></td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap">0.015218</td>
            <td nowrap="nowrap">0.179509</td>
            <td nowrap="nowrap">8 × RTX 3090</td>
            <td nowrap="nowrap">5 h 15 min</td>
            <td nowrap="nowrap"><a href="uma_omat24_r500_s2ef.yaml">uma_omat24_r500_s2ef</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/uma_omat24_r500_s2ef.zip">checkpoint | log</a></td>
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
  -c interatomic_potentials/configs/uma/uma_omat24_r500_s2ef.yaml \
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
  -c interatomic_potentials/configs/uma/uma_omat24_r500_s2ef.yaml \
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
  --model_name=uma_omat24_r500_s2ef \
  --input_format=cif \
  --input_path=interatomic_potentials/example_data/cifs/
```

Use a custom configuration and checkpoint:

```bash
python interatomic_potentials/predict.py \
  --config_path=interatomic_potentials/configs/uma/uma_omat24_r500_s2ef.yaml \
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
