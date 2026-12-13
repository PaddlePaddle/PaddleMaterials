# GE-GNN

[Thermodynamics-consistent graph neural networks](https://doi.org/10.1039/D4SC04554H)

## Model

![GE-GNN architecture](../../docs/gegnn.png)

Figure 1 from Jan G. Rittig and Alexander Mitsos, [arXiv:2407.18372v1](https://arxiv.org/html/2407.18372v1#S2.F1), reproduced without modification under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Dataset

binaryGamma contains 280,000 composition records for binary mixtures of 700 solvents. Each row identifies the two solvents, the mole fraction of the first solvent, and the two log activity coefficients.

- [Mixture CSV](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/output_binary_with_inf_all.csv)
- [Solvent list](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/solvent_list.csv)

The default composition split (fold 0, seed 2021) contains 224,000 training rows and 56,000 validation rows.

## Results

| Model Name | Dataset | Property | MAE (Val) | Config | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| gegnn_binary_activity (3 edge features) | binaryGamma | ln(gamma1), ln(gamma2) | Unavailable (trained on the full dataset) | [config](gegnn_binary_activity.yaml), `Model.__init_params__.edge_in_feats=3` | [checkpoint](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/property_prediction/ge-gnn/gegnn_binary_activity.zip) |

The one-edge-feature checkpoints gave a mean MAE of 0.024247 when reevaluated on the five composition folds. The downloadable checkpoint uses three edge features and was trained on the full dataset.

## Training

The first run downloads binaryGamma and prepares the composition split (fold 0). Other folds can be prepared with the [split script](../../../ppmat/datasets/split_binary_activity_data.py).

```bash
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity.yaml
```

## Validation

Replace `YOUR_TRAINING_RUN` with the run directory created under `output/`.

```bash
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity.yaml Global.do_train=False Global.do_eval=True Global.do_test=False Trainer.pretrained_model_path=output/YOUR_TRAINING_RUN/checkpoints
```

## Prediction

The [example CSV](../../example_data/binary_mixtures.csv) contains `smiles1`, `smiles2` and `x1`. The default output file is `results/result.csv`, with prediction columns `ln_gamma1` and `ln_gamma2`.

```bash
python property_prediction/predict.py --config_path=property_prediction/configs/gegnn/gegnn_binary_activity.yaml --checkpoint_path=output/YOUR_TRAINING_RUN/checkpoints/best.pdparams --input_format=mixture_csv --input_path=property_prediction/example_data/binary_mixtures.csv
```

For the published archive, use the repository configuration and set three edge features:

```bash
python property_prediction/predict.py --config_path=property_prediction/configs/gegnn/gegnn_binary_activity.yaml --checkpoint_path=https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/property_prediction/ge-gnn/gegnn_binary_activity.zip --input_format=mixture_csv --input_path=property_prediction/example_data/binary_mixtures.csv Model.__init_params__.edge_in_feats=3
```

## Citation

```bibtex
@article{rittig2024thermodynamics,
  title={Thermodynamics-consistent graph neural networks},
  author={Rittig, Jan G. and Mitsos, Alexander},
  journal={Chemical Science},
  volume={15},
  pages={18504--18512},
  year={2024},
  doi={10.1039/D4SC04554H}
}
```
