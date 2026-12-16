# GE-GNN

[Thermodynamics-consistent graph neural networks](https://doi.org/10.1039/D4SC04554H)

## Abstract

GE-GNN predicts the activity coefficients of both components in a binary mixture. A shared graph neural network encodes each molecule. A second graph represents hydrogen-bond interactions between the components. The model combines these features with the mole fractions to estimate the excess Gibbs energy. Differentiating this energy with respect to composition gives the two log activity coefficients and enforces the Gibbs-Duhem relation.

![GE-GNN architecture](../../docs/gegnn.png)

## Datasets

binaryGamma contains 280,000 records covering 700 solvents. The [mixture data](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/output_binary_with_inf_all.csv) include the two solvent IDs, the mole fraction of the first solvent and both log activity coefficients. The IDs refer to the [solvent list](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/solvent_list.csv).

| Dataset | Train | Val | Properties |
| --- | ---: | ---: | --- |
| binaryGamma (composition split, fold 0) | 224,000 | 56,000 | ln(gamma1), ln(gamma2) |
| binaryGamma (full dataset) | 280,000 | None | ln(gamma1), ln(gamma2) |

The [supplementary CSV](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/thermodynamic_data_of_binary_mixtures/output_binary_with_inf_all_extra.csv) contains 105 solvent pairs. Testing excludes the 22 pairs present in binaryGamma in either order, leaving 913 compositions of 83 pairs.

## Results

<table>
    <thead>
        <tr>
            <th>Model Name</th>
            <th>Dataset</th>
            <th>Property</th>
            <th>MAE (Test)</th>
            <th>GPUs</th>
            <th>Training time</th>
            <th>Config</th>
            <th>Checkpoint | Log</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>gegnn_binary_activity_1edge</td>
            <td>binaryGamma (fold 0)</td>
            <td>ln(gamma1), ln(gamma2)</td>
            <td>0.054057</td>
            <td>-</td>
            <td>-</td>
            <td><a href="gegnn_binary_activity.yaml">config</a></td>
            <td><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/property_prediction/ge-gnn/gegnn_binary_activity_1edge.zip">checkpoint | log</a></td>
        </tr>
        <tr>
            <td>gegnn_binary_activity_3edge</td>
            <td>binaryGamma (full dataset)</td>
            <td>ln(gamma1), ln(gamma2)</td>
            <td>0.047731</td>
            <td>-</td>
            <td>-</td>
            <td><a href="gegnn_binary_activity_3edge.yaml">config</a></td>
            <td><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/property_prediction/ge-gnn/gegnn_binary_activity_3edge.zip">checkpoint | log</a></td>
        </tr>
    </tbody>
</table>

### Training

The first command prepares fold 0 with seed 2021. The second uses all 280,000 rows.

```bash
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity.yaml
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity_3edge.yaml
```

### Validation

```bash
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity.yaml Global.do_eval=True Global.do_train=False Global.do_test=False Trainer.pretrained_model_path='path/to/best.pdparams'
```

### Testing

```bash
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity.yaml Global.do_test=True Global.do_train=False Global.do_eval=False Trainer.pretrained_model_path='path/to/fold_0/best.pdparams'
python property_prediction/train.py -c property_prediction/configs/gegnn/gegnn_binary_activity_3edge.yaml Global.do_test=True Global.do_train=False Global.do_eval=False Trainer.pretrained_model_path='path/to/3edge/best.pdparams'
```

### Prediction

The [example CSV](../../example_data/binary_mixtures.csv) contains `smiles1`, `smiles2` and `x1`. Predictions are saved to `results/result.csv` as `ln_gamma1` and `ln_gamma2`.

```bash
# Published checkpoints
python property_prediction/predict.py --model_name=gegnn_binary_activity_1edge --input_format=mixture_csv --input_path=property_prediction/example_data/binary_mixtures.csv
python property_prediction/predict.py --model_name=gegnn_binary_activity_3edge --input_format=mixture_csv --input_path=property_prediction/example_data/binary_mixtures.csv

# Local checkpoint from a composition split
python property_prediction/predict.py --config_path=property_prediction/configs/gegnn/gegnn_binary_activity.yaml --checkpoint_path='path/to/best.pdparams' --input_format=mixture_csv --input_path=property_prediction/example_data/binary_mixtures.csv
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

Architecture image: [Rittig and Mitsos, Figure 1](https://arxiv.org/html/2407.18372v1#S2.F1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
