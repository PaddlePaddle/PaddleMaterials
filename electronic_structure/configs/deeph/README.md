# DeepH

[Deep-learning density functional theory Hamiltonian for efficient ab initio electronic-structure calculation](https://www.nature.com/articles/s43588-022-00265-6)

## Abstract

DeepH learns density functional theory (DFT) Hamiltonian matrix elements from
crystal structures. Local atomic environments are represented as periodic
graphs. Message passing and local-coordinate angular features allow the model
to predict Hamiltonian blocks for downstream electronic-structure calculations.

![DeepH crystal graph and message passing](../../docs/deeph_fig2.png)

Figure source: [Nature Computational Science, Fig. 2](https://www.nature.com/articles/s43588-022-00265-6/figures/2).

## Datasets

The Graphene benchmark contains 450 carbon structures with the
`C6.0-s2p2d1` basis (13 orbitals per atom). Each sample provides lattice
vectors, atomic positions, species, orbital metadata, local rotations, and
Hamiltonian matrix blocks.

| Dataset | Training | Validation | Test | Download |
| --- | --- | --- | --- | --- |
| Graphene | 270 | 90 | 90 | [Dataset](https://git.aistudio.baidu.com/api/v1/repos/beluga/DeepH-PaddleMaterials/media/packages%2Fdeeph_graphene_dataset.zip) |

Download and extract the dataset to `data/deeph` before training:

```bash
mkdir -p data/deeph
unzip deeph_graphene_dataset.zip -d data/deeph
```

The archive provides `graphene/processed` and `graphene/graphene_split.json`.
The fixed partition is read from the dataset, independently of the checkpoint.

## Model

Nodes represent atoms and edges represent periodic atom pairs within the
cutoff radius. Distances are expanded with Gaussian radial bases; local-frame
spherical harmonics provide angular features for local-coordinate message
passing. The edge decoder predicts selected orbital entries of each
Hamiltonian block using masked mean-squared error:

$$
\mathcal{L} =
\frac{\sum_{(i,j),k} M_{ij,k}(\hat{H}_{ij,k}-H_{ij,k})^2}
{\sum_{(i,j),k} M_{ij,k}}.
$$

## Results

<table>
    <thead>
        <tr>
            <th>Model Name</th><th>Dataset</th><th>Property</th>
            <th>MSE (Test dataset)</th><th>Config</th><th>Checkpoint</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>deeph_graphene</td><td>Graphene</td><td>Hamiltonian</td>
            <td>0.01068</td>
            <td><a href="deeph_graphene.yaml">deeph_graphene</a></td>
            <td><a href="https://paddle-org.bj.bcebos.com/paddlematerials/datasets/Hamiltonian/graphene.zip">checkpoint</a></td>
        </tr>
    </tbody>
</table>

### Training

```bash
python electronic_structure/train.py -c electronic_structure/configs/deeph/deeph_graphene.yaml
```

### Validation

```bash
python electronic_structure/train.py -c electronic_structure/configs/deeph/deeph_graphene.yaml Global.do_train=False Global.do_eval=True Global.do_test=False Trainer.pretrained_model_path=deeph_graphene/checkpoints/best.pdparams
```

### Testing

```bash
python electronic_structure/train.py -c electronic_structure/configs/deeph/deeph_graphene.yaml Global.do_train=False Global.do_eval=False Global.do_test=True Trainer.pretrained_model_path=deeph_graphene/checkpoints/best.pdparams
```

Add `Execution.backend=static` or `Execution.backend=cinn` for static or CINN evaluation.

### Prediction

```bash
# Registered model: automatically downloads the checkpoint package.
python electronic_structure/predict_hamiltonian.py --model_name deeph_graphene --input_path electronic_structure/example_data/graphene.cif --input_format cif --orbital_counts 13,13 --output_path rh_pred.npz

# Custom checkpoint with processed geometry and DFT local frames.
python electronic_structure/predict_hamiltonian.py --config_path electronic_structure/configs/deeph/deeph_graphene.yaml --checkpoint_path deeph_graphene/checkpoints/best.pdparams --input_path data/deeph/graphene/processed/1000 --input_format processed --output_path rh_pred.npz
```

CIF prediction builds periodic radius edges and local frames from geometry.
The example uses the checkpoint's carbon `C6.0-s2p2d1` basis (13 orbitals per atom).
Processed inputs read basis information from `orbital_types.dat` and retain
the supplied local frames; `rh.npz` labels are not required.
OpenMX integration is described in [the simulation guide](../../../ppmatSim/README.md#3-hamiltonian-prediction-with-openmx-and-deeph).

## Citation

```bibtex
@article{li2022deeph,
  title={Deep-learning density functional theory Hamiltonian for efficient ab initio electronic-structure calculation},
  author={Li, He and Wang, Zun and Zou, Nianlong and Ye, Meng and Xu, Runzhang and Gong, Xiaoxun and Duan, Wenhui and Xu, Yong},
  journal={Nature Computational Science},
  volume={2},
  number={6},
  pages={367--377},
  year={2022},
  publisher={Nature Publishing Group}
}
```
