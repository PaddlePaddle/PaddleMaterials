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

The dataset is downloaded automatically if the configured data directory is
missing. The fixed partition is read from `graphene_split.json` in the
checkpoint package.

## Model

Nodes represent atoms and edges represent periodic atom pairs within the
cutoff radius. Distances are expanded with Gaussian radial bases; local-frame
spherical harmonics provide angular features for local-coordinate message
passing. The edge decoder predicts selected orbital entries of each
Hamiltonian block using masked mean-squared error:

$$
\\mathcal{L} =
\\frac{\\sum_{(i,j),k} M_{ij,k}(\\hat{H}_{ij,k}-H_{ij,k})^2}
{\\sum_{(i,j),k} M_{ij,k}}.
$$

## Results

| Model | Dataset | Test MSE | Config | Checkpoint |
| --- | --- | --- | --- | --- |
| DeepH | Graphene | 0.01068 | [deeph_graphene](deeph_graphene.yaml) | [checkpoint](https://paddle-org.bj.bcebos.com/paddlematerials/datasets/Hamiltonian/graphene.zip) |

## Training

Run from the repository root after [installing PaddleMaterials](../../../README.md):

```bash
python electronic_structure/train.py \\
  -c electronic_structure/configs/deeph/deeph_graphene.yaml
```

## Evaluation

Download and extract the checkpoint package, then run:

```bash
python electronic_structure/train.py \\
  -c electronic_structure/configs/deeph/deeph_graphene.yaml \\
  Global.do_train=False Global.do_eval=False Global.do_test=True \\
  Trainer.pretrained_model_path=deeph_graphene/checkpoints/best.pdparams
```

For CINN evaluation, add `Execution.backend=cinn` to the evaluation command.

For Hamiltonian export and OpenMX inference, see
[the inference example](../../../ppmatSim/configs/deeph/README.md).
A single-structure tutorial is available on
[AI Studio](https://aistudio.baidu.com/projectdetail/10658921).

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
