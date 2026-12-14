# PolyConFM in PaddleMaterials

This Paddle-native implementation of [PolyConFM](https://arxiv.org/abs/2510.16023) supports three tasks on linear homopolymers. A masked repeat-unit encoder conditions local torsion and frame generation. Its representation also supports property regression and conditional generation of repeat-unit graphs.

The repository contains two model families:

- `PolyConFM` is a compact Paddle adaptation whose three task heads can be trained from scratch with the example configs.
- `PretrainedPolyConFMProperty`, `PretrainedPolyConFMDesign` and `PretrainedPolyConFMFeatures` reproduce the inference paths of the authors' released checkpoints in Paddle. The property and design models also expose the upstream training objectives.

![Network architecture and outputs for the three PolyConFM tasks](../../docs/polyconfm.svg)

For the property regression recipe, see the [property prediction guide](../../../property_prediction/configs/polyconfm/README.md).

## Tasks and checkpoints

| Task | Sampling inputs | Outputs |
| --- | --- | --- |
| Conformation | Repeat-unit seed geometry, torsion topology, whole-chain graph, repeat count, 768-dimensional P-SMILES feature | Generated local coordinates, per-unit rotations, assembled heavy-atom chain coordinates |
| Property | Whole-chain graph, P-SMILES feature and one or more repeat-unit conformations | One scalar for the configured property, in the training label's units |
| Design | Reference polymer encoding, condition vector and requested node count | Atom-type indices and symmetric bond-type matrix for a candidate repeat unit |

The compact native architecture uses a GIN-style chain graph encoder, radial distance-biased atom attention and a repeat-unit Transformer. Local conformations are generated in masked groups using torsional noise prediction. Frame denoising uses isotropic SO(3) heat-kernel noise, a tangent-space reverse bridge with a rotation-matrix loss. The design head uses categorical atom/bond diffusion with a conditional node/edge denoiser and classifier-free guidance. These operators and the example dimensions differ from the [reference implementation](https://github.com/FanmengWang/PolyConFM/tree/0f1c7d0), particularly its equivariant torsion network, SO(3) score model and GraphDiT decoder. Train these models with the compact configs below. Their checkpoints are not interchangeable with the released checkpoints.

The pretrained models use the published 512-dimensional repeat-unit encoder, 768-dimensional MAR encoder and, for design, the 1152-dimensional GraphDiT denoiser. They load converted Paddle packages strictly: missing, unexpected, misshaped or wrongly typed tensors are rejected.

## Upstream resources

The authors publish the [datasets](https://zenodo.org/records/17568899) and [original checkpoints](https://zenodo.org/records/17577742) separately. The latter include pretraining and downstream task weights in the original framework. The original atom [dictionary](https://github.com/FanmengWang/PolyConFM/blob/0f1c7d0329298d442596aafb6fa6a4c9273665c4/dict.txt) contains 26 element symbols and four special tokens. The upstream task loader adds `[MASK]` at runtime. This Paddle implementation uses atomic numbers for local geometry and reads the design decoder's atom classes from `active_atoms` in the dataset metadata.

## Convert released checkpoints

Conversion is an offline step because the source files are PyTorch checkpoints. The resulting archives follow the [model package contract](../../../docs/model_package.md) and are loaded by Paddle without PyTorch, PyG or Uni-Core.

```bash
python -m ppmat.models.polyconfm.convert_checkpoint \
  --source checkpoints/property_ckpt/ckpt_Egc/checkpoint.pt \
  --config property_prediction/configs/polyconfm/published_property.yaml \
  --property Egc \
  --output-dir converted

python -m ppmat.models.polyconfm.convert_checkpoint \
  --source checkpoints/design_ckpt/checkpoint.pt \
  --config structure_generation/configs/polyconfm/published_design.yaml \
  --output-dir converted

python -m ppmat.models.polyconfm.convert_checkpoint \
  --source checkpoints/pretrain_ckpt/checkpoint.pt \
  --config structure_generation/configs/polyconfm/pretrain_features.yaml \
  --output-dir converted
```

The property archives contain the released fold-1 head for one property. The design archive is specific to the published O2/N2/CO2 metadata and its 48-node, six-atom vocabulary. The pretraining archive exposes the shared encoder and rigid-frame conditioner for known conformations. It does not include the MAR decoder, equivariant torsion network, IPA score network or reverse conformation sampler, so it cannot generate a new chain conformation from the released pretraining checkpoint.

## Prepare data

From the repository root, set `PYTHONPATH=.` or install PaddleMaterials. [Published datasets](https://zenodo.org/records/17568899) are distributed in LMDB format. In an environment that can deserialize the original trusted PyG records, convert each split once. Only this offline conversion needs the Python classes used to pickle the graphs. Native training and generation read numeric NPZ files using NumPy and Paddle.

```bash
python ppmat/datasets/convert_polyconfm.py conformation datasets/pretrain_dataset/train.lmdb data/polyconfm/conformation/train
python ppmat/datasets/convert_polyconfm.py property datasets/property_dataset/dataset_Egc/dataset_Egc_fold_1/train.lmdb data/polyconfm/property/train
python ppmat/datasets/convert_polyconfm.py design datasets/design_dataset/train.lmdb data/polyconfm/design/train --metadata datasets/design_dataset/O2-N2-CO2.meta.json
```

Convert the upstream `valid.lmdb` split into the corresponding `val/` directory. A split manifest contains one NPZ path per line, relative to the manifest. Preserve the source folds. Use a separate regression checkpoint per property. The design config defaults to six atom classes; set this to the length of `active_atoms` in the metadata. For empirical marginal diffusion set `atom_prior` to the nonzero entries of `atom_type_dist` (in order), and `bond_prior` to the five entries of `bond_type_dist`. Both default to uniform.

Each record includes the sparse chain graph (`graph_x[N,2]`, `edge_index[2,E]`, `edge_attr[E,2]`), `psmi_rep[768]`, atomic numbers `atoms[A]` and `num_units`. Each repeat uses the same atom ordering. Property/design coordinates have shape `[R,A,3]` or `[C,R,A,3]`. The latter stores C conformations: training draws one per visit; evaluation averages per-polymer predictions (design averages reference embeddings). Regression labels are optional during inference. Design training additionally needs `design_atoms[M]`, `design_bonds[M,M]` and `condition[K]`; use the published order (sas, scs, O2, N2, CO2) for the combined gas dataset. For conformational training the converter also retains rotatable bonds, rotating atom masks, anchor indices and clean frame quaternions. All lengths and masks refer to heavy atoms.

## Train and transfer

```bash
python structure_generation/train.py -c structure_generation/configs/polyconfm/conformation.yaml
python property_prediction/train.py -c property_prediction/configs/polyconfm/property.yaml
python structure_generation/train.py -c structure_generation/configs/polyconfm/design.yaml
python property_prediction/train.py -c property_prediction/configs/polyconfm/published_property.yaml
python structure_generation/train.py -c structure_generation/configs/polyconfm/published_design.yaml
```

The conformation recipe trains the local and frame objectives jointly by default. Use `Model.__init_params__.conformation_phase=local` or `frame` to train each objective separately. For the second stage initialize the **whole conformation model** with `Trainer.pretrained_model_path=/path/to/first/checkpoints/best.pdparams`. To initialize a downstream model from the conformation encoder only, append `Model.__init_params__.encoder_checkpoint=/path/to/pretrained/checkpoints/best.pdparams` to the downstream training command. Use matching encoder dimensions. The shared trainer writes standard PaddleMaterials checkpoints.

The published property config trains the selected released head on standardized targets and returns predictions in the original units. The published design config reproduces the joint categorical diffusion objective, including condition dropout and the upstream atom-weight term. The design encoder is detached while the denoiser is optimized, matching the released training path.

## Generate and predict

For a new chain supply its precomputed P-SMILES vector in the same feature space as training. The seed builder uses RDKit for topology and a single initial **local** geometry. It does not need the target chain conformation.

```bash
python ppmat/datasets/prepare_polyconfm_chain.py --psmi '[*]CCOC[*]' --num-units 20 --psmi-rep feature.npy --output reference.npz
python -m ppmat.predictor.polyconfm --config structure_generation/configs/polyconfm/conformation.yaml --checkpoint conf.pdparams --input reference.npz --output geometry.npz
python -m ppmat.predictor.polyconfm --config property_prediction/configs/polyconfm/property.yaml --checkpoint property.pdparams --input reference.npz --geometry geometry.npz --output prediction.npz
python -m ppmat.predictor.polyconfm --config structure_generation/configs/polyconfm/design.yaml --checkpoint design.pdparams --input reference.npz --geometry geometry.npz --condition 2 1 40 2 100 --num-atoms 14 --metadata datasets/design_dataset/O2-N2-CO2.meta.json --output candidate.npz
```

The five numbers illustrate the input format. Use a target within the domain of your own training data. With metadata, the design CLI includes a decoded SMILES and a `valid_linear_repeat` flag in the candidate NPZ. Unsuccessful samples retain their raw graph for validity-rate evaluation. Sample with different `--seed` values for multiple candidates. Published gas-permeability evaluations use independent surrogate models; the candidate file contains generated structures, not measured properties.

The task-specific entry points use the same records and checkpoints:

```bash
python structure_generation/sample.py \
  --config_path converted/polyconfm_design_o2_n2_co2/polyconfm_design_o2_n2_co2.yaml \
  --checkpoint_path converted/polyconfm_design_o2_n2_co2/checkpoints/best.pdparams \
  --mode by_polymer \
  --input_path reference.npz \
  --output_path candidate.npz \
  --condition_values 2 1 40 2 100 \
  --num_atoms 14 \
  --metadata datasets/design_dataset/O2-N2-CO2.meta.json

python property_prediction/predict.py \
  --config_path converted/polyconfm_property_egc_fold1/polyconfm_property_egc_fold1.yaml \
  --checkpoint_path converted/polyconfm_property_egc_fold1/checkpoints/best.pdparams \
  --input_path reference.npz \
  --input_format npz \
  --output_path results
```

`--input_format npz` accepts one record or a directory and writes `result.csv`. For the published design package, pass `--metadata` explicitly when the configured relative `metadata_path` is not available from the working directory.

Run `python -m pytest -q test/test_polyconfm.py` for small CPU training and sampling tests.
