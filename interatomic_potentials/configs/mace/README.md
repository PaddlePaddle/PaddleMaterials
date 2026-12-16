# MACE-MP-0 medium

[MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://arxiv.org/abs/2206.07697)

## Abstract

MACE is an equivariant message passing neural network for interatomic
potentials. Each layer builds many-body messages from atomic cluster expansion
and couples them with two-body distances and spherical harmonics, so a small
number of layers already captures long-range angular information. The medium
MACE-MP-0 model predicts the energy, atomic forces and stress of a crystal
structure; forces and stress are obtained from the gradient of the energy with
respect to positions and strain.

## Datasets:

The Materials Project Trajectory dataset, MPtrj 2022.9, contains 1,580,395
structures from 145,923 compounds calculated at the GGA/GGA+U level. Splits
follow the mp-id partition used by CHGNet.

| Dataset | Train | Val | Test | Properties |
| :---: | :---: | :---: | :---: | :---: |
| [MPtrj_2022.9_full](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mptrj/MPtrj_2022.9_full.zip) | 116,738 | 14,592 | 14,593 | Energy, Force, Stress |

The split counts above are compounds. The original release is available
[here](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842).
Evaluation uses a 754-frame validation subset and a 326-frame test subset.

## Model

Atomic numbers are embedded as node features. Pair distances and angles are
encoded with radial basis functions and spherical harmonics. Interaction blocks
aggregate many-body messages, and the readout predicts atomic energies. Total
energy is the sum of atomic contributions. Forces and stress are derived from
energy gradients with respect to positions and strain.

The graph is built with a 6.0 Å cutoff; the energy label is
`uncorrected_total_energy / natoms`, the force label is taken from MPtrj, and
the stress label is `-0.1 * stress_kBar`.

## Results

<table>
    <head>
        <tr>
            <th nowrap="nowrap">Model Name</th>
            <th nowrap="nowrap">Dataset</th>
            <th nowrap="nowrap">Energy MAE(meV/atom)</th>
            <th nowrap="nowrap">Force MAE(meV/Å)</th>
            <th nowrap="nowrap">Stress MAE(GPa)</th>
            <th nowrap="nowrap">GPUs</th>
            <th nowrap="nowrap">Config</th>
            <th nowrap="nowrap">Checkpoint | Log</th>
        </tr>
    </head>
    <body>
        <tr>
            <td nowrap="nowrap">mace_mp0_medium</td>
            <td nowrap="nowrap">MPtrj_2022.9_full</td>
            <td nowrap="nowrap">16.834 / 14.170</td>
            <td nowrap="nowrap">38.876 / 92.282</td>
            <td nowrap="nowrap">0.3123 / 0.3124</td>
            <td nowrap="nowrap">1</td>
            <td nowrap="nowrap"><a href="mace_mp0_medium_finetune.yaml">mace_mp0_medium_finetune</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip">checkpoint | log</a></td>
        </tr>
        <tr>
            <td nowrap="nowrap">mace_mp0_medium_converted</td>
            <td nowrap="nowrap">MPtrj_2022.9_full</td>
            <td nowrap="nowrap">17.026 / 13.635</td>
            <td nowrap="nowrap">41.830 / 91.800</td>
            <td nowrap="nowrap">0.3106 / 0.3119</td>
            <td nowrap="nowrap">-</td>
            <td nowrap="nowrap"><a href="mace_mp0_medium_finetune.yaml">mace_mp0_medium_finetune</a></td>
            <td nowrap="nowrap"><a href="https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip">checkpoint</a> (<code>mace_mp0_medium_converted/</code>, see <a href="#prepare-weights">Prepare weights</a>)</td>
        </tr>
    </body>
</table>

The package holds two directories. `mace_mp0_medium/` is trained for three
epochs from the converted weights and is what the inference command loads.
`mace_mp0_medium_converted/` is the converted starting point itself, before any
PaddleMaterials training step, and is what fine-tuning loads. Both contain the
same `mace_mp0_medium.yaml` and a `best.pdparams`.
Reproduction details are summarized in the
[PR discussion](https://github.com/PaddlePaddle/PaddleMaterials/pull/260).

## Prepare weights

Fine-tuning starts from the official MACE-MP-0 medium weights, which were
trained on MPtrj. The Paddle conversion is published in the package above as
`mace_mp0_medium_converted/checkpoints/best.pdparams`, so unpack it and use that
file directly:

```bash
curl -LO https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip
unzip mace_mp0_medium.zip   # mace_mp0_medium/ and mace_mp0_medium_converted/
```

Unpacking is also what the training commands below expect: the archive holds two
`best.pdparams` files and `pretrained_weight_name` matches file names only, so a
weight inside it cannot be picked unambiguously from the archive URL.

To rebuild the converted checkpoint from the upstream release asset instead:

```bash
# PyTorch/MACE are needed for the conversion only.
pip install torch mace-torch==0.3.17
mkdir -p ./weights
curl -LO https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model
python interatomic_potentials/convert_mace_weights.py \
  --config interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml \
  --input 2023-12-03-mace-128-L1_epoch-199.model \
  --output ./weights/mace_mp0_medium_converted.pdparams
```

The Paddle model keeps the MACE parameter names, so every tensor the model uses
is copied one to one and the official float64 weights are cast to float32. Run
the command in the environment where PaddleMaterials is installed: the model is
built from the configuration and the result is loaded back into it, so the saved
file is known to match. The command prints `Converted 59 tensors` and lists the
20 official tensors the model derives from the configuration instead
(`interactions.<i>.avg_num_neighbors`, the cutoff radius, the empty e3nn biases
and the w3j buffers). Those 20 entries are what the published file carries on
top of the 59 converted tensors.

### Training

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml \
  "Trainer.pretrained_model_path=mace_mp0_medium_converted/checkpoints/best.pdparams"
```

`pretrained_model_path` is empty in the configuration, so the checkpoint has to
be passed on the command line, either as an absolute path or relative to the
working directory; without it the model starts from random weights. Pass
`./weights/mace_mp0_medium_converted.pdparams` instead if you rebuilt the file
with the conversion script.
When the weights are loaded the log shows
`Finish loading pretrained model from: mace_mp0_medium_converted/checkpoints/best.pdparams`
and no `missing keys` warning. A wrong path stops before training with
`FileNotFoundError: Pretrained model path ... does not exists.`, which names the
file that "Prepare weights" produces.

### Validation

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml \
  Global.do_train=False Global.do_eval=True \
  "Trainer.pretrained_model_path=mace_mp0_medium_converted/checkpoints/best.pdparams"
```

Forces and stress are gradients of the energy, so evaluation keeps the autograd
graph; lower `Dataset.val.sampler.__init_params__.batch_size` on a GPU without
enough memory for the configured batch size.

### Testing

```bash
python interatomic_potentials/train.py \
  -c interatomic_potentials/configs/mace/mace_mp0_medium_finetune.yaml \
  Global.do_train=False Global.do_test=True \
  "Trainer.pretrained_model_path=mace_mp0_medium_converted/checkpoints/best.pdparams"
```

### Prediction

```bash
# Mode 1: download the registered model package automatically
python interatomic_potentials/predict.py \
  --model_name=mace_mp0_medium --device=cpu \
  --input_format=cif --input_path=./interatomic_potentials/example_data/cifs/

# Mode 2: use a local configuration file and checkpoint
curl -LO https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/interatomic_potentials/mace/mace_mp0_medium.zip
unzip mace_mp0_medium.zip
python interatomic_potentials/predict.py \
  --config_path=mace_mp0_medium/mace_mp0_medium.yaml \
  --checkpoint_path=mace_mp0_medium/checkpoints/best.pdparams \
  --device=cpu --input_format=cif \
  --input_path=./interatomic_potentials/example_data/cifs/
```

`mace_mp0_medium` is registered in `MODEL_REGISTRY`, so mode 1 downloads
`mace_mp0_medium.zip` to `~/.paddlemat/weights/` and loads
`mace_mp0_medium/mace_mp0_medium.yaml` plus the `*.pdparams` under
`mace_mp0_medium/checkpoints/` (`best.pdparams` is preferred). Pass
`--weights_name=latest.pdparams` to pick another weight file inside the package.
Loading reports four redundant buffers (`bessel_fn.r_max`, `bessel_fn.prefactor`,
`cutoff_fn.p`, `cutoff_fn.r_max`); they are constants derived from the cutoff and
are ignored on purpose. On the LiMnO2 example the command prints about
`-6.61 eV/atom` and writes `result.csv` with energy, forces and stress. The same
archive also contains `mace_mp0_medium_converted/`; that directory is the
fine-tuning starting point, so inference uses `mace_mp0_medium/`.

## Citation

```bibtex
@inproceedings{batatia2022mace,
  title={MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Batatia, Ilyes and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\'a}nyi, G{\'a}bor},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
