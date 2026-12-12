# Chemeleon2

[Guiding Generative Models to Uncover Diverse and Novel Crystals via Reinforcement Learning](https://arxiv.org/abs/2511.07158)

## Abstract

Chemeleon2 generates periodic crystals through a variational autoencoder (VAE),
latent diffusion and Group Relative Policy Optimization (GRPO) fine-tuning.
PaddleMaterials supports all three stages through the unified `Chemeleon2` model.

![Chemeleon2 Overview](../../docs/chemeleon2_arch.png)

---

## Model Description

### Overview

A periodic crystal unit cell is represented as:

- atom types (composition): $A = (a_1,\ldots,a_N)$
- fractional coordinates: $X \in [0,1)^{N \times 3}$
- lattice matrix: $L \in \mathbb{R}^{3 \times 3}$

The VAE encodes each atom into an eight-dimensional latent vector. The diffusion
model generates latents and decodes atom types and geometry for a specified atom
count. Set `stage` to `vae`, `diffusion` or `rl` to select the training stage.

### Method

#### 1) Crystal representation learning

The VAE learns per-atom Gaussian latent representations and reconstructs atom
types, fractional coordinates and lattice parameters. Training combines
reconstruction losses with KL regularization.

#### 2) Latent diffusion and sampling

With the VAE frozen, a diffusion Transformer learns to denoise standardized
latents $z_0$ corrupted by Gaussian noise:

$$
z_t = \sqrt{\bar{\alpha}_t}\,z_0
    + \sqrt{1-\bar{\alpha}_t}\,\epsilon,
\qquad \epsilon \sim \mathcal{N}(0,I).
$$

Training uses noise-prediction MSE and, when enabled, a variational loss for
learned variance. Sampling reverses diffusion and decodes the generated latents
with the VAE. The default sampler uses 50 DDIM steps; the supplied checkpoint is
unconditional.

#### 3) Reward-guided fine-tuning

GRPO fine-tunes the denoiser using novelty, structural diversity and composition
diversity rewards while keeping the VAE frozen. Rewards are normalized within
rollout groups, with KL and entropy regularization on the policy objective.

---

## Dataset Description

Chemeleon2 uses the standard MP20 splits through `MP20Dataset`.

| Dataset | Train | Validation | Test |
| --- | --- | --- | --- |
| [MP20](https://paddle-org.bj.bcebos.com/paddlematerial/datasets/mp_20/mp_20.zip) | 27,136 | 9,047 | 9,046 |

---

## Results

| Model | Dataset | S.U.N. (%) | Stable (%) | Unique (%) | Novel (%) | RMSD (Å) | Training GPUs | Training Time | Config | Checkpoint / Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chemeleon2_ldm (registered pretrained) | mp20 | 6.50 | 6.70 | 97.40 | 99.70 | 0.1302 | - | - | [sampling config](chemeleon2_mp20_sample.yaml) | [checkpoint](https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/structure_generation/Chemeleon2/chemeleon2_ldm.zip) |
| chemeleon2_mp20_ldm (historical 100-epoch run) | mp20 | 0.30 | 0.50 | 99.80 | 97.70 | 1.0245 | 1 | 0.7004 hours | Archived configuration | Local archive |

Registered weights are evaluated on 1,000 MP20-sized crystals with 50 DDIM steps
and seed 2024. Stable means converged MatterSim 5M relaxation with energy above
the hull ≤ 0 eV/atom, using 845,997 uncorrected GGA/GGA+U reference energies.
Uniqueness and novelty use StructureMatcher and MP20 training references.
S.U.N. counts crystals that are stable, unique and novel. All rates use 1,000
samples; RMSD measures minimum-image displacement between generated and relaxed
structures after removing translation, averaged over 998 successful relaxations.
Two unsuccessful relaxations count as unstable.

The historical row reports a separate checkpoint and evaluation run, with RMSD
over all 1,000 samples. The training cost shown belongs to that historical run.

---

## Command

### Training

#### Stage 1: VAE

Train the VAE from scratch. Omitting the override fine-tunes the registered VAE.

```bash
python structure_generation/train.py -c structure_generation/configs/chemeleon2/chemeleon2_mp20_vae.yaml Model.__init_params__.vae_pretrained_model_name=null
```

#### Stage 2: Latent diffusion

The default configuration freezes the registered VAE and trains the denoiser.

```bash
python structure_generation/train.py -c structure_generation/configs/chemeleon2/chemeleon2_mp20_ldm.yaml
```

To use the VAE from stage 1, add
`Model.__init_params__.vae_pretrained_model_name=null` and
`Model.__init_params__.vae_ckpt_path=<vae_checkpoint.pdparams>`.

#### Stage 3: Reward-guided fine-tuning

Fine-tune the registered LDM. Reward references are initialized automatically
from the MP20 training dataset; no manual reference-file preparation is needed.

```bash
python structure_generation/train.py -c structure_generation/configs/chemeleon2/chemeleon2_mp20_rl.yaml
```

To use the LDM from stage 2, add
`Model.__init_params__.ldm_ckpt_path=<ldm_checkpoint.pdparams>` matching the
registered architecture. Use checkpoint paths from the timestamped training
output directories. Run all commands from the repository root.

### Validation

```bash
python structure_generation/train.py -c structure_generation/configs/chemeleon2/chemeleon2_mp20_ldm.yaml Global.do_eval=True Global.do_train=False Global.do_test=False Trainer.pretrained_model_path='path/to/model.pdparams'
```

### Testing

```bash
python structure_generation/train.py -c structure_generation/configs/chemeleon2/chemeleon2_mp20_ldm.yaml Global.do_eval=False Global.do_train=False Global.do_test=True Trainer.pretrained_model_path='path/to/model.pdparams'
```

### Sample

Generate one crystal with 20 atoms using the registered LDM checkpoint. CIF
files are saved to `results/` by default.

```bash
python structure_generation/sample.py --model_name='chemeleon2_ldm' --mode='by_num_atoms' --num_atoms=20
```

For a custom diffusion or RL checkpoint, replace `--model_name` with
`--config_path=structure_generation/configs/chemeleon2/chemeleon2_mp20_sample.yaml`
and `--checkpoint_path` pointing to the actual `.pdparams` file, with matching
architecture and conditioning. Use `--mode=by_num_atoms`; fixed-composition
generation is unsupported.

---

## Citation
```
@article{Park2025chemeleon2,
  title={Guiding Generative Models to Uncover Diverse and Novel Crystals via Reinforcement Learning},
  author={Hyunsoo Park and Aron Walsh},
  year={2025},
  url={https://arxiv.org/abs/2511.07158}
}
```
