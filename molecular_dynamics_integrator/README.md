# LiFlow

[Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials](https://doi.org/10.1038/s42256-025-01125-4)

## Abstract

LiFlow accelerates molecular-dynamics simulation of atomic transport in
crystalline lithium-containing materials with flow matching. Instead of
integrating the full equations of motion, LiFlow learns a probability flow that
transports a temperature-dependent reference distribution to the next material
frame. One physical step is produced by integrating the learned velocity field
with a small number of Euler or Heun sub-steps. A propagator generates the next
frame and an optional corrector removes drift accumulated over a long rollout.

![LiFlow model overview](docs/liflow_scheme.svg)

## Datasets

LiFlow is trained on universal molecular dynamics trajectories for crystalline
lithium-containing materials:

- **Universal** — 4,186 crystalline materials at 600, 800, 1000 and 1200 K,
  used to pre-train one propagator that transfers across compositions. The
  three splits are material-disjoint.
- **LGPS** — the Li<sub>10</sub>Ge<sub>2</sub>S<sub>12</sub> solid electrolyte,
  the main lithium-transport benchmark. Trajectories at several temperatures
  cover different diffusion regimes.

`MDTrajectoryDataset` downloads and extracts the prepared archive automatically
when the configured `path` is absent. Set `path` in
`molecular_dynamics_integrator/configs/liflow/*.yaml` to an extracted directory
(or to your own prepared copy) to skip the download. The dataset docstring
documents the trajectory files, field shapes and units.

Element encoding uses the shared `liflow_universal` vocabulary. Its
`atom.atomic_number_to_id` table is the inverse of the released
`element_index.npy`, so row `i` of the checkpoint's `atom_embedding` is used
for the same atomic number as in the published weights.

## Models

| Model | Role | Config |
| :--- | :--- | :--- |
| `liflow_universal` | Propagator: predicts the next frame from the current frame and temperature | [liflow_universal_propagator.yaml](configs/liflow/liflow_universal_propagator.yaml) |
| corrector | Reduces error accumulation over multi-step rollouts | [liflow_universal_corrector.yaml](configs/liflow/liflow_universal_corrector.yaml) |

Both models use the `DualPaiNN` backbone in
[ppmat/models/liflow/liflow.py](../../ppmat/models/liflow/liflow.py). It
parameterises an equivariant prediction from the current configuration and the
temperature: scalar and vector message-passing blocks exchange radial
embeddings of the condition frame and the current flow state, and a gated
equivariant output block returns the learned velocity field (or displacement)
for every atom.

A physical step is sampled by adding a temperature-dependent prior to the
current frame, integrating the learned flow from `t=0` to `t=1` with the
Flow Matching scheduler, and optionally applying the corrector with its own
prior. The same `LiFlowGraphConverter` builds the periodic radius graph for
training and inference.

## Results

The PaddleMaterials port is compared with the official PyTorch implementation
on the released `liflow_universal` propagator. This LGPS 1400 K check is an
implementation-alignment run under one fixed setting (200 atoms, 25
propagation advances, 10 Euler flow steps, seed 42), not a statistical
reproduction of the paper.

| Model | Dataset | Metric | PaddleMaterials | PyTorch | Config |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `liflow_universal` | LGPS 1400 K | MSD Li (Å²) | 188.8345 | 188.8347 | [inference](configs/liflow/liflow_universal_inference.yaml) |
| `liflow_universal` | LGPS 1400 K | MSD framework (Å²) | 187.7847 | 187.7845 | [inference](configs/liflow/liflow_universal_inference.yaml) |
| `liflow_universal` | LGPS 1400 K | RDF MAE | 0.129267 | 0.129267 | [inference](configs/liflow/liflow_universal_inference.yaml) |
| `liflow_universal` | LGPS 1400 K | Max coordinate difference (Å) | 7.13e-4 | — | [inference](configs/liflow/liflow_universal_inference.yaml) |

MSD is the final-frame displacement squared from the initial frame, summed over
`x, y, z` and averaged over the atom group, on centre-of-mass-recentred,
non-unwrapped coordinates. The predicted RDF uses frames 6-26; the reference
uses `positions_1400K.npz[500::100]` with a 5.0 Å cutoff and 50 bins.

## Training

```bash
# Single-GPU training of the propagator.
python molecular_dynamics_integrator/train.py \
    -c molecular_dynamics_integrator/configs/liflow/liflow_universal_propagator.yaml

# Multi-GPU training.
python -m paddle.distributed.launch --gpus="0,1,2,3" \
    molecular_dynamics_integrator/train.py \
    -c molecular_dynamics_integrator/configs/liflow/liflow_universal_propagator.yaml

# Corrector training uses the single-frame noise objective.
python molecular_dynamics_integrator/train.py \
    -c molecular_dynamics_integrator/configs/liflow/liflow_universal_corrector.yaml
```

## Validation

```bash
python molecular_dynamics_integrator/train.py \
    -c molecular_dynamics_integrator/configs/liflow/liflow_universal_propagator.yaml \
    Global.do_train=False \
    Global.do_eval=True \
    Global.do_test=False \
    Trainer.pretrained_model_path=output/liflow_universal_propagator/checkpoints
```

## Testing

```bash
python molecular_dynamics_integrator/train.py \
    -c molecular_dynamics_integrator/configs/liflow/liflow_universal_propagator.yaml \
    Global.do_train=False \
    Global.do_eval=False \
    Global.do_test=True \
    Trainer.pretrained_model_path=output/liflow_universal_propagator/checkpoints
```

## Inference

The input is an `.npz` file with `positions` `[num_atoms, 3]`,
`atomic_numbers` `[num_atoms]`, `lattice` `[3, 3]` and, optionally, `prior_Li`
and `prior_frame`. The example structure is
[initial_structure.npz](example_data/initial_structure.npz).

```bash
# Mode 1: use a registered checkpoint (downloaded automatically).
python molecular_dynamics_integrator/predict.py \
    --model_name='liflow_universal' \
    --input_path='molecular_dynamics_integrator/example_data/initial_structure.npz' \
    --output_path='results'

# Mode 2: use a local training output.
python molecular_dynamics_integrator/predict.py \
    --config_path='molecular_dynamics_integrator/configs/liflow/liflow_universal_inference.yaml' \
    --checkpoint_path='output/liflow_universal_propagator/checkpoints/best.pdparams' \
    --input_path='molecular_dynamics_integrator/example_data/initial_structure.npz' \
    --output_path='results'
```

`predict.py` writes `trajectory.npy`, `trajectory.xyz` and
`run_metadata.json`. Pass `--temperature`, `--steps`, `--flow_steps`,
`--solver` or `--seed` to override the config. `--steps` counts physical
frames; `--flow_steps` counts Euler/Heun sub-steps inside one physical step.

Trajectory metrics (MSD of Li and of the framework, RDF error) are computed by
`IntegratorSampler.compute_metric`. Pass `--reference_path` to the inference
script; the metrics are written to `metrics.json` in the output directory:

```bash
python molecular_dynamics_integrator/predict.py \
    --model_name='liflow_universal' \
    --input_path='molecular_dynamics_integrator/example_data/initial_structure.npz' \
    --output_path='results' \
    --reference_path='path/to/reference.npy'
```

Use `--metrics_output` to write the metrics to a different JSON path.

## Citation

```bibtex
@article{nam2025flow,
  title={Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials},
  author={Nam, Juno and Liu, Sulin and Winter, Gavin and Jun, KyuJung and Yang, Soojung and G{\'o}mez-Bombarelli, Rafael},
  journal={Nature Machine Intelligence},
  year={2025},
  doi={10.1038/s42256-025-01125-4}
}
```
