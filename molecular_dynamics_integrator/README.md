# LiFlow

[Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials](https://doi.org/10.1038/s42256-025-01125-4)

## Abstract

LiFlow accelerates ab-initio molecular-dynamics simulations of atomic transport
in crystalline materials with flow matching. Instead of integrating the full
equations of motion, LiFlow learns a probability-flow that transports a
temperature-dependent reference distribution to the next material frame, and
predicts long trajectories with a small number of Euler or Heun integration
steps. A propagator generates the next frame, a corrector removes accumulated
drift, and both models operate on a radius graph built from the current
structure. LiFlow reproduces lithium transport in solid electrolytes orders of
magnitude faster than direct molecular dynamics while retaining the
temperature-dependent diffusion behaviour.

![LiFlow model overview](docs/liflow_scheme.svg)

## Datasets

LiFlow is trained on two datasets of crystalline lithium conductors:

- **Universal** — a broad set of crystalline materials used to pre-train one
  propagator that transfers across compositions.
- **LGPS** — the Li<sub>10</sub>Ge<sub>2</sub>S<sub>12</sub> solid electrolyte,
  which is the main benchmark for lithium transport. Trajectories are provided
  at several temperatures, so the same structure covers different diffusion
  regimes.

The full Universal and LGPS trajectories are released on
[Zenodo](https://zenodo.org/records/14889658) as five `data.tar.gz.part.*`
files; concatenate and extract them before use. For a quick start,
`LiFlowDataset` automatically downloads a small LGPS 1400 K subset
(`liflow_lgps_1400k.zip`, 42 MB) when the configured `path` is absent.

A prepared dataset directory contains:

- `train.csv`, `val.csv` and `test.csv`. Each row describes one trajectory
  window with the columns `name`, `temp`, `t_start`, `t_end`, `prior_Li`,
  `prior_frame` and optionally `comp`.
- `positions_<temp>K.npz` (or one `{name}/{name}.npz` per sample). Each archive
  stores `name -> [num_frames, num_atoms, 3]` Cartesian positions (`float64`
  in the released files; trajectories are converted to `float32` in the cache).
- `element_index.npy`, `atomic_numbers.npy` and `lattice.npy`. The lookup
  tables map a sample name to its atomic numbers and `[3, 3]` cell.

Set `path` in `molecular_dynamics_integrator/configs/liflow/*.yaml` to this
directory. Trajectories are converted once into `{path}_cache/{split}` and
reused on subsequent runs. Per-frame connectivity can additionally be cached
with `cache_graphs: true`; the Universal configs disable it because the full
release has ~15k trajectories x 2500 frames, and build the connectivity of a
sampled frame on demand instead.

## Models

| Model | Role | Config |
| :--- | :--- | :--- |
| `liflow_universal` | Propagator: predicts the next frame from the current frame and temperature | [liflow_universal_propagator.yaml](configs/liflow/liflow_universal_propagator.yaml) |
| corrector | Removes accumulated drift after propagator steps | [liflow_universal_corrector.yaml](configs/liflow/liflow_universal_corrector.yaml) |

Both models share the DualPaiNN backbone in
[ppmat/models/liflow/liflow.py](../../ppmat/models/liflow/liflow.py). The
dataset returns a `pgl.Graph` with numpy features; the model converts it with
`graph.tensor()` and predicts either the flow velocity or the displacement.

## Results

The PaddleMaterials port is compared with the official PyTorch implementation
using the released `liflow_universal` weights, the LGPS 1400 K structure
(200 atoms), 5 propagation steps, 10 flow steps and seed 42.

| Model | Dataset | Metric | PaddleMaterials | PyTorch |
| :--- | :--- | :--- | :---: | :---: |
| `liflow_universal` | LGPS 1400 K | MSD Li (Å²) | 7.6324 | 7.6324 |
| `liflow_universal` | LGPS 1400 K | MSD all (Å²) | 3.1644 | 3.1644 |
| `liflow_universal` | LGPS 1400 K | Max frame displacement diff (Å) | 2.64e-4 | — |

The corresponding 6-frame MD reference window has MSD Li 0.3771 Å² and MSD all
0.2177 Å².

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
`atomic_numbers` `[num_atoms]`, `lattice` `[3, 3]` and, optionally,
`element_index`, `prior_Li` and `prior_frame`. The example structure is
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
`--solver` or `--seed` to override the values from the config.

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
