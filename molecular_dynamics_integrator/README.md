# LiFlow

[Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials](https://doi.org/10.1038/s42256-025-01125-4)

![LiFlow model overview](docs/liflow_scheme.svg)

## Datasets

The full Universal and LGPS trajectories are released on
[Zenodo](https://zenodo.org/records/14889658) as five `data.tar.gz.part.*`
files; concatenate and extract them before use.

When the configured `path` is absent, `LiFlowDataset` automatically downloads a
small LGPS 1400 K subset (42 MB) for a quick start. A prepared dataset
directory contains `train.csv`, `val.csv` and `test.csv` (columns `name`,
`temp`, `t_start`, `t_end`, `prior_Li`, `prior_frame`, `comp`), the trajectory
files `positions_<temp>K.npz`, and the static lookup tables `element_index.npy`,
`atomic_numbers.npy` and `lattice.npy`. Set `path` in `configs/liflow/*.yaml` to
this directory.

## Models

`liflow_universal` (propagator) and `liflow_corrector` (corrector).

## Results

See the [paper](https://doi.org/10.1038/s42256-025-01125-4).

## Command

```bash
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/configs/liflow/liflow_universal_propagator.yaml
python molecular_dynamics_integrator/predict.py -c molecular_dynamics_integrator/configs/liflow/liflow_universal_inference.yaml -i molecular_dynamics_integrator/example_data/initial_structure.npz -o output
python molecular_dynamics_integrator/evaluate.py --prediction output/trajectory.npy --reference <reference.npy> --structure molecular_dynamics_integrator/example_data/initial_structure.npz --output metrics.json
```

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
