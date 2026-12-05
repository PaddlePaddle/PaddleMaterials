# LiFlow

[Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials](https://doi.org/10.1038/s42256-025-01125-4)

![LiFlow model overview](liflow_scheme.svg)

## Datasets

[Universal and LGPS datasets](https://zenodo.org/records/14889658)

## Models

`liflow_universal` (propagator) and `liflow_corrector` (corrector).

## Results

See the [paper](https://doi.org/10.1038/s42256-025-01125-4).

## Command

```bash
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml
python molecular_dynamics_integrator/predict.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_inference.yaml -i molecular_dynamics_integrator/liflow/example_data/initial_structure.npz -o output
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
