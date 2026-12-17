
# Simulation Tasks
This section explains how to run Molecular Dynamics (MD) or structure optimization tasks using the ASE interface. These tasks are executed via the ppmatSim/main.py script.

You can override any YAML parameter directly from the command line using parameter=value, or write your own YAML configuration.

The Hydra output directory automatically includes the job name and timestamp, so results are well organized and won't be overwritten.

| Section            | Parameter         | Description                                                    |
| ------------------ | ----------------- | -------------------------------------------------------------- |
| `device`           | `cuda`            | Device for computations (`cpu` or `cuda`)                      |
| `model/load_model` | `model_name`      | Pre-trained model name                                         |
|                    | `config_path`     | Path to YAML config (used with checkpoint)                     |
|                    | `checkpoint_path` | Path to model checkpoint (*.pdparams)                          |
| `system`           | `load_system`     | Load initial system from file                                  |
|                    | `ase_create`      | Generate system using ASE                                      |
| `task`             | `md`, `opt`       | Task type: `md` for molecular dynamics, `opt` for optimization |
| `calculator`       | `ase`             | Backend interface (ASE in this case)                           |


## 1. Running Molecular Dynamics (MD) Simulation (with ASE backend)

The MD simulation is implemented in the function
ASECalculator.run_md() within ppmat/calculator/ase.py

By default, it uses the ASE Langevin integrator for time evolution:
```bash
dyn = Langevin(
      atoms,
      timestep=timestep * units.fs,
      temperature_K=temperature,
      friction=0.01 / units.fs,
)
```
This setup enables NVT dynamics with stochastic thermalization, suitable for general-purpose molecular simulations.

Example Usage:
```bash
# Option A: Use a pre-trained model by name
python ppmatSim/main.py --config-name md_ase Model.model_name='chgnet_mptrj'

python ppmatSim/main.py --config-name md_ase Model.model_name='mattersim_1M'

# Option B: Use a custom config and checkpoint
python ppmatSim/main.py --config-name md_ase Model.config_path='your config path(*.yaml)' Model.checkpoint_path='your checkpoint path(*.pdparams)'

python ppmatSim/main.py --config-name md_ase Model.config_path='your config path(*.yaml)' Model.checkpoint_path='your checkpoint path(*.pdparams)'
```

After the simulation, the generated trajectory (.traj) file can be easily converted to an .xyz file for visualization:
```bash
# Trajectory file (.traj) can be converted to XYZ file:
ase convert <trajectory_file>.traj <output_file>.xyz
```


Customization Example:

Users can easily replace the default integrator with other ASE MD engines, such as IsotropicMTKNPT for NPT ensemble simulations or custom pre-relaxation steps.For example:
```bash
from ase.optimize import QuasiNewton
from ase.geometry.analysis import Analysis
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.analysis import DiffusionCoefficient

# Quick relaxation of the initial structure
qn = QuasiNewton(atoms)
qn.run(fmax=0.001, steps=10)

# Initialize velocities and remove net translation/rotation
MaxwellBoltzmannDistribution(atoms, temperature_K=300)
Stationary(atoms)
ZeroRotation(atoms)

# Run MD with NPT ensemble
dyn = IsotropicMTKNPT(
    atoms=atoms,
    timestep=timestep * units.fs,
    temperature_K=temperature,
    pressure_au=1 * units.bar,
    tdamp=100,
    pdamp=1000,
    logfile=log_file,
)

```
This flexibility allows users to test different thermodynamic ensembles or thermostats/barostats directly within the ASE interface.

> Coming soon: Examples for running MD with the **LAMMPS backend** will be provided in the next release.


## 2. Running Structure Optimization (with ASE backend)

Structure optimization is supported through ASE’s built-in optimizers.
In the source code, the optimizer class and filter type can be specified via configuration.

The filter (e.g., FrechetCellFilter) is used to apply optimization constraints on both atomic positions and cell parameters, ensuring stable relaxation for periodic systems.

Available Optimizers
```bash
FIRE
BFGS
LBFGS
MDMin
GPMin
LBFGSLineSearch
BFGSLineSearch
```

Default Settings
```bash
optimizer: "LBFGS"
filter: "FrechetCellFilter"
```

Example Usage:
```bash
# Option A: Use a pre-trained model by name
python ppmatSim/main.py --config-name optimizer_ase Model.model_name='chgnet_mptrj'

python ppmatSim/main.py --config-name optimizer_ase Model.model_name='mattersim_1M'

# Option B: Use a custom config and checkpoint
python ppmatSim/main.py --config-name optimizer_ase Model.config_path='your config path(*.yaml)' Model.checkpoint_path='your checkpoint path(*.pdparams)'

python ppmatSim/main.py --config-name optimizer_ase Model.config_path='your config path(*.yaml)' Model.checkpoint_path='your checkpoint path(*.pdparams)'
```

## 3. Hamiltonian Prediction with OpenMX and DeepH

DeepH predicts Hamiltonian blocks from structures containing `lat.dat`,
`site_positions.dat`, `element.dat`, `orbital_types.dat`, and `rc.npz`.
Hamiltonian labels (`rh.npz`) are not required for inference.

```python
from ppmat.predictor import HamiltonianPredictor

predictor = HamiltonianPredictor(model_name="deeph_graphene", device="gpu:0")
predictor.from_hamiltonian_dir(
    processed_dir="data/deeph/graphene/processed/1000",
    output_path="rh_pred.npz",
)
```

To calculate overlaps from CIF structures, install the
[overlap-output OpenMX build](https://github.com/mzjb/overlap-only-OpenMX#usage).
A regular OpenMX executable does not produce the required `overlaps_*.h5`
files. The graphene checkpoint uses `C6.0-s2p2d1` and `C_PBE19`; their PAO
and VPS files must be available in `DFT_DATA19`.

```bash
export OPENMX_DFT_DATA_PATH=/absolute/path/to/DFT_DATA19

python ppmatSim/main.py --config-name deeph_openmx \
  Model.model_name=deeph_graphene \
  Calculator.command='mpirun -np 4 /absolute/path/to/openmx_overlap' \
  System.file_path=/absolute/path/to/inference_cifs
```

Configure external calculator parameters in
[the OpenMX calculator](configs/Calculator/deeph_openmx.yaml), output paths
and scheduling in [the inference task](configs/Task/deeph_dft_inference.yaml),
and model graph/orbital parameters in `Predict` of the model configuration.
The [simulation configuration](configs/deeph_openmx.yaml) enables the DFT graph
input without duplicating those model parameters.

Each structure produces OpenMX output, processed geometry, and `rh_pred.npz`
under `hamiltonian_results/<sample_id>/` in the Hydra run directory.
The result contains periodic atom-pair keys `[Rx, Ry, Rz, atom_i, atom_j]`
and 13-by-13 Hamiltonian blocks for the graphene checkpoint.
