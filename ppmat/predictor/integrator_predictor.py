# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiFlow trajectory sampler.

The sampler orchestrates the public sampling API: it loads the models through
:class:`BasePredictor`, asks the flow-matching schedulers for priors, delegates
graph construction to the configured graph converter, and calls
:meth:`LiFlow.sample` for one physical step. The flow integration itself lives
in the model and scheduler.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import paddle
from ase import data as ase_data
from pymatgen.core import Structure

from ppmat.metrics.liflow_metric import evaluate_trajectory
from ppmat.models.common.graph_converter import LiFlowGraphConverter
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import Prior
from ppmat.predictor.base import BasePredictor
from ppmat.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from ppmat.utils import logger

DEFAULT_CUTOFF = 5.0
DEFAULT_PROPAGATOR_PRIOR = [[1.0, 10.0], [0.316, 3.16]]
DEFAULT_CORRECTOR_PRIOR_SCALE = 0.1


def _normalise_frame(frame: dict) -> dict:
    """Validate one initial frame and return its normalised arrays."""

    positions = np.asarray(frame["positions"], dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [n_atoms, 3].")
    if not np.isfinite(positions).all():
        raise ValueError("positions must be finite.")
    atomic_numbers = np.asarray(frame["atomic_numbers"], dtype=np.int64).reshape([-1])
    if atomic_numbers.shape[0] != positions.shape[0]:
        raise ValueError(
            "atomic_numbers and positions must contain the same number of atoms."
        )
    lattice = frame.get("lattice")
    lattice = (
        np.zeros((3, 3), dtype=np.float32)
        if lattice is None
        else np.asarray(lattice, dtype=np.float32)
    )
    if lattice.shape != (3, 3):
        raise ValueError("lattice must have shape [3, 3].")
    return {
        "positions": positions,
        "atomic_numbers": atomic_numbers,
        "lattice": lattice,
        "temperature": float(frame.get("temperature", 800.0)),
        "periodic": bool(frame.get("periodic", True)),
        "prior_Li": frame.get("prior_Li"),
        "prior_frame": frame.get("prior_frame"),
    }


class IntegratorSampler(BasePredictor):
    """Iterative LiFlow propagator/corrector sampler.

    Args:
        model: Optional instantiated propagator. When ``None`` the model is
            loaded from ``model_name`` or ``config_path``/``checkpoint_path``.
        corrector: Optional instantiated corrector.
        model_name: Registered propagator weight package.
        weights_name: Weight filename inside the registered package.
        config_path: Local training YAML of the propagator.
        checkpoint_path: Local propagator checkpoint.
        corrector_name: Registered corrector weight package.
        corrector_weights: Weight filename inside the corrector package.
        corrector_config_path: Local training YAML of the corrector.
        corrector_checkpoint_path: Local corrector checkpoint.
        device: Paddle device, for example ``cpu`` or ``gpu:0``.
        config_overrides: OmegaConf dot-list overrides.
        cutoff: Neighbour-list cutoff in Angstrom.
        periodic: Whether to use periodic boundary conditions.
        vocab: Optional dataset vocabulary. Its
            ``atom.atomic_number_to_id`` mapping encodes atomic numbers for the
            graph converter.
        propagator_prior: Prior added before each propagator flow.
        corrector_prior: Prior sampled before each corrector flow.
        scale_Li_index: Column index of the adaptive Li prior scale.
        scale_frame_index: Column index of the adaptive frame prior scale.
    """

    def __init__(
        self,
        model: Optional[paddle.nn.Layer] = None,
        corrector: Optional[paddle.nn.Layer] = None,
        *,
        model_name: Optional[str] = None,
        weights_name: Optional[str] = None,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        corrector_name: Optional[str] = None,
        corrector_weights: Optional[str] = None,
        corrector_config_path: Optional[str] = None,
        corrector_checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        config_overrides: Optional[list[str]] = None,
        cutoff: Optional[float] = None,
        periodic: Optional[bool] = None,
        vocab: Optional[dict] = None,
        propagator_prior: Optional[Prior] = None,
        corrector_prior: Optional[Prior] = None,
        scale_Li_index: int = 0,
        scale_frame_index: int = 0,
    ):
        if model is None:
            super().__init__(
                model_name=model_name,
                weights_name=weights_name,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                device=device,
                config_overrides=config_overrides,
            )
            self.load_inference_model()
            model = self.model
        else:
            super().__init__(device=device, config_overrides=config_overrides)
            self.model = model
            self.config = {}
            self.vocab = vocab
            self.predict_config = {}
            self.execution_backend = None
            self.graph_converter_fn = None

        self.vocab = vocab if vocab is not None else getattr(self, "vocab", None)
        if (
            self.vocab is None
            and getattr(self, "model_name", None) == "liflow_universal"
        ):
            from ppmat.vocab import build_vocab

            # The first released package predates the shared vocabulary. Its
            # element ids are the published LiFlow universal table.
            self.vocab = build_vocab("liflow_universal")
        predict_cfg = self.predict_config or {}

        if corrector is None:
            corrector_name = corrector_name or predict_cfg.get("corrector_model")
            corrector_weights = corrector_weights or predict_cfg.get(
                "corrector_weights"
            )
            corrector_config_path = corrector_config_path or predict_cfg.get(
                "corrector_config_path"
            )
            corrector_checkpoint_path = corrector_checkpoint_path or predict_cfg.get(
                "corrector_checkpoint_path"
            )
            if (
                corrector_name is not None
                or corrector_config_path is not None
                or corrector_checkpoint_path is not None
            ):
                corrector_loader = BasePredictor(
                    model_name=corrector_name,
                    weights_name=corrector_weights,
                    config_path=corrector_config_path,
                    checkpoint_path=corrector_checkpoint_path,
                    device=device,
                    config_overrides=config_overrides,
                )
                corrector_loader.load_inference_model()
                corrector = corrector_loader.model

        self.propagator = model
        self.corrector = corrector
        self.cutoff = float(
            cutoff if cutoff is not None else predict_cfg.get("cutoff", DEFAULT_CUTOFF)
        )
        self.periodic = bool(
            periodic if periodic is not None else predict_cfg.get("periodic", True)
        )
        if self.graph_converter_fn is None:
            self.graph_converter_fn = LiFlowGraphConverter(
                vocab=self.vocab,
                cutoff=self.cutoff,
                periodic=self.periodic,
            )
        self.propagator_scheduler = FlowMatchingScheduler(
            prior=propagator_prior
            or AdaptiveMaxwellBoltzmannPrior(scale=DEFAULT_PROPAGATOR_PRIOR)
        )
        self.corrector_scheduler = FlowMatchingScheduler(
            prior=corrector_prior
            or MaxwellBoltzmannPrior(scale=DEFAULT_CORRECTOR_PRIOR_SCALE)
        )
        self.scale_Li_index = int(predict_cfg.get("prior_Li", scale_Li_index))
        self.scale_frame_index = int(predict_cfg.get("prior_frame", scale_frame_index))

        for module in (self.propagator, self.corrector):
            if module is not None:
                module.eval()

    @classmethod
    def compute_metric(
        cls,
        prediction: np.ndarray,
        reference: np.ndarray,
        atomic_numbers: np.ndarray,
        lattice: np.ndarray,
        **kwargs,
    ) -> dict:
        """Compute LiFlow trajectory metrics for a generated trajectory."""

        return evaluate_trajectory(
            prediction,
            reference,
            atomic_numbers,
            lattice,
            **kwargs,
        )

    def _build_graph(
        self,
        condition_positions: np.ndarray,
        atomic_numbers: np.ndarray,
        lattice: np.ndarray,
        temperature: float,
        flow_positions: np.ndarray,
        periodic: bool,
    ) -> dict:
        """Build the condition graph for one flow integration."""

        if self.graph_converter_fn is None:
            raise ValueError(
                "IntegratorSampler requires a graph converter. Configure "
                "Predict.graph_converter or pass a vocabulary."
            )
        graph = self.graph_converter_fn.from_arrays(
            atomic_numbers,
            condition_positions,
            flow_positions,
            temperature,
            lattice,
            periodic=periodic,
        )
        return {"graph": graph}

    def _step(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        masses: np.ndarray,
        lattice: np.ndarray,
        temperature: float,
        flow_steps: int,
        solver: str,
        use_corrector: bool,
        periodic: bool,
        rng: np.random.Generator | None,
        scale_Li_index: int,
        scale_frame_index: int,
    ) -> np.ndarray:
        # Propagator: the prior shifts the start of the flow.
        prior = self.propagator_scheduler.sample_prior(
            shape=positions.shape,
            atomic_numbers=atomic_numbers,
            masses=masses,
            temperature=temperature,
            scale_Li_index=scale_Li_index,
            scale_frame_index=scale_frame_index,
            rng=rng,
        ).astype(np.float32)
        batch = self._build_graph(
            positions,
            atomic_numbers,
            lattice,
            temperature,
            positions + prior,
            periodic,
        )
        new_positions = self.propagator.sample(
            batch, flow_steps=flow_steps, solver=solver
        )["positions"].numpy()

        if use_corrector:
            prior = self.corrector_scheduler.sample_prior(
                shape=new_positions.shape,
                atomic_numbers=atomic_numbers,
                masses=masses,
                temperature=temperature,
                scale_Li_index=scale_Li_index,
                scale_frame_index=scale_frame_index,
                rng=rng,
            ).astype(np.float32)
            batch = self._build_graph(
                new_positions,
                atomic_numbers,
                lattice,
                temperature,
                new_positions + prior,
                periodic,
            )
            new_positions = self.corrector.sample(
                batch, flow_steps=flow_steps, solver=solver
            )["positions"].numpy()
        return new_positions.astype(np.float32)

    def from_frame(
        self,
        frame: dict,
        steps: Optional[int] = None,
        sample_params: Optional[dict] = None,
    ) -> np.ndarray:
        """Generate a trajectory from one initial frame.

        Args:
            frame: Mapping with ``positions`` ``[n_atoms, 3]``,
                ``atomic_numbers`` ``[n_atoms]``, optional ``lattice``
                ``[3, 3]``, ``temperature``, ``periodic``, ``prior_Li`` and
                ``prior_frame``.
            steps: Number of physical steps. Overrides ``sample_params``.
            sample_params: Optional sampling overrides: ``steps``,
                ``flow_steps``, ``solver``, ``corrector_every``, ``fix_com``,
                ``num_retries`` and ``seed``.

        Returns:
            A ``[steps + 1, n_atoms, 3]`` ``float32`` trajectory whose first
            frame is the unmodified input.
        """
        frame = _normalise_frame(frame)
        params = dict(sample_params or {})
        predict_cfg = self.predict_config or {}

        steps = int(steps if steps is not None else params.get("steps", 25))
        flow_steps = int(params.get("flow_steps", predict_cfg.get("flow_steps", 10)))
        solver = params.get("solver", predict_cfg.get("solver", "euler"))
        corrector_every = int(
            params.get("corrector_every", predict_cfg.get("corrector_every", 1))
        )
        fix_com = bool(params.get("fix_com", predict_cfg.get("fix_com", True)))
        num_retries = int(params.get("num_retries", predict_cfg.get("num_retries", 2)))
        seed = params.get("seed", predict_cfg.get("seed", 42))

        if solver not in {"euler", "heun"}:
            raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}.")
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if corrector_every <= 0:
            raise ValueError("corrector_every must be positive.")
        if num_retries < 0:
            raise ValueError("num_retries must be non-negative.")

        scale_Li_index = (
            int(frame["prior_Li"])
            if frame["prior_Li"] is not None
            else self.scale_Li_index
        )
        scale_frame_index = (
            int(frame["prior_frame"])
            if frame["prior_frame"] is not None
            else self.scale_frame_index
        )

        atomic_numbers = frame["atomic_numbers"]
        lattice = frame["lattice"]
        temperature = frame["temperature"]
        periodic = frame["periodic"]
        masses = ase_data.atomic_masses[atomic_numbers].astype(np.float64)
        rng = None if seed is None else np.random.default_rng(int(seed))

        trajectory = [frame["positions"].copy()]
        current = frame["positions"].copy()
        with paddle.no_grad():
            for i_step in range(int(steps)):
                positions_prev = current.copy()
                use_corrector = (self.corrector is not None) and (
                    (i_step + 1) % int(corrector_every) == 0
                )
                success = False
                for _ in range(int(num_retries) + 1):
                    current = self._step(
                        positions_prev,
                        atomic_numbers,
                        masses,
                        lattice,
                        float(temperature),
                        int(flow_steps),
                        solver,
                        use_corrector,
                        periodic,
                        rng,
                        scale_Li_index,
                        scale_frame_index,
                    )
                    if fix_com:
                        displacement = (current - positions_prev).astype(np.float64)
                        com_shift = np.sum(
                            displacement * masses[:, None], axis=0
                        ) / np.sum(masses)
                        current = (current - com_shift[None, :]).astype(np.float32)
                    diverged = bool(
                        np.isnan(current).any()
                        or np.abs(current - positions_prev).max() > 1e3
                    )
                    if not diverged:
                        success = True
                        break
                if not success:
                    logger.warning(
                        f"LiFlow trajectory diverged at step {i_step}; "
                        "returning the frames generated so far."
                    )
                    break
                if (
                    current.shape != trajectory[0].shape
                    or not np.isfinite(current).all()
                ):
                    raise ValueError(
                        "A sampled frame has an invalid shape or non-finite values."
                    )
                trajectory.append(current.copy())

        return np.stack(trajectory, axis=0).astype(np.float32)

    def from_structures(
        self,
        structures,
        *,
        temperature: float = 800.0,
        sample_params: Optional[dict] = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Sample from one pymatgen/cvve structure or a list of them."""

        if isinstance(structures, (list, tuple)):
            return [
                self.from_structures(
                    structure,
                    temperature=temperature,
                    sample_params=sample_params,
                )
                for structure in structures
            ]
        if isinstance(structures, Structure):
            frame = {
                "positions": np.asarray(structures.cart_coords, dtype=np.float32),
                "atomic_numbers": np.asarray(structures.atomic_numbers, dtype=np.int64),
                "lattice": np.asarray(structures.lattice.matrix, dtype=np.float32),
                "temperature": temperature,
                "periodic": True,
            }
        else:
            from cvve import Structure as CVVEStructure

            if not isinstance(structures, CVVEStructure):
                raise TypeError(
                    "structures must be a pymatgen.Structure, cvve.Structure or a "
                    "list of them."
                )
            from ppmat.utils.crystal import atomic_number_from_symbol

            frame = {
                "positions": np.asarray(
                    structures.cartesian_positions(), dtype=np.float32
                ),
                "atomic_numbers": np.asarray(
                    [
                        atomic_number_from_symbol(symbol)
                        for symbol in structures.symbols
                    ],
                    dtype=np.int64,
                ),
                "lattice": np.asarray(structures.lattice, dtype=np.float32),
                "temperature": temperature,
                "periodic": True,
            }
        return self.from_frame(frame, sample_params=sample_params)

    def from_cif_file(
        self,
        file_path: str,
        *,
        temperature: float = 800.0,
        sample_params: Optional[dict] = None,
    ) -> np.ndarray:
        """Sample from one CIF/POSCAR file."""

        structure = Structure.from_file(file_path)
        return self.from_structures(
            structure, temperature=temperature, sample_params=sample_params
        )

    def from_molecule(
        self,
        molecule,
        *,
        temperature: float = 800.0,
        sample_params: Optional[dict] = None,
    ) -> np.ndarray:
        """Sample from one RDKit molecule with a 3D conformer."""

        if molecule.GetNumConformers() == 0:
            raise ValueError(
                "RDKit Mol has no 3D conformer; LiFlow needs explicit positions."
            )
        conformer = molecule.GetConformer()
        positions = np.asarray(
            [
                [
                    conformer.GetAtomPosition(index).x,
                    conformer.GetAtomPosition(index).y,
                    conformer.GetAtomPosition(index).z,
                ]
                for index in range(molecule.GetNumAtoms())
            ],
            dtype=np.float32,
        )
        frame = {
            "positions": positions,
            "atomic_numbers": np.asarray(
                [atom.GetAtomicNum() for atom in molecule.GetAtoms()],
                dtype=np.int64,
            ),
            "lattice": None,
            "temperature": temperature,
            "periodic": False,
        }
        return self.from_frame(frame, sample_params=sample_params)

    def run(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        lattice: np.ndarray,
        temperature: float,
        *,
        steps: int = 25,
        flow_steps: int = 10,
        solver: str = "euler",
        corrector_every: int = 1,
        fix_com: bool = True,
        num_retries: int = 2,
        seed: Optional[int] = 42,
    ) -> np.ndarray:
        """Convenience wrapper around :meth:`from_frame` for array inputs."""

        frame = {
            "positions": positions,
            "atomic_numbers": atomic_numbers,
            "lattice": lattice,
            "temperature": temperature,
            "periodic": self.periodic,
        }
        return self.from_frame(
            frame,
            steps=steps,
            sample_params={
                "flow_steps": flow_steps,
                "solver": solver,
                "corrector_every": corrector_every,
                "fix_com": fix_com,
                "num_retries": num_retries,
                "seed": seed,
            },
        )
