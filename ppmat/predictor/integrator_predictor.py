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

The sampler only orchestrates the public sampling API: it loads the models
through :class:`BasePredictor`, samples priors, builds one ``pgl.Graph`` per
flow integration, and calls :meth:`LiFlow.sample` for the ODE steps. The Euler
and Heun integration itself lives in the model, next to the training forward.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import paddle
from ase import data as ase_data

from ppmat.metrics.liflow_metric import evaluate_trajectory
from ppmat.models.common.graph_converter import build_liflow_graph
from ppmat.models.common.graph_converter import get_neighbor_list_batch
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import Prior
from ppmat.models.liflow.prior import sample_prior
from ppmat.predictor.base import BasePredictor
from ppmat.utils import logger

DEFAULT_CUTOFF = 5.0
DEFAULT_PROPAGATOR_PRIOR = [[1.0, 10.0], [0.316, 3.16]]
DEFAULT_CORRECTOR_PRIOR_SCALE = 0.1


def load_element_index(element_index) -> np.ndarray | None:
    """Normalise ``element_index`` into a ``(max(Z) + 1,)`` lookup table.

    Accepts an array, a path to ``.npy``, or a path to ``.npz`` containing the
    ``element_index`` array.
    """
    if element_index is None:
        return None
    if isinstance(element_index, (str, Path)):
        path = Path(element_index)
        if not path.exists():
            raise FileNotFoundError(f"element_index file not found: {path}")
        if path.suffix == ".npz":
            with np.load(path) as archive:
                if "element_index" not in archive:
                    raise KeyError(f"{path} does not contain an 'element_index' array.")
                array = np.asarray(archive["element_index"])
        else:
            array = np.asarray(np.load(path))
    else:
        array = np.asarray(element_index)
    array = array.astype(np.int64).reshape([-1])
    if array.size == 0:
        raise ValueError("element_index must not be empty.")
    return array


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
        element_index: Array (or ``.npy``/``.npz`` path) mapping atomic number
            ``Z`` to the element-embedding index used during training.
        vocab: Optional dataset vocabulary. Its
            ``atom.atomic_number_to_id`` mapping takes precedence over
            ``element_index``.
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
        element_index=None,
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

        self.vocab = vocab if vocab is not None else getattr(self, "vocab", None)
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
        self.element_index = load_element_index(element_index)
        self.propagator_prior = propagator_prior or AdaptiveMaxwellBoltzmannPrior(
            scale=DEFAULT_PROPAGATOR_PRIOR
        )
        self.corrector_prior = corrector_prior or MaxwellBoltzmannPrior(
            scale=DEFAULT_CORRECTOR_PRIOR_SCALE
        )
        self.scale_Li_index = int(predict_cfg.get("prior_Li", scale_Li_index))
        self.scale_frame_index = int(
            predict_cfg.get("prior_frame", scale_frame_index)
        )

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

    def _elements(self, atomic_numbers: np.ndarray) -> np.ndarray:
        """Map atomic numbers ``Z`` to the contiguous element indices."""
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape([-1])
        lookup = self.element_index
        vocab = self.vocab or {}
        atom_vocab = vocab.get("atom") or {}
        atomic_number_to_id = atom_vocab.get("atomic_number_to_id")
        if atomic_number_to_id:
            atomic_numbers_in_vocab = [int(key) for key in atomic_number_to_id]
            lookup = np.full(
                max(atomic_numbers_in_vocab) + 1, -1, dtype=np.int64
            )
            for atomic_number, index in atomic_number_to_id.items():
                lookup[int(atomic_number)] = int(index)
        if lookup is None:
            raise ValueError(
                "IntegratorSampler requires an element vocabulary or an "
                "`element_index` array to map atomic numbers to element "
                "embeddings."
            )
        max_z = int(atomic_numbers.max())
        if max_z >= lookup.size:
            raise ValueError(
                f"element lookup has {lookup.size} entries but the input "
                f"contains Z={max_z}."
            )
        elements = lookup[atomic_numbers]
        if np.any(elements < 0):
            bad_z = atomic_numbers[elements < 0]
            raise ValueError(
                f"No element embedding for Z={sorted(set(bad_z.tolist()))}."
            )
        return elements

    def _build_batch(
        self,
        positions: np.ndarray,
        elements: np.ndarray,
        lattice: np.ndarray,
        temperature: float,
        flow_positions: np.ndarray,
    ) -> dict:
        """Build the condition graph used by one flow integration."""

        edge_index, shifts = get_neighbor_list_batch(
            positions_batch=[positions],
            lattice=lattice,
            cutoff=self.cutoff,
            periodic=self.periodic,
        )
        num_nodes = int(positions.shape[0])
        node_features = {
            "condition_positions": positions.astype(np.float32),
            "flow_positions": flow_positions.astype(np.float32),
            "elements": elements.astype(np.int64),
            "temperature": np.full([num_nodes], temperature, dtype=np.float32),
        }
        return {"graph": build_liflow_graph(node_features, edge_index, shifts)}

    def _step(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        elements: np.ndarray,
        masses: np.ndarray,
        lattice: np.ndarray,
        temperature: float,
        flow_steps: int,
        solver: str,
        use_corrector: bool,
        rng: np.random.Generator | None,
    ) -> np.ndarray:
        # Propagator: the prior shifts the start of the flow.
        prior = sample_prior(
            self.propagator_prior,
            atomic_numbers=atomic_numbers,
            masses=masses,
            shape=positions.shape,
            temperature=temperature,
            rng=rng,
            scale_Li_index=self.scale_Li_index,
            scale_frame_index=self.scale_frame_index,
        ).astype(np.float32)
        batch = self._build_batch(
            positions,
            elements,
            lattice,
            temperature,
            positions + prior,
        )
        new_positions = self.propagator.sample(
            batch, flow_steps=flow_steps, solver=solver
        )["positions"].numpy()

        if use_corrector:
            prior = sample_prior(
                self.corrector_prior,
                atomic_numbers=atomic_numbers,
                masses=masses,
                shape=new_positions.shape,
                temperature=temperature,
                rng=rng,
                scale_Li_index=self.scale_Li_index,
                scale_frame_index=self.scale_frame_index,
            ).astype(np.float32)
            batch = self._build_batch(
                new_positions,
                elements,
                lattice,
                temperature,
                new_positions + prior,
            )
            new_positions = self.corrector.sample(
                batch, flow_steps=flow_steps, solver=solver
            )["positions"].numpy()
        return new_positions.astype(np.float32)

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
        """Generate a trajectory from a single initial frame.

        Args:
            positions: ``[n_atoms, 3]`` initial positions.
            atomic_numbers: ``[n_atoms]`` atomic numbers.
            lattice: ``[3, 3]`` cell.
            temperature: Simulation temperature in Kelvin.
            steps: Number of propagator steps (frames generated).
            flow_steps: Euler/Heun sub-steps per flow integration.
            solver: ``"euler"`` or ``"heun"``.
            corrector_every: Run the corrector every ``n`` propagation steps.
            fix_com: Remove the centre-of-mass displacement of each step.
            num_retries: Retries allowed for a diverged step.
            seed: Seed of the prior sampler. ``None`` uses the prior's own RNG.

        Returns:
            A ``[steps + 1, n_atoms, 3]`` ``float32`` trajectory whose first
            frame is the unmodified input.
        """
        if solver not in {"euler", "heun"}:
            raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}.")
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if corrector_every <= 0:
            raise ValueError("corrector_every must be positive.")
        if num_retries < 0:
            raise ValueError("num_retries must be non-negative.")

        positions = np.array(positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape [n_atoms, 3].")
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape([-1])
        if atomic_numbers.shape[0] != positions.shape[0]:
            raise ValueError(
                "atomic_numbers and positions must contain the same number of atoms."
            )
        lattice = (
            np.zeros((3, 3), dtype=np.float32)
            if lattice is None
            else np.asarray(lattice, dtype=np.float32)
        )
        if lattice.shape != (3, 3):
            raise ValueError("lattice must have shape [3, 3].")

        elements = self._elements(atomic_numbers)
        masses = ase_data.atomic_masses[atomic_numbers].astype(np.float64)

        rng = None if seed is None else np.random.default_rng(int(seed))

        trajectory = [positions.copy()]
        current = positions.copy()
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
                        elements,
                        masses,
                        lattice,
                        float(temperature),
                        int(flow_steps),
                        solver,
                        use_corrector,
                        rng,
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
                trajectory.append(current.copy())

        return np.stack(trajectory, axis=0).astype(np.float32)


IntegratorPredictor = IntegratorSampler
