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

"""Flow-matching interpolation and ODE step rules used by LiFlow."""

from __future__ import annotations

import numpy as np

__all__ = ["FlowMatchingScheduler"]


class FlowMatchingScheduler:
    """Own the LiFlow flow-matching interpolation and Euler/Heun step.

    The scheduler keeps the training interpolation, the target definition and
    the single-step update in one place. It does not sample priors and does not
    know about physical trajectory steps; those belong to the dataset and the
    sampler respectively.

    Args:
        prediction_mode (str): ``"velocity"`` predicts ``end - (condition +
            prior)``; ``"data"`` predicts ``end - condition``.
    """

    def __init__(self, prediction_mode: str = "velocity"):
        if prediction_mode not in {"velocity", "data"}:
            raise ValueError("prediction_mode must be 'velocity' or 'data'")
        self.prediction_mode = prediction_mode

    def time_grid(self, flow_steps: int) -> np.ndarray:
        """Return the ``flow_steps + 1`` Euler/Heun time points."""

        if flow_steps <= 0:
            raise ValueError("flow_steps must be positive.")
        return np.linspace(0.0, 1.0, int(flow_steps) + 1, dtype=np.float32)

    def interpolate(
        self,
        condition_positions,
        end_positions,
        prior,
        flow_time,
    ):
        """Return the interpolated flow state and its training target."""

        source = condition_positions + prior
        t_node = flow_time[:, None]
        flow_positions = (1.0 - t_node) * source + t_node * end_positions
        if self.prediction_mode == "velocity":
            target = end_positions - source
        else:
            target = end_positions - condition_positions
        return flow_positions, target

    def velocity_from_prediction(
        self,
        prediction,
        condition_positions,
        flow_positions,
        time: float,
    ):
        """Convert a model prediction into ``dx/dt`` at ``time``."""

        if self.prediction_mode == "velocity":
            return prediction
        return (condition_positions + prediction - flow_positions) / (1.0 - time)

    def step(
        self,
        prediction_fn,
        condition_positions,
        flow_positions,
        time: float,
        step_dt: float,
        solver: str,
        *,
        is_last: bool = False,
    ):
        """Advance one flow sub-step with Euler or Heun.

        ``prediction_fn(flow, time)`` evaluates the network at one flow state.
        Heun evaluates it twice; ``data`` predictions return the endpoint
        directly on the last step, where ``1 - t`` is zero.
        """

        if solver not in {"euler", "heun"}:
            raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}.")

        prediction = prediction_fn(flow_positions, time)
        dx_dt = self.velocity_from_prediction(
            prediction, condition_positions, flow_positions, time
        )
        if solver == "euler":
            return flow_positions + dx_dt * step_dt

        next_time = time + step_dt
        next_flow = flow_positions + dx_dt * step_dt
        next_prediction = prediction_fn(next_flow, next_time)
        if self.prediction_mode == "data" and is_last:
            return condition_positions + next_prediction
        next_dx_dt = self.velocity_from_prediction(
            next_prediction, condition_positions, next_flow, next_time
        )
        return flow_positions + 0.5 * (dx_dt + next_dx_dt) * step_dt
