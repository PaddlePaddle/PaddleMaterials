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

import argparse
import os
import os.path as osp
from datetime import datetime

import numpy as np

from ppmat.predictor import IntegratorSampler
from ppmat.predictor.integrator_predictor import _load_element_index
from ppmat.utils.io import write_json
from ppmat.utils.io import write_xyz

DEFAULT_TEMPERATURE = 800.0
DEFAULT_STEPS = 25
DEFAULT_FLOW_STEPS = 10
DEFAULT_SOLVER = "euler"
DEFAULT_SEED = 42


def build_parser():
    parser = argparse.ArgumentParser(description="LiFlow trajectory sampling")
    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--model_name", help="Registered model name.")
    model_source.add_argument("--config_path", help="Path to a local config file.")
    parser.add_argument(
        "--weights_name",
        help="Weight filename in a registered model package.",
    )
    parser.add_argument(
        "--checkpoint_path",
        help="Checkpoint path or URL; defaults to Predict.checkpoint_path in config.",
    )
    parser.add_argument("--device", help="Paddle device, for example cpu or gpu:0.")
    parser.add_argument(
        "--input_path",
        "-i",
        required=True,
        help="Initial structure .npz with positions, atomic_numbers and lattice.",
    )
    parser.add_argument(
        "--output_path",
        "-o",
        default="results",
        help="Directory used to save the generated trajectory.",
    )
    parser.add_argument(
        "--reference_path",
        help="Optional reference trajectory .npy used to compute metrics.",
    )
    parser.add_argument(
        "--metrics_output",
        help="Metrics JSON path; defaults to <output_path>/metrics.json.",
    )
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--flow_steps", type=int)
    parser.add_argument("--solver")
    parser.add_argument("--seed", type=int)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args, config_overrides = parser.parse_known_args(argv)
    if args.model_name is not None and args.checkpoint_path is not None:
        parser.error("--checkpoint_path cannot be combined with --model_name")
    if args.config_path is not None and args.weights_name is not None:
        parser.error("--weights_name can only be used with --model_name")
    if args.config_path is not None and args.checkpoint_path is None:
        parser.error("--checkpoint_path is required with --config_path")
    if args.metrics_output is not None and args.reference_path is None:
        parser.error("--metrics_output requires --reference_path")
    if any(value.startswith("-") or "=" not in value for value in config_overrides):
        parser.error("unrecognized arguments: " + " ".join(config_overrides))
    return args, config_overrides


def _resolve_element_index(data, predict_cfg, input_path):
    element_index = data["element_index"] if "element_index" in data else None
    if element_index is None:
        element_index = predict_cfg.get("element_index")
    if element_index is None:
        candidate = osp.join(osp.dirname(osp.abspath(input_path)), "element_index.npy")
        if osp.exists(candidate):
            element_index = candidate
    return element_index


def main():
    args, config_overrides = parse_args()
    sampler = IntegratorSampler(
        model_name=args.model_name,
        weights_name=args.weights_name,
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        config_overrides=config_overrides,
    )
    predict_cfg = sampler.predict_config or {}

    temperature = (
        args.temperature
        if args.temperature is not None
        else float(predict_cfg.get("temperature", DEFAULT_TEMPERATURE))
    )
    steps = (
        args.steps
        if args.steps is not None
        else int(predict_cfg.get("steps", DEFAULT_STEPS))
    )
    flow_steps = (
        args.flow_steps
        if args.flow_steps is not None
        else int(predict_cfg.get("flow_steps", DEFAULT_FLOW_STEPS))
    )
    solver = (
        args.solver
        if args.solver is not None
        else predict_cfg.get("solver", DEFAULT_SOLVER)
    )
    seed = (
        args.seed
        if args.seed is not None
        else int(predict_cfg.get("seed", DEFAULT_SEED))
    )

    with np.load(args.input_path) as data:
        positions = np.asarray(data["positions"], dtype=np.float32)
        atomic_numbers = np.asarray(data["atomic_numbers"], dtype=np.int64)
        lattice = np.asarray(data["lattice"], dtype=np.float32)
        element_index = _resolve_element_index(data, predict_cfg, args.input_path)
        prior_Li = int(data["prior_Li"]) if "prior_Li" in data else None
        prior_frame = int(data["prior_frame"]) if "prior_frame" in data else None

    sampler.scale_Li_index = (
        prior_Li
        if prior_Li is not None
        else int(predict_cfg.get("prior_Li", sampler.scale_Li_index))
    )
    sampler.scale_frame_index = (
        prior_frame
        if prior_frame is not None
        else int(predict_cfg.get("prior_frame", sampler.scale_frame_index))
    )
    if sampler.element_index is None:
        sampler.element_index = _load_element_index(element_index)
    if sampler.element_index is None:
        raise ValueError(
            "An `element_index` array or an atom vocabulary is required to map "
            "atomic numbers to element embeddings. Add it to the input .npz, "
            "set `Predict.element_index`, or pass a model config with a "
            "`Vocabulary`."
        )

    trajectory = sampler.run(
        positions,
        atomic_numbers,
        lattice,
        temperature,
        steps=steps,
        flow_steps=flow_steps,
        solver=solver,
        corrector_every=int(predict_cfg.get("corrector_every", 1)),
        fix_com=bool(predict_cfg.get("fix_com", True)),
        num_retries=int(predict_cfg.get("num_retries", 2)),
        seed=seed,
    )

    os.makedirs(args.output_path, exist_ok=True)
    trajectory_path = osp.join(args.output_path, "trajectory.npy")
    np.save(trajectory_path, trajectory)
    write_xyz(
        osp.join(args.output_path, "trajectory.xyz"),
        trajectory,
        atomic_numbers,
    )
    write_json(
        osp.join(args.output_path, "run_metadata.json"),
        {
            "input": args.input_path,
            "temperature": temperature,
            "steps": steps,
            "flow_steps": flow_steps,
            "solver": solver,
            "seed": seed,
            "trajectory_shape": list(trajectory.shape),
            "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        },
    )
    print(f"Saved trajectory to {trajectory_path}")

    if args.reference_path is not None:
        reference = np.load(args.reference_path)
        metrics = sampler.compute_metric(
            trajectory, reference, atomic_numbers, lattice
        )
        metrics_path = args.metrics_output or osp.join(
            args.output_path, "metrics.json"
        )
        metrics_dir = osp.dirname(osp.abspath(metrics_path))
        os.makedirs(metrics_dir, exist_ok=True)
        write_json(metrics_path, metrics)
        print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
