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

"""Paired UMA energy/force inference and training on one saved real sample.

Load a matching full-size Paddle checkpoint and save the input once. Backends
run in separate processes; comparisons use complete arrays and require actual
CINN execution in both tasks. This is a fixed-sample functional comparison,
not full-dataset convergence or an acceleration benchmark.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    paths = [
        Path(__file__),
        *sorted((REPO / "ppmat/models/uma").rglob("*.py")),
        REPO / "ppmat/models/common/runtime.py",
        REPO / "ppmat/models/common/cinn.py",
    ]
    return {
        "commit": commit,
        "files_sha256": {str(p.relative_to(REPO)): sha(p) for p in paths},
    }


def prepare(args):
    import paddle
    import yaml

    from ppmat.datasets.ase_lmdb_dataset import OMat24Dataset
    from ppmat.datasets.ase_lmdb_dataset import UMAOC20Dataset
    from ppmat.datasets.collate_fn import DefaultCollator

    paddle.set_device("cpu")
    config = yaml.safe_load(args.config.read_text())
    model_config = config["Model"]["__init_params__"]
    save(args.output / "model_config.json", model_config)
    shutil.copyfile(args.checkpoint, args.output / "initial.pdparams")
    if args.input:
        shutil.copyfile(args.input, args.output / "input.npz")
    else:
        if not args.data_path or not args.data_path.exists():
            raise ValueError(
                "Provide an existing --data-path or a prepared --input; "
                "no automatic dataset download"
            )
        dataset_class = OMat24Dataset if args.dataset == "omat24" else UMAOC20Dataset
        converter = {
            "__class_name__": "FindPointsInSpheres",
            "__init_params__": {
                "cutoff": model_config["cutoff"],
                "max_neighbors": 50,
                "num_cpus": 1,
            },
        }
        dataset = dataset_class(
            path=str(args.data_path),
            split="train",
            build_graph_cfg=converter,
            property_names=["energy", "forces"],
            offset=args.sample_index,
            limit=1,
        )
        batch = DefaultCollator()([dataset[0]])
        graph = batch["graph"].tensor()
        arrays = {
            "edges": np.asarray(graph.edges),
            "energy": np.asarray(batch["energy"]),
            "forces": np.asarray(batch["forces"]),
        }
        for key in ("atom_types", "num_atoms"):
            arrays[key] = np.asarray(graph.node_feat[key])
        for key in ("bond_vec", "bond_dist"):
            arrays[key] = np.asarray(graph.edge_feat[key])
        np.savez_compressed(args.output / "input.npz", **arrays)
    save(
        args.output / "source.json",
        {
            "source": identity(),
            "dataset": args.dataset,
            "sample_index": args.sample_index,
            "data_path": str(args.data_path),
            "checkpoint_sha256": sha(args.output / "initial.pdparams"),
            "input_sha256": sha(args.output / "input.npz"),
            "model_config_sha256": sha(args.output / "model_config.json"),
            "scope": "Full configured model and matching trained checkpoint; "
            "one fixed real dataset sample, FP32, SGD; not dataset convergence",
        },
    )


def profiler(paddle, path):
    return paddle.profiler.Profiler(
        targets=[
            paddle.profiler.ProfilerTarget.CPU,
            paddle.profiler.ProfilerTarget.GPU,
        ],
        on_trace_ready=lambda instance: instance.export(str(path), "json"),
    )


def trace_count(path):
    return sum(
        "cinn_jit" in row.get("name", "").lower()
        for row in json.loads(path.read_text()).get("traceEvents", [])
    )


def worker(args):
    import paddle
    import pgl

    from ppmat.models import UMA

    paddle.set_device("gpu:0")
    paddle.seed(args.seed)
    np.random.seed(args.seed)
    path = args.output / args.backend
    path.mkdir()
    with np.load(args.output / "input.npz") as fixture:
        values = {key: paddle.to_tensor(fixture[key]) for key in fixture.files}
    graph = pgl.Graph(
        num_nodes=values["atom_types"].shape[0],
        edges=values["edges"],
        node_feat={key: values[key] for key in ("atom_types", "num_atoms")},
        edge_feat={key: values[key] for key in ("bond_vec", "bond_dist")},
    )
    batch = {"graph": graph, "energy": values["energy"], "forces": values["forces"]}
    config = json.loads((args.output / "model_config.json").read_text())
    model = UMA(
        **config,
        execution_backend=args.backend,
        runtime_options={"cinn": {"full_graph": False}},
    )
    state = paddle.load(str(args.output / "initial.pdparams"))
    if set(state) != set(model.state_dict()) or any(
        list(state[k].shape) != list(v.shape) for k, v in model.state_dict().items()
    ):
        raise ValueError(
            "Checkpoint keys/shapes differ from model; partial loading is forbidden"
        )
    model.set_state_dict(state)
    model.eval()
    times = []
    with paddle.no_grad():
        for step in range(args.warmup + args.runs):
            capture = (
                profiler(paddle, path / "inference.paddle_trace.json")
                if args.backend == "cinn" and step == args.warmup
                else nullcontext()
            )
            paddle.seed(args.seed + step)
            paddle.device.synchronize()
            start = time.perf_counter()
            with capture:
                prediction = model(batch, return_loss=False)["pred_dict"]
                paddle.device.synchronize()
            if step >= args.warmup:
                times.append(time.perf_counter() - start)
    np.savez_compressed(
        path / "inference.npz",
        **{key: value.numpy() for key, value in prediction.items()},
    )
    # Restore the exact starting state before the separately cached train path.
    model.set_state_dict(state)
    model.train()
    optimizer = paddle.optimizer.SGD(
        learning_rate=args.learning_rate, parameters=model.parameters()
    )
    losses = []
    gradient_keys = []
    with (path / "loss.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            capture = (
                profiler(paddle, path / "training.paddle_trace.json")
                if args.backend == "cinn" and step == 2
                else nullcontext()
            )
            paddle.seed(args.seed + 1000 + step)
            paddle.device.synchronize()
            start = time.perf_counter()
            with capture:
                output = model(batch)
                loss = output["loss_dict"]["loss"]
                loss.backward()
                if step == 1:
                    gradients = {
                        key: param.grad.numpy()
                        for key, param in model.named_parameters()
                        if param.grad is not None
                    }
                    gradient_keys = list(gradients)
                    np.savez_compressed(path / "gradients.npz", **gradients)
                optimizer.step()
                optimizer.clear_grad()
                paddle.device.synchronize()
            row = {
                "step": step,
                "loss": float(loss),
                "seconds": time.perf_counter() - start,
            }
            if not np.isfinite(row["loss"]):
                raise ValueError("Non-finite training loss")
            losses.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    paddle.save(model.state_dict(), str(path / "trained.pdparams"))
    np.savez_compressed(
        path / "parameters.npz",
        **{key: value.numpy() for key, value in model.named_parameters()},
    )
    counts = (
        {
            task: trace_count(path / f"{task}.paddle_trace.json")
            for task in ("training", "inference")
        }
        if args.backend == "cinn"
        else {}
    )
    if args.backend == "cinn" and not all(count > 0 for count in counts.values()):
        raise RuntimeError("No actual CINN execution in training or inference")
    parameters = {
        name for name, param in model.named_parameters() if not param.stop_gradient
    }
    if set(gradient_keys) != parameters:
        raise ValueError("Incomplete first-step parameter gradients")
    save(
        path / "result.json",
        {
            "backend": args.backend,
            "passed": True,
            "steps": args.steps,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "optimizer": "SGD",
            "dtype": "float32",
            "paddle_version": paddle.__version__,
            "cuda_version": paddle.version.cuda(),
            "gpu": paddle.device.cuda.get_device_name(),
            "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "model_config_sha256": sha(args.output / "model_config.json"),
            "parameter_count": sum(int(np.prod(p.shape)) for p in model.parameters()),
            "input_atoms": int(values["atom_types"].shape[0]),
            "input_edges": int(values["edges"].shape[0]),
            "gradient_tensors": len(gradient_keys),
            "all_trainable_gradients_saved": True,
            "cinn_executions": counts,
            "inference_seconds": times,
            "source": identity(),
            "checkpoint_sha256": sha(args.output / "initial.pdparams"),
            "input_sha256": sha(args.output / "input.npz"),
            "boundary": "Numerical message passing, envelope and energy/force heads; "
            "PGL and stochastic Wigner frames stay eager; training normalization, "
            "radial MLP, linear and SiLU stay native; "
            "SOT full_graph=False",
        },
    )


def compare(args):
    reports = [
        json.loads((args.output / mode / "result.json").read_text())
        for mode in ("eager", "cinn")
    ]
    for key in (
        "steps",
        "seed",
        "learning_rate",
        "source",
        "checkpoint_sha256",
        "input_sha256",
        "model_config_sha256",
        "paddle_version",
        "cuda_version",
        "gpu",
        "tf32_override",
        "parameter_count",
        "input_atoms",
        "input_edges",
    ):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"Unpaired metadata: {key}")
    checks = {}
    for filename in ("inference.npz", "gradients.npz", "parameters.npz"):
        with np.load(args.output / "eager" / filename) as left, np.load(
            args.output / "cinn" / filename
        ) as right:
            if set(left.files) != set(right.files):
                raise ValueError("Comparison keys differ")
            tensors = {}
            for key in left.files:
                a, b = left[key], right[key]
                passed = (
                    a.shape == b.shape
                    and bool(np.isfinite(a).all() and np.isfinite(b).all())
                    and bool(np.allclose(a, b, rtol=args.rtol, atol=args.atol))
                )
                tensors[key] = {
                    "passed": passed,
                    "shape": list(a.shape),
                    "max_abs": float(np.max(np.abs(a - b))),
                }
            checks[filename] = {
                "passed": all(row["passed"] for row in tensors.values()),
                "tensors": tensors,
            }
    curves = []
    for mode in ("eager", "cinn"):
        curve = [
            json.loads(line)
            for line in (args.output / mode / "loss.jsonl").read_text().splitlines()
        ]
        if [row["step"] for row in curve] != list(range(1, args.steps + 1)):
            raise ValueError("Non-continuous loss log")
        curves.append(np.array([row["loss"] for row in curve]))
    checks["loss_curve"] = {
        "passed": bool(
            np.isfinite(curves).all()
            and np.allclose(*curves, rtol=args.rtol, atol=args.atol)
        ),
        "max_abs": float(np.max(np.abs(curves[0] - curves[1]))),
    }
    checks["actual_cinn_execution"] = {
        "passed": all(value > 0 for value in reports[1]["cinn_executions"].values()),
        "counts": reports[1]["cinn_executions"],
    }
    passed = all(row["passed"] for row in checks.values())
    save(
        args.output / "comparison.json",
        {
            "passed": passed,
            "rtol": args.rtol,
            "atol": args.atol,
            "steps": args.steps,
            "checks": checks,
            "source": reports[0]["source"],
            "full_array_comparison": True,
            "scope": "Fixed real sample, full configured Paddle UMA checkpoint, "
            "FP32 SGD; not full-dataset precision or acceleration acceptance",
        },
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "checks": {key: row["passed"] for key, row in checks.items()},
            }
        ),
        flush=True,
    )
    if not passed:
        raise SystemExit("Backend comparison failed; keep diagnostics local")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", choices=("oc20", "omat24"), default="oc20")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--backend", choices=("eager", "cinn"))
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-5)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.steps < 2 or args.runs < 1 or args.warmup < 0:
        parser.error("Require steps>=2, runs>=1 and warmup>=0")
    if args.compare_only:
        compare(args)
    elif args.worker:
        worker(args)
    else:
        if not args.output.exists():
            if not args.config or not args.checkpoint:
                parser.error("A new output needs --config and --checkpoint")
            args.output.mkdir(parents=True)
            prepare(args)
        elif not args.backend:
            raise FileExistsError(
                "Use a new output directory or --backend to resume a missing backend"
            )
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "NVIDIA_TF32_OVERRIDE": "0",
            "FLAGS_cublas_allow_tf32": "0",
            "FLAGS_cudnn_allow_tf32": "0",
        }
        for backend in [args.backend] if args.backend else ["eager", "cinn"]:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--backend",
                backend,
                "--output",
                str(args.output),
                "--steps",
                str(args.steps),
                "--warmup",
                str(args.warmup),
                "--runs",
                str(args.runs),
                "--seed",
                str(args.seed),
                "--learning-rate",
                str(args.learning_rate),
            ]
            with (args.output / f"{backend}.log").open("x") as log:
                subprocess.run(
                    command,
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        if not args.backend:
            compare(args)


if __name__ == "__main__":
    main()
