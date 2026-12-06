"""Collect per-update training losses and raw inference artifacts for GPWNO weights."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(args):
    import paddle
    from pymatgen.core import Lattice
    from pymatgen.core import Structure

    from ppmat.datasets.build_grid import BuildGrid
    from ppmat.predictor import FieldPredictor
    from ppmat.utils.execution import configure_execution_backend

    paddle.set_device("gpu:0")
    paddle.seed(args.seed)
    package = args.package.resolve()
    name = package.name
    config = package / f"{name}.yaml"
    checkpoint = package / "checkpoints/best.pdparams"
    predictor = FieldPredictor(
        config_path=str(config),
        checkpoint_path=str(checkpoint),
        device="gpu:0",
        config_overrides=["Execution.backend=eager"],
    )
    model = predictor.model
    with np.load(args.output / "input.npz") as fixture:
        positions = fixture["positions"]
        cell = fixture["cell"]
        grid_origin = fixture["grid_origin"]
        grid_shape = fixture["grid_shape"].tolist()
        voxel_vectors = fixture["voxel_vectors"]
    structure = Structure(
        Lattice(cell), ["C", "H", "H", "H"], positions, coords_are_cartesian=True
    )
    grid = BuildGrid(format="array")(
        {"shape": grid_shape, "origin": grid_origin, "voxel_vectors": voxel_vectors}
    )
    data = {
        "graph": predictor.graph_converter_fn.from_structure(structure),
        "grid_coord": paddle.to_tensor(
            grid.cartesian_coordinates(), dtype="float32"
        ).reshape([1, -1, 3]),
        "info": {
            "cell": paddle.to_tensor(grid.cell_vectors, dtype="float32").reshape(
                [1, 3, 3]
            )
        },
    }
    if predictor.transforms is not None:
        data = predictor.transforms(data)
    configure_execution_backend(model, args.backend, owner="GPWNOBenchmark")
    model.eval()
    destination = args.output / args.backend
    timings = []
    with paddle.no_grad():
        for index in range(args.infer_warmup + args.infer_runs):
            paddle.device.synchronize()
            start = time.perf_counter()
            prediction = model(data, return_loss=False)["pred_dict"]["density"]
            paddle.device.synchronize()
            if index >= args.infer_warmup:
                timings.append(time.perf_counter() - start)
        values = prediction.numpy()
        if args.backend == "cinn":

            def save_trace(profiler):
                profiler.export(
                    str(destination / "execution.paddle_trace.json"), "json"
                )

            with paddle.profiler.Profiler(
                targets=[
                    paddle.profiler.ProfilerTarget.CPU,
                    paddle.profiler.ProfilerTarget.GPU,
                ],
                on_trace_ready=save_trace,
            ):
                model(data, return_loss=False)
                paddle.device.synchronize()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite predictions")
    np.savez_compressed(destination / "predictions.npz", density=values)
    label_path = args.output / "target.npy"
    if args.backend == "eager":
        np.save(label_path, values + np.float32(0.01))
    data[model.target_name] = paddle.to_tensor(np.load(label_path, allow_pickle=False))
    model.train()
    optimizer_params = dict(predictor.config["Optimizer"]["__init_params__"])
    lr_config = optimizer_params.pop("lr")
    learning_rate = float(
        lr_config
        if isinstance(lr_config, (float, int))
        else lr_config["__init_params__"]["learning_rate"]
    )
    if args.learning_rate is not None:
        learning_rate = args.learning_rate
    if args.optimizer == "sgd":
        learning_rate = args.learning_rate if args.learning_rate is not None else 1e-3
        optimizer_params = {}
        optimizer = paddle.optimizer.SGD(
            learning_rate=learning_rate, parameters=model.parameters()
        )
    else:
        optimizer = paddle.optimizer.Adam(
            learning_rate=learning_rate,
            parameters=model.parameters(),
            **optimizer_params,
        )
    losses, durations = [], []
    with (destination / "loss.jsonl").open("w") as handle:
        for step in range(1, args.steps + 1):
            paddle.device.synchronize()
            start = time.perf_counter()
            loss = model(data)["loss_dict"]["loss"]
            loss.backward()
            if step == 1:
                gradients = {
                    name: p.grad.numpy().copy()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                }
                if not gradients or not all(
                    np.isfinite(value).all() for value in gradients.values()
                ):
                    raise ValueError("Missing or non-finite gradients")
                np.savez_compressed(destination / "gradients.npz", **gradients)
            optimizer.step()
            optimizer.clear_grad()
            paddle.device.synchronize()
            seconds = time.perf_counter() - start
            value = float(loss)
            if not np.isfinite(value):
                raise ValueError(f"Non-finite loss at step {step}")
            losses.append(value)
            durations.append(seconds)
            handle.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": value,
                        "seconds": seconds,
                        "backend": args.backend,
                    }
                )
                + "\n"
            )
            handle.flush()
    state = {name: value.numpy() for name, value in model.state_dict().items()}
    if not all(np.isfinite(value).all() for value in state.values()):
        raise ValueError("Non-finite model state")
    np.savez_compressed(destination / "parameters.npz", **state)
    compile_executions = 0
    if args.backend == "cinn":
        events = json.loads((destination / "execution.paddle_trace.json").read_text())[
            "traceEvents"
        ]
        compile_executions = sum(
            "cinn_jit" in event.get("name", "").lower()
            and event.get("cat") == "Operator"
            for event in events
        )
        if not compile_executions:
            raise RuntimeError("No CINN operator execution in trace")
    report = {
        "model": name,
        "backend": args.backend,
        "steps": args.steps,
        "training_losses": losses,
        "training_seconds": durations,
        "train_median_ms_after_warmup": statistics.median(
            durations[args.train_warmup :]
        )
        * 1000,
        "infer_median_ms": statistics.median(timings) * 1000,
        "infer_step_seconds": timings,
        "optimizer": {
            "name": args.optimizer,
            "fixed_learning_rate": learning_rate,
            **optimizer_params,
        },
        "checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(config),
        "model_source_sha256": sha256(
            Path(__file__).resolve().parents[2] / "ppmat/models/gpwno/GPWNO.py"
        ),
        "input_sha256": sha256(args.output / "input.npz"),
        "target_sha256": sha256(label_path),
        "seed": args.seed,
        "dtype": "float32",
        "paddle_version": paddle.__version__,
        "gpu": paddle.device.cuda.get_device_name(),
        "cinn_operator_executions_in_trace": compile_executions,
        "scope": (
            "Released-size model and real checkpoint; synthetic four-atom structure "
            "and 64 query points; fixed initial eager density + 0.01 target; "
            "not dataset convergence"
        ),
        "compiled_scope": (
            "SOT full_graph=False; FFT spectral convolutions remain eager"
        ),
    }
    (destination / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"model": name, "backend": args.backend, "steps": len(losses)}),
        flush=True,
    )


def compare(args):
    result = {"passed": True, "rtol": 2e-3, "atol": 2e-6, "comparisons": {}}
    reports = {
        name: json.loads((args.output / name / "result.json").read_text())
        for name in ("eager", "cinn")
    }
    for key in (
        "checkpoint_sha256",
        "config_sha256",
        "model_source_sha256",
        "input_sha256",
        "target_sha256",
    ):
        if reports["eager"][key] != reports["cinn"][key]:
            raise ValueError(f"Mismatched {key}")
    for name in ("predictions", "gradients", "parameters"):
        passed, max_diff = True, 0.0
        with np.load(args.output / f"eager/{name}.npz") as left, np.load(
            args.output / f"cinn/{name}.npz"
        ) as right:
            if set(left.files) != set(right.files):
                raise ValueError(f"Mismatched {name} keys")
            for key in left.files:
                passed = passed and bool(
                    np.allclose(left[key], right[key], rtol=2e-3, atol=2e-6)
                )
                max_diff = max(
                    max_diff,
                    float(
                        np.abs(
                            left[key].astype("float64") - right[key].astype("float64")
                        ).max(initial=0.0)
                    ),
                )
        result["comparisons"][name] = {"passed": passed, "max_abs_diff": max_diff}
        result["passed"] = result["passed"] and passed
    loss_match = bool(
        np.allclose(
            reports["eager"]["training_losses"],
            reports["cinn"]["training_losses"],
            rtol=2e-3,
            atol=2e-6,
        )
    )
    result.update(
        losses_match=loss_match, steps=args.steps, scope=reports["eager"]["scope"]
    )
    result["passed"] = result["passed"] and loss_match
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit("GPWNO comparison failed; preserve artifacts for review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package",
        type=Path,
        required=True,
        help=(
            "Extracted package directory containing matching YAML "
            "and checkpoints/best.pdparams"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("eager", "cinn"))
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Recheck already saved artifacts without rerunning GPU workers",
    )
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--train-warmup", type=int, default=6)
    parser.add_argument("--infer-warmup", type=int, default=2)
    parser.add_argument("--infer-runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.package = args.package.resolve()
    if (
        min(args.steps, args.infer_warmup, args.infer_runs) < 1
        or not 0 <= args.train_warmup < args.steps
    ):
        parser.error("Positive step counts and train-warmup < steps are required")
    if args.compare_only:
        compare(args)
        return
    if args.backend:
        worker(args)
        return
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    np.savez(
        args.output / "input.npz",
        positions=np.asarray(
            [[0, 0.3, 0.4], [1.1, 0.3, 0.4], [0.2, 1.2, 0.4], [0.3, 0.4, 1.3]],
            dtype="float32",
        ),
        cell=np.eye(3) * 4,
        grid_origin=np.asarray([0.1, 0.2, 0.3]),
        grid_shape=np.asarray([4, 4, 4]),
        voxel_vectors=np.eye(3),
    )
    for backend in ("eager", "cinn"):
        destination = args.output / backend
        destination.mkdir()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--backend",
            backend,
        ]
        with (destination / "run.log").open("w") as handle:
            process = subprocess.run(
                command,
                env=dict(
                    os.environ,
                    NVIDIA_TF32_OVERRIDE="0",
                    FLAGS_allocator_strategy="auto_growth",
                ),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        if process.returncode:
            raise SystemExit(f"{backend} failed; inspect {destination / 'run.log'}")
    compare(args)


if __name__ == "__main__":
    main()
