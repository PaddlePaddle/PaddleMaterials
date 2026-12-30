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

# Adapted from PaddleScience PRs #1276 and #1279 (test/cinn/run_cinn_test.py).
# PaddleMaterials supplies the graph batches and model-owned runtime boundaries.

"""Compare dynamic and CINN execution on identical synthetic batches and weights.

Compare losses step by step for 500 updates by default. Steps 400-500 determine
accuracy: at most 10 differences may exceed 1e-2. Use --window 1,500 to judge
the entire run.

Usage:
    python benchmark/cinn/run_synthetic.py --list
    python benchmark/cinn/run_synthetic.py                         # all cases, GPU 0
    python benchmark/cinn/run_synthetic.py --cases megnet,chgnet --devices 0,1
    python benchmark/cinn/run_synthetic.py --cases diffcsp --stages train --iters 500
    python benchmark/cinn/run_synthetic.py --iters 50 --warmup 10 --stages infer
    python benchmark/cinn/run_synthetic.py --cases sfin --output-dir run --reuse-inputs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.cinn import synthetic_cases as cases  # noqa: E402

RESULT_PREFIX = "[CINN_TEST_RESULT] "
SEED = 2024
COMPILER_ENV_KEYS = (
    "FLAGS_prim_enable_dynamic",
    "FLAGS_prim_all",
    "FLAGS_use_cinn",
    "FLAGS_print_ir",
)
CINN_ENV = {
    "FLAGS_prim_enable_dynamic": "true",
    "FLAGS_prim_all": "true",
    "FLAGS_use_cinn": "true",
    "FLAGS_print_ir": "False",
}
STAGES = ("infer", "train")


def list_cases():
    return sorted(cases.CASES)


def save_batch(case_name, model, work_dir):
    """Save graph order, time steps and noise once for both modes."""
    batch = cases.build_batch(case_name, SEED, cases.BATCH_SIZE, cases.NUM_ATOMS)
    cases.precompute(case_name, model, batch)
    if "graph" in batch:
        batch.pop("graph").dump(str(work_dir / "graph"))
    np.savez(work_dir / "batch.npz", **batch)


def load_batch(case_name, work_dir):
    import paddle

    with np.load(work_dir / "batch.npz") as arrays:
        batch = {key: paddle.to_tensor(array) for key, array in arrays.items()}
    if case_name in cases.DIFFUSION:
        return cases.prepare_batch(case_name, batch)
    if case_name != "sfin":
        import pgl

        batch["graph"] = pgl.Graph.load(
            str(work_dir / "graph"), mmap_mode=None
        ).tensor()
    return batch


def check_boundaries(case_name, model, mode):
    if model.execution_backend == "cinn":
        for name in cases.boundaries(case_name):
            key = ("cinn", mode, name)
            if key not in model._runtime_cache:
                raise RuntimeError(f"Missing CINN runtime boundary: {key}")


def disable_dropout(model):
    """Dropout draws differ between dynamic and static mode, which would mask
    real numeric differences, so every nn.Dropout* layer is set to p=0."""
    import paddle

    dropout_types = (
        paddle.nn.Dropout,
        paddle.nn.Dropout2D,
        paddle.nn.Dropout3D,
        paddle.nn.AlphaDropout,
    )
    count = 0
    for layer in model.sublayers(include_self=True):
        if isinstance(layer, dropout_types):
            layer.p = 0.0
            count += 1
    return count


def timed_loop(step_fn, total_iters, mode, stage):
    import paddle

    times, values = [], []
    synchronize = paddle.get_device() != "cpu"
    for step in range(total_iters):
        start = time.perf_counter()
        value = step_fn()
        if synchronize:
            paddle.device.synchronize()
        times.append(time.perf_counter() - start)
        values.append(value)
        print(
            f"[{mode}/{stage}] iter {step + 1}/{total_iters} time {times[-1]:.5f}s",
            flush=True,
        )
    return times, values


def time_stats(times, warmup):
    steady = times[warmup:]
    return {
        "first_iter_seconds": times[0],
        "steady_mean_seconds": statistics.mean(steady),
        "steady_median_seconds": statistics.median(steady),
        "steady_stdev_seconds": statistics.stdev(steady) if len(steady) > 1 else 0.0,
    }


def worker(case_name, mode, stages, iters, warmup, work_dir, reuse_inputs=False):
    """Run one model through its own compilation boundaries in a fresh process."""
    import paddle

    paddle.seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    build_start = time.perf_counter()
    model = cases.build_model(case_name, "eager" if mode == "dynamic" else "cinn")
    model.validate_execution_backend()
    dropout_layers = disable_dropout(model)
    init_path = work_dir / "init.pdparams"
    if mode == "dynamic" and not reuse_inputs:
        save_batch(case_name, model, work_dir)
        paddle.save(model.state_dict(), str(init_path))
    else:
        missing, unexpected = model.set_state_dict(paddle.load(str(init_path)))
        if missing or unexpected:
            raise ValueError(f"Incompatible initial state: {missing=}, {unexpected=}")
    batch = load_batch(case_name, work_dir)
    result = {
        "case": case_name,
        "mode": mode,
        "batch_size": cases.BATCH_SIZE,
        "num_params": int(sum(int(np.prod(p.shape)) for p in model.parameters())),
        "dropout_layers_disabled": dropout_layers,
        "build_seconds": time.perf_counter() - build_start,
    }
    total_iters = iters + warmup

    if "infer" in stages:
        model.eval()
        last = {}

        def infer_step():
            # The model controls no_grad because force prediction needs derivatives.
            last["out"] = cases.predict(case_name, model, batch)

        times, _ = timed_loop(infer_step, total_iters, mode, "infer")
        check_boundaries(case_name, model, "eval")
        np.savez(
            work_dir / f"infer_{mode}.npz",
            **{
                f"out.{k}": v.astype("float32").numpy()
                for k, v in last.pop("out").items()
            },
        )
        result["infer"] = time_stats(times, warmup)

    if "train" in stages:
        model.set_state_dict(paddle.load(str(init_path)))
        if "infer" in stages:
            # Force models can change the input coordinates' gradient state in place.
            batch = load_batch(case_name, work_dir)
        cases.prepare_training(case_name)
        model.train()
        optimizer = paddle.optimizer.Adam(
            learning_rate=1e-3, parameters=model.parameters()
        )

        def train_step():
            loss = cases.training_loss(case_name, model, batch)
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            if case_name == "mattersim":
                batch["graph"].node_feat["cart_coords"].clear_gradient()
            return float(loss)

        times, losses = timed_loop(train_step, total_iters, mode, "train")
        check_boundaries(case_name, model, "train")
        result["train"] = {**time_stats(times, warmup), "losses": losses}

    print(RESULT_PREFIX + json.dumps(result), flush=True)


def make_env(mode, device):
    env = os.environ.copy()
    for key in COMPILER_ENV_KEYS:
        env.pop(key, None)
    # NVIDIA / Iluvatar read CUDA_VISIBLE_DEVICES, Hygon DCU reads HIP_VISIBLE_DEVICES
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    env["HIP_VISIBLE_DEVICES"] = str(device)
    env["PYTHONUNBUFFERED"] = "1"
    if mode == "cinn":
        env.update(CINN_ENV)
    return env


def run_worker(case_name, mode, args, device, work_dir):
    command = [
        args.python,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--cases",
        case_name,
        "--stages",
        ",".join(args.stages),
        "--iters",
        str(args.iters),
        "--warmup",
        str(args.warmup),
        "--work-dir",
        str(work_dir.resolve()),
    ]
    if args.reuse_inputs:
        command.append("--reuse-inputs")
    log_path = work_dir / f"{mode}.log"
    result = None
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(" ".join(command) + "\n")
        log_file.flush()
        try:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=make_env(mode, device),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            return_code = completed.returncode
        except subprocess.TimeoutExpired:
            return_code = "timeout"
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(RESULT_PREFIX):
            result = json.loads(line[len(RESULT_PREFIX) :])
    if return_code != 0 or result is None:
        return None, f"exit={return_code}: {last_error_line(log_path)}"
    result["wall_seconds"] = time.perf_counter() - started
    return result, None


def last_error_line(log_path):
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if "Error" in line or "error" in line:
            return line.strip()[:300]
    return lines[-1].strip()[:300] if lines else "no output"


def loss_diff(ref, out):
    """Use relative error for |dynamic loss| > 1 and absolute error otherwise."""
    return [abs(a - b) / max(1.0, abs(a)) for a, b in zip(ref, out, strict=True)]


def compare_train(ref, out, args):
    # Number updates from the first Adam step, as in PaddleScience and PaddleCFD.
    # Warmup affects timing only. The raw logs retain all warmup + iters losses.
    if len(ref) != len(out) or len(ref) < args.iters:
        return {
            "pass": False,
            "error": f"expected {args.iters} paired steps, got {len(ref)}/{len(out)}",
        }
    if not (np.isfinite(ref).all() and np.isfinite(out).all()):
        return {"pass": False, "error": "non-finite training loss"}

    diffs = loss_diff(ref[: args.iters], out[: args.iters])
    lo, hi = args.window
    window = diffs[lo - 1 : hi]
    outliers = [
        step for step, diff in enumerate(window, start=lo) if diff > args.train_tol
    ]
    return {
        "window": [lo, hi],
        "window_max_diff": max(window),
        "window_mean_diff": float(np.mean(window)),
        "outliers": len(outliers),
        "outlier_steps": outliers[:20],
        "first_loss_diff": diffs[0],
        "final_loss_diff": diffs[-1],
        "loss_diffs": diffs,
        "pass": len(outliers) <= args.max_outliers,
    }


def compare_infer(work_dir):
    with np.load(work_dir / "infer_dynamic.npz") as ref, np.load(
        work_dir / "infer_cinn.npz"
    ) as out:
        if set(ref.files) != set(out.files):
            return {"error": f"output keys differ: {ref.files} vs {out.files}"}
        worst_abs, worst_rel = 0.0, 0.0
        for key in ref.files:
            a, b = ref[key].astype("float64"), out[key].astype("float64")
            if a.shape != b.shape:
                return {"error": f"{key} shape {a.shape} vs {b.shape}"}
            if not np.isfinite(a).all():
                return {"error": f"{key} has non-finite values under dynamic execution"}
            if not np.isfinite(b).all():
                return {"error": f"{key} has non-finite values under CINN"}
            diff = float(np.max(np.abs(a - b))) if a.size else 0.0
            scale = float(np.max(np.abs(a))) if a.size else 0.0
            worst_abs = max(worst_abs, diff)
            worst_rel = max(worst_rel, diff / max(scale, 1e-12))
    return {"max_abs_diff": worst_abs, "max_rel_diff": worst_rel}


def compare_case(dynamic, cinn, work_dir, args):
    """Accuracy and speed verdict per stage."""
    report = {}
    if "infer" in dynamic:
        acc = compare_infer(work_dir)
        acc["pass"] = "error" not in acc and acc["max_rel_diff"] <= args.infer_rtol
        report["infer"] = acc
    if "train" in dynamic:
        report["train"] = compare_train(
            dynamic["train"]["losses"], cinn["train"]["losses"], args
        )
    for stage in report:
        speedup = (
            dynamic[stage]["steady_mean_seconds"] / cinn[stage]["steady_mean_seconds"]
        )
        report[stage].update(
            {
                "dynamic_seconds": dynamic[stage]["steady_mean_seconds"],
                "cinn_seconds": cinn[stage]["steady_mean_seconds"],
                "cinn_first_iter_seconds": cinn[stage]["first_iter_seconds"],
                "speedup": speedup,
            }
        )
    return report


def run_case(case_name, args, devices, out_dir):
    device = devices.get()
    try:
        work_dir = out_dir / case_name
        work_dir.mkdir(parents=True, exist_ok=True)
        summary = {"case": case_name, "device": device}
        dynamic, error = run_worker(case_name, "dynamic", args, device, work_dir)
        if error:
            summary.update(status="CASE_ERROR", error=error)
            return summary
        cinn, error = run_worker(case_name, "cinn", args, device, work_dir)
        if error:
            summary.update(status="CINN_ERROR", error=error)
            return summary
        summary.update(compare_case(dynamic, cinn, work_dir, args))
        stages = [summary[s] for s in args.stages]
        if not all(s["pass"] for s in stages):
            summary["status"] = "ACC_FAIL"
        elif all(s["speedup"] >= 1.0 for s in stages):
            summary["status"] = "PASS"
        else:
            summary["status"] = "SLOWER"
        summary["num_params"] = dynamic["num_params"]
        return summary
    finally:
        devices.put(device)


def fmt_stage(summary, stage):
    s = summary.get(stage)
    if not s:
        return ["-", "-", "-"]
    if "error" in s:
        acc = s["error"]
    elif stage == "infer":
        acc = f"{s['max_rel_diff']:.1e}"
    else:
        acc = f"{s['window_max_diff']:.1e} ({s['outliers']})"
    return [
        acc,
        f"{s['dynamic_seconds'] * 1e3:.2f}/{s['cinn_seconds'] * 1e3:.2f}",
        f"{s['speedup']:.2f}x",
    ]


def write_summary(summaries, out_dir, args):
    # Match the registered workflows without renaming input caches or worker logs.
    report_names = {
        "spherenet": "spherenet_qm9",
        "spherenet_force": "spherenet_md17",
        "sphernet_force": "spherenet_md17",
    }
    summaries = [
        {**s, "case": report_names.get(s["case"], s["case"])}
        for s in summaries
        if s["case"] != "dimenetpp_molecule"
    ]
    header = ["case", "status"]
    for stage in args.stages:
        if stage == "infer":
            acc = "infer rel diff"
        else:
            lo, hi = args.window
            acc = f"train diff {lo}-{hi} max (outliers)"
        header += [acc, f"{stage} ms dyn/cinn", f"{stage} speedup"]
    rows = []
    for s in sorted(summaries, key=lambda x: x["case"]):
        row = [s["case"], s["status"]]
        for stage in args.stages:
            row += fmt_stage(s, stage)
        rows.append(row)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    errors = [s for s in summaries if "error" in s]
    if errors:
        lines += ["", "Errors:"]
        lines += [f"- {s['case']} ({s['status']}): {s['error']}" for s in errors]
    counts = {}
    for s in summaries:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    totals = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    lines += ["", f"Totals: {totals or '0'}"]
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text + "\n", encoding="utf-8")
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "cases": summaries}, f, indent=2)
    print("\n" + text)
    print(f"\nresults: {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", default="all", help="comma separated, or 'all'")
    parser.add_argument("--list", action="store_true", help="list cases and exit")
    parser.add_argument("--stages", default="infer,train", help="infer,train")
    parser.add_argument("--iters", type=int, default=500, help="timed iters per stage")
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="leading iters excluded from timing (compilation lands here)",
    )
    parser.add_argument("--devices", default="0", help="GPU ids, one case per GPU")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per worker")
    parser.add_argument(
        "--infer-rtol", type=float, default=1e-2, help="maximum relative output diff"
    )
    parser.add_argument(
        "--train-tol", type=float, default=1e-2, help="per-step loss diff threshold"
    )
    parser.add_argument(
        "--max-outliers", type=int, default=10, help="allowed outliers in the window"
    )
    parser.add_argument(
        "--window",
        default="400,500",
        help="1-based inclusive steps for train accuracy (default: 400,500)",
    )
    parser.add_argument(
        "--output-dir", help="defaults to benchmark/cinn/outputs/<stamp>"
    )
    parser.add_argument(
        "--reuse-inputs",
        action="store_true",
        help="load <output-dir>/<case>/init.pdparams + batch.npz "
        "instead of regenerating",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--worker", choices=["dynamic", "cinn"], help=argparse.SUPPRESS)
    parser.add_argument("--work-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.stages = [s for s in args.stages.split(",") if s]
    if not set(args.stages) <= set(STAGES):
        parser.error(f"--stages must be a subset of {STAGES}")
    try:
        lo, hi = (int(x) for x in args.window.split(","))
    except ValueError:
        parser.error("--window needs two comma-separated step numbers, e.g. 400,500")
    if not 1 <= lo <= hi:
        parser.error("--window must satisfy 1 <= lo <= hi")
    args.window = (lo, hi)
    if not args.worker and "train" in args.stages and args.iters < hi:
        parser.error(
            f"--iters {args.iters} is below the acceptance window end {hi}; "
            "raise --iters or lower --window"
        )
    if not np.isfinite(args.train_tol) or args.train_tol < 0 or args.max_outliers < 0:
        parser.error("--train-tol and --max-outliers must be finite and non-negative")
    return args


def main():
    args = parse_args()
    if args.worker:
        worker(
            args.cases,
            args.worker,
            args.stages,
            args.iters,
            args.warmup,
            Path(args.work_dir),
            args.reuse_inputs,
        )
        return
    if args.list:
        print("\n".join(list_cases()))
        return
    if args.warmup < 1 or args.iters < 2:
        raise ValueError("need warmup >= 1 and iters >= 2")

    available = list_cases()
    selected = available if args.cases == "all" else args.cases.split(",")
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"unknown cases: {unknown}")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (TEST_DIR / "outputs" / time.strftime("%Y%m%d_%H%M%S"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    devices = queue.Queue()
    device_ids = [d for d in args.devices.split(",") if d]
    for d in device_ids:
        devices.put(d)
    summaries = []
    with concurrent.futures.ThreadPoolExecutor(len(device_ids)) as pool:
        futures = {
            pool.submit(run_case, c, args, devices, out_dir): c for c in selected
        }
        for future in concurrent.futures.as_completed(futures):
            s = future.result()
            summaries.append(s)
            print(
                f"[{len(summaries)}/{len(selected)}] {s['case']}: {s['status']}",
                flush=True,
            )
    write_summary(summaries, out_dir, args)


if __name__ == "__main__":
    main()
