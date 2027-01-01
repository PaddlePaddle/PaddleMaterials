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

"""Batch paired eager/CINN training and labelled inference benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from accuracy_report import compare_values
from accuracy_report import read_record
from accuracy_report import validate_record
from accuracy_report import write_report
from common import enumerate_registered_cases
from common import execution_overrides
from common import mlip_train_overrides
from common import supported_models

ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("benchmark_config.py")
MANIFEST = Path(__file__).with_name("cases.json")


def load_cases(path: Path) -> list[dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if "requested_models" in manifest:
        missing = set(manifest["requested_models"]) - {
            case.get("name") for case in cases
        }
        if missing:
            raise ValueError(
                "Incomplete training manifest; missing: " + ", ".join(sorted(missing))
            )
    if not isinstance(cases, list) or not cases:
        raise ValueError("Manifest cases must be a nonempty list")
    names = set()
    for case in cases:
        name = case.get("name", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in names:
            raise ValueError(f"Invalid or duplicate case name: {name!r}")
        names.add(name)
        registered = case.get("registered_model")
        if registered and registered not in supported_models():
            raise ValueError(f"Unknown CINN registered weight: {registered}")
        if case.get("config"):
            config = Path(case["config"])
            config = config if config.is_absolute() else ROOT / config
            if not config.is_file():
                raise ValueError(f"Missing case config: {config}")
            case["config"] = str(config.resolve())
        elif registered:
            # A registered package may itself provide the complete workflow.
            # Preserve this model even when no local training YAML exists.
            case["config"] = None
        else:
            raise ValueError(f"Case requires a config or registered_model: {name}")
        modes = case.setdefault("modes", ["train", "infer"])
        if not modes or not set(modes) <= {"train", "infer"}:
            raise ValueError(f"Invalid modes for {name}")
        overrides = case.setdefault("overrides", [])
        if not isinstance(overrides, list) or not all(
            isinstance(x, str) for x in overrides
        ):
            raise ValueError(f"overrides must be a list of dotlist strings: {name}")
        if case.get("checkpoint"):
            checkpoint = Path(case["checkpoint"])
            checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
            if not checkpoint.is_file():
                raise ValueError(f"Missing checkpoint: {checkpoint}")
            case["checkpoint"] = str(checkpoint.resolve())
    return cases


def valid_result(path: Path, case: str, mode: str, backend: str, run_id: str) -> bool:
    record = read_record(path)
    try:
        validate_record(record)
        if record.get("comparison_kind") == "sample_output_parity":
            groups = ("sample_outputs",)
        else:
            if not record.get("loss", {}).get("loss"):
                return False
            if mode == "infer" and not record.get("metric"):
                return False
            groups = ("loss", "metric") if mode == "infer" else ("loss",)
        for group in groups:
            values = record.get(group, {})
            if not compare_values(values, values, record["repeats"], 0, 0)["passed"]:
                return False
        return all(
            record.get(k) == v
            for k, v in {
                "case": case,
                "mode": mode,
                "backend": backend,
                "run_id": run_id,
            }.items()
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def source_identity() -> str:
    digest = hashlib.sha256()
    # Include uncommitted source changes as well as the revision. Dataset and
    # checkpoint contents are checked by the worker's actual input/state hashes.
    for command in (
        ["git", "rev-parse", "HEAD"],
        ["git", "diff", "HEAD", "--", "ppmat", "benchmark/cinn"],
    ):
        process = subprocess.run(command, cwd=ROOT, capture_output=True, check=False)
        digest.update(process.stdout)
    paths = list(Path(__file__).parent.glob("*.py")) + list(
        (ROOT / "ppmat").rglob("*.py")
    )
    for path in sorted(paths):
        digest.update(
            str(path.relative_to(ROOT)).encode()
            if ROOT in path.parents
            else path.name.encode()
        )
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_worker(request: dict, path: Path, gpu: str, timeout: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    request_path = path.with_suffix(".request.json")
    stage_path = path.with_suffix(".stage.json")
    stage_path.unlink(missing_ok=True)
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED=str(request["seed"]))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    failure = None
    child_exit_failure = False
    try:
        with path.with_suffix(".log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(WORKER),
                    "--request",
                    str(request_path),
                    "--output",
                    str(path),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout)
                if returncode:
                    child_exit_failure = True
                    failure = (
                        f"Worker exited with code {returncode}; "
                        f"see {path.with_suffix('.log')}"
                    )
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                failure = f"Worker timed out after {timeout} seconds"
    except OSError as error:
        failure = str(error)
    if failure:
        record = read_record(path) if path.exists() else {}
        if stage_path.is_file():
            stage = read_record(stage_path)
            if isinstance(stage.get("stage"), str):
                record["failed_stage"] = stage["stage"]
            if stage.get("capture_method") in {"eager", "ast", "sot"}:
                record["capture_method"] = stage["capture_method"]
        if (
            child_exit_failure
            and record.get("status") == "unconfigured"
            and isinstance(record.get("error"), str)
            and record["error"]
            and all(
                record.get(key) == request[key]
                for key in ("case", "mode", "backend", "run_id")
            )
        ):
            return
        for key in ("registered_model", "full_train_epoch", "train_samples"):
            if key in request:
                record[key] = request[key]
        record.update(
            case=request["case"],
            mode=request["mode"],
            backend=request["backend"],
            run_id=request["run_id"],
            status="failed",
            error=record.get("error", failure),
        )
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def run_pair(job: dict, output: Path, gpu: str, resume: bool, timeout: float):
    for backend in ("eager", "cinn"):
        request = dict(job, backend=backend)
        path = output / job["case"] / job["mode"] / f"{backend}.json"
        # A resumed pair must stay on the GPU used for the previous result.
        reusable = resume and valid_result(
            path, job["case"], job["mode"], backend, job["run_id"]
        )
        reusable = reusable and read_record(path).get("cuda_visible_devices") == gpu
        if not reusable:
            run_worker(request, path, gpu, timeout)
        status = read_record(path).get("status", "failed")
        print(
            f"[{job['case']}/{job['mode']}/{backend}] {status} gpu={gpu}"
            + (" (resumed)" if reusable else ""),
            flush=True,
        )


def run_group(jobs, output, gpu_queue, resume, timeout):
    """Serialize a package's modes: production loading re-extracts its archive."""
    gpu = gpu_queue.get()
    try:
        for job in jobs:
            run_pair(job, output, gpu, resume, timeout)
    finally:
        gpu_queue.put(gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path)
    source.add_argument("--preset", choices=("representative",))
    parser.add_argument("--cases", "--models", dest="cases", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=("train", "infer"), default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--mlip-train-capture",
        choices=("ast", "sot"),
        help="Select capture for CHGNet, MatterSim and SphereNet MD17 training",
    )
    parser.add_argument(
        "--cache-root", type=Path, help="Private per-case package extraction root"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Maximum real batches per pass (no cycling)",
    )
    parser.add_argument(
        "--full-train-epoch",
        action="store_true",
        help="Run a single cold, streaming epoch over each manifest training split",
    )
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Additional warm passes after the first pass",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval-split", choices=("val", "test"), default="val")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="OmegaConf key=value override; repeatable",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if args.full_train_epoch:
        if not args.manifest or args.modes not in (None, ["train"]):
            parser.error("--full-train-epoch requires --manifest and train mode")
        if any(v is not None for v in (args.steps, args.repeats, args.warmup)):
            parser.error(
                "--steps/--repeats/--warmup apply only to the fixed-batch benchmark"
            )
        args.modes, args.steps, args.repeats, args.warmup = ["train"], None, 1, 0
    else:
        args.modes = args.modes or ["train", "infer"]
        args.steps = 10 if args.steps is None else args.steps
        args.repeats = 3 if args.repeats is None else args.repeats
        args.warmup = 1 if args.warmup is None else args.warmup
    if (
        (args.steps is not None and args.steps < 1)
        or args.repeats < 1
        or args.warmup < 0
    ):
        parser.error("steps/repeats must be positive and warmup nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if any(not math.isfinite(t) or t < 0 for t in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    gpus = list(dict.fromkeys(g.strip() for g in args.gpus.split(",") if g.strip()))
    if not gpus:
        parser.error("--gpus must contain at least one device")
    if args.manifest is not None:
        cases = load_cases(args.manifest)
    elif args.preset == "representative":
        cases = load_cases(MANIFEST)
    else:
        cases = enumerate_registered_cases()
    if args.cases:
        unknown = set(args.cases) - {case["name"] for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = [case for case in cases if case["name"] in args.cases]
    if args.list_models:
        print("\n".join(case["name"] for case in cases))
        return
    identity = source_identity()
    jobs = []
    for case in cases:
        for mode in dict.fromkeys(args.modes):
            if mode not in case["modes"]:
                continue
            job = dict(case)
            job.pop("name")
            job.pop("modes")
            job.update(
                case=case["name"],
                mode=mode,
                steps=args.steps,
                repeats=args.repeats,
                warmup=args.warmup,
                seed=args.seed,
                eval_split=case.get("eval_split", args.eval_split),
                source_identity=identity,
            )
            if args.full_train_epoch:
                if (
                    type(case.get("train_samples")) is not int
                    or case["train_samples"] < 1
                ):
                    parser.error(
                        f"{case['name']}: expected positive train_samples in manifest"
                    )
                job["full_train_epoch"] = True
            if args.cache_root is not None:
                job["cache_root"] = str(args.cache_root.expanduser().resolve())
            # Select the same capture policy for both backend requests before
            # hashing the shared workflow. Explicit experiments still win.
            try:
                overrides = mlip_train_overrides(
                    case.get("registered_model"),
                    mode,
                    args.mlip_train_capture,
                    case["overrides"] + args.override,
                )
            except ValueError as error:
                parser.error(str(error))
            job["overrides"] = [
                value
                for value in execution_overrides(
                    case.get("registered_model", case["name"]),
                    "cinn",
                    overrides,
                )
                if value.partition("=")[0].strip() != "Execution.backend"
            ]
            job["config_file_hash"] = (
                hashlib.sha256(Path(case["config"]).read_bytes()).hexdigest()
                if case.get("config")
                else None
            )
            job["run_id"] = hashlib.sha256(
                json.dumps(job, sort_keys=True).encode()
            ).hexdigest()
            jobs.append(job)
    if not jobs:
        parser.error("No cases support the selected modes")
    if args.dry_run:
        print(
            json.dumps(
                [dict(job, backends=["eager", "cinn"]) for job in jobs], indent=2
            )
        )
        return
    default_name = "cinn_full_train_epoch" if args.full_train_epoch else "cinn_accuracy"
    output = (args.output_dir or ROOT / "output" / default_name).resolve()
    selection = output / "selection.json"
    if selection.is_file() and any(
        bool(job.get("full_train_epoch")) != args.full_train_epoch
        for job in json.loads(selection.read_text(encoding="utf-8"))
    ):
        parser.error(
            "Use separate output directories for full-epoch and fixed-batch runs"
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    gpu_queue = queue.Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)
    groups = {}
    for job in jobs:
        groups.setdefault(job.get("registered_model", job["case"]), []).append(job)
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [
            executor.submit(
                run_group, group, output, gpu_queue, args.resume, args.timeout
            )
            for group in groups.values()
        ]
        for future in futures:
            future.result()
    summary = write_report(
        output, [(job["case"], job["mode"]) for job in jobs], args.atol, args.rtol
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    raise SystemExit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()
