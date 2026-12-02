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

"""Validate and compare paired training/inference benchmark records (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

SCHEMA_VERSION = 1
IDENTITY_FIELDS = (
    "case",
    "mode",
    "run_id",
    "config_hash",
    "initial_state_hash",
    "batch_hash",
    "cuda_visible_devices",
    "paddle_version",
    "source_revision",
    "steps",
    "repeats",
    "warmup",
    "seed",
)
REGISTERED_HASH_FIELDS = (
    "package_config_hash",
    "checkpoint_hash",
    "model_config_hash",
)


def validate_record(record: dict) -> None:
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported or missing result schema")
    if record.get("status") != "passed":
        raise ValueError(record.get("error", "Worker did not pass"))
    if record.get("mode") not in {"train", "infer"}:
        raise ValueError("Invalid mode")
    for key in IDENTITY_FIELDS:
        if key not in record:
            raise ValueError(f"Missing provenance field: {key}")
    if "registered_model" in record:
        if (
            not isinstance(record["registered_model"], str)
            or not record["registered_model"]
        ):
            raise ValueError("Missing or invalid registered_model identity")
        for key in REGISTERED_HASH_FIELDS:
            value = record.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"Missing or invalid registered provenance: {key}")
    if record.get("backend") not in {"eager", "cinn"}:
        raise ValueError("Invalid backend")
    if not isinstance(record["steps"], int) or record["steps"] < 1:
        raise ValueError("No measured batches")
    if not isinstance(record["repeats"], int) or record["repeats"] < 1:
        raise ValueError("No measured repeats")
    times = record.get("warm_seconds", [])
    if len(times) != record["repeats"] or any(
        not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0
        for t in [record.get("first_seconds", 0), *times]
    ):
        raise ValueError("Invalid or incomplete timing samples")
    if record["backend"] == "cinn":
        mode = "train" if record["mode"] == "train" else "eval"
        if not any(
            key.startswith(f"cinn:{mode}:") for key in record.get("runtime_keys", [])
        ):
            raise ValueError("No compiled CINN runtime for the measured mode")


def compare_values(
    eager: dict, cinn: dict, repeats: int, atol: float, rtol: float
) -> dict:
    details = {}
    passed = bool(eager) and eager.keys() == cinn.keys()
    for key in sorted(eager.keys() | cinn.keys()):
        left, right = eager.get(key, []), cinn.get(key, [])
        valid = len(left) == len(right) == repeats
        absolute, relative = [], []
        for a, b in zip(left, right):
            if not all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in (a, b)
            ):
                valid = False
                continue
            diff = abs(b - a)
            absolute.append(diff)
            # Relative error is for display; the combined tolerance below is
            # authoritative, including for zero-valued eager references.
            relative.append(diff / max(abs(a), 1e-30))
            valid = valid and diff <= atol + rtol * abs(a)
        details[key] = {
            "eager": left,
            "cinn": right,
            "passed": valid,
            "max_abs_diff": max(absolute, default=None),
            "max_rel_diff": max(relative, default=None),
        }
        passed = passed and valid
    return {"passed": passed, "details": details}


def compare_pair(
    eager: dict | None, cinn: dict | None, atol: float, rtol: float
) -> dict:
    source = eager or cinn or {}
    row = {
        "case": source.get("case"),
        "mode": source.get("mode"),
        "status": "invalid",
        "eager_status": (eager or {}).get("status"),
        "cinn_status": (cinn or {}).get("status"),
    }
    registered = (eager or {}).get("registered_model") or (cinn or {}).get(
        "registered_model"
    )
    if registered:
        row["registered_model"] = registered
    try:
        if not eager or not cinn:
            raise ValueError("Missing eager or CINN result")
        if eager["backend"] != "eager" or cinn["backend"] != "cinn":
            raise ValueError("Backend identity does not match result path")
        failures = [
            f"{name}: {record.get('error', 'Worker did not pass')}"
            for name, record in (("eager", eager), ("cinn", cinn))
            if record.get("status") not in {"passed", "unconfigured"}
        ]
        if failures:
            raise ValueError("; ".join(failures))
        for key in ("case", "mode", "run_id", "registered_model"):
            if eager.get(key) != cinn.get(key):
                raise ValueError(
                    f"Incomparable {key}: {eager.get(key)!r} != {cinn.get(key)!r}"
                )
        if "unconfigured" in {eager["status"], cinn["status"]}:
            for record in (eager, cinn):
                if record.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError("Unsupported or missing result schema")
                if (
                    not isinstance(record.get("case"), str)
                    or not record["case"]
                    or record.get("mode") not in {"train", "infer"}
                    or not isinstance(record.get("run_id"), str)
                    or not record["run_id"]
                ):
                    raise ValueError("Missing or invalid unconfigured request identity")
                if record["status"] == "unconfigured" and (
                    not isinstance(record.get("error"), str)
                    or not record["error"].strip()
                ):
                    raise ValueError("Unconfigured workflow requires an error reason")
                if record["status"] == "passed":
                    validate_record(record)
            row.update(
                status="unconfigured",
                error="; ".join(
                    f"{name}: {record.get('error', 'Workflow is not configured')}"
                    for name, record in (("eager", eager), ("cinn", cinn))
                    if record["status"] == "unconfigured"
                ),
            )
            return row
        validate_record(eager)
        validate_record(cinn)
        for key in IDENTITY_FIELDS:
            if eager[key] != cinn[key]:
                raise ValueError(f"Incomparable {key}: {eager[key]!r} != {cinn[key]!r}")
        if registered:
            for key in REGISTERED_HASH_FIELDS:
                if eager[key] != cinn[key]:
                    raise ValueError(
                        f"Incomparable {key}: {eager[key]!r} != {cinn[key]!r}"
                    )
        loss = compare_values(
            eager.get("loss", {}), cinn.get("loss", {}), eager["repeats"], atol, rtol
        )
        required = eager["mode"] == "infer"
        metric = (
            compare_values(
                eager.get("metric", {}),
                cinn.get("metric", {}),
                eager["repeats"],
                atol,
                rtol,
            )
            if required
            else {"passed": True, "details": {}}
        )
        loss["passed"] = loss["passed"] and "loss" in eager.get("loss", {})
        valid = loss["passed"] and (metric["passed"] or not required)
        eager_time = statistics.median(eager["warm_seconds"])
        cinn_time = statistics.median(cinn["warm_seconds"])

        def finite_median(values):
            if values and all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in values
            ):
                return statistics.median(values)
            return None

        row.update(
            status="passed" if valid else "accuracy_failed",
            loss_accuracy="passed" if loss["passed"] else "failed",
            metric_accuracy=(
                ("passed" if metric["passed"] else "failed")
                if required
                else "not_required"
            ),
            loss=loss["details"],
            metric=metric["details"] if required else {},
            eager_loss=finite_median(eager.get("loss", {}).get("loss", [])),
            cinn_loss=finite_median(cinn.get("loss", {}).get("loss", [])),
            eager_metric={
                key: finite_median(value["eager"])
                for key, value in metric["details"].items()
            },
            cinn_metric={
                key: finite_median(value["cinn"])
                for key, value in metric["details"].items()
            },
            loss_max_abs_diff=max(
                (
                    x["max_abs_diff"]
                    for x in loss["details"].values()
                    if x["max_abs_diff"] is not None
                ),
                default=None,
            ),
            eager_ms_per_step=eager_time * 1000 / eager["steps"],
            cinn_ms_per_step=cinn_time * 1000 / cinn["steps"],
            eager_first_seconds=eager["first_seconds"],
            cinn_first_seconds=cinn["first_seconds"],
        )
        if valid:
            row["speedup"] = eager_time / cinn_time
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        row["error"] = str(error)
    return row


def read_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise TypeError("Result must be a JSON object")
        return record
    except (OSError, ValueError, TypeError) as error:
        return {"status": "failed", "error": f"{path}: {error}"}


def registered_selection(root: Path) -> list[dict]:
    """Read the authoritative selected jobs when registered weights are present."""
    path = root / "selection.json"
    if not path.exists():
        return []
    try:
        selected = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read benchmark selection: {error}") from error
    if not isinstance(selected, list):
        raise ValueError("Benchmark selection must be a list of jobs")
    if not any(
        isinstance(job, dict) and job.get("registered_model") for job in selected
    ):
        return []
    pairs = set()
    for job in selected:
        if (
            not isinstance(job, dict)
            or not isinstance(job.get("case"), str)
            or not job["case"]
            or job.get("mode") not in {"train", "infer"}
            or (
                job.get("registered_model") is not None
                and (
                    not isinstance(job["registered_model"], str)
                    or not job["registered_model"]
                )
            )
        ):
            raise ValueError("Invalid selected benchmark job")
        pair = (job["case"], job["mode"])
        if pair in pairs:
            raise ValueError(f"Duplicate selected benchmark pair: {pair}")
        pairs.add(pair)
    return selected


def registered_coverage(
    selected: list[dict], rows: list[dict], missing: set[tuple[str, str]]
) -> dict:
    """Keep every requested registered weight and mode, including unavailable ones."""
    by_pair = {(row["case"], row["mode"]): row for row in rows}
    requested = {
        (job["case"], job["mode"]): job
        for job in selected
        if job.get("registered_model")
    }
    weights = sorted({job["registered_model"] for job in requested.values()})
    models = []
    for weight in weights:
        model_rows = [
            by_pair[pair]
            for pair, job in requested.items()
            if job["registered_model"] == weight
        ]
        models.append(
            {
                "registered_model": weight,
                "modes": {row["mode"]: row["status"] for row in model_rows},
                "all_modes_passed": all(
                    row["status"] == "passed" for row in model_rows
                ),
                "has_unconfigured_modes": any(
                    row["status"] == "unconfigured" for row in model_rows
                ),
                "has_successful_execution": any(
                    row["eager_status"] == row["cinn_status"] == "passed"
                    for row in model_rows
                ),
            }
        )
    registered_rows = [by_pair[pair] for pair in requested]
    counts = {
        "passed": sum(row["status"] == "passed" for row in registered_rows),
        "accuracy_failed": sum(
            row["status"] == "accuracy_failed" for row in registered_rows
        ),
        # Invalid pairs include crashes, missing records and incomparable
        # identities; none of these is an observed numerical accuracy failure.
        "execution_failed": sum(row["status"] == "invalid" for row in registered_rows),
        "unconfigured": sum(row["status"] == "unconfigured" for row in registered_rows),
    }
    return {
        "registered_models": len(weights),
        "requested_pairs": len(requested),
        "reported_pairs": len(registered_rows),
        "status_counts": counts,
        "missing_pairs": [
            {
                "case": case,
                "mode": mode,
                "registered_model": requested[(case, mode)]["registered_model"],
            }
            for case, mode in sorted(missing & requested.keys())
        ],
        "models_with_successful_execution": sum(
            model["has_successful_execution"] for model in models
        ),
        "models_with_unconfigured_modes": sum(
            model["has_unconfigured_modes"] for model in models
        ),
        "models_fully_passed": sum(model["all_modes_passed"] for model in models),
        "all_pairs_passed": counts["passed"] == len(requested),
        "models": models,
    }


def write_report(
    root: Path, pairs: list[tuple[str, str]], atol: float, rtol: float
) -> dict:
    selected = registered_selection(root)
    expected = {(job["case"], job["mode"]): job for job in selected}
    # A crashed worker may not leave any backend file. It must still appear in
    # the final matrix, rather than silently reducing registry coverage.
    pairs = list(dict.fromkeys([*pairs, *expected]))
    rows = []
    missing = set()
    for case, mode in pairs:
        directory = root / case / mode
        if not all(
            (directory / f"{backend}.json").is_file() for backend in ("eager", "cinn")
        ):
            missing.add((case, mode))
        eager, cinn = read_record(directory / "eager.json"), read_record(
            directory / "cinn.json"
        )
        registered_model = expected.get((case, mode), {}).get("registered_model")
        for record in (eager, cinn):
            if record.get("status") in {"passed", "unconfigured"} and (
                record.get("case") != case
                or record.get("mode") != mode
                or (
                    registered_model
                    and record.get("registered_model") != registered_model
                )
            ):
                record.update(
                    status="failed",
                    error=(
                        "Case/mode/registered-model identity "
                        "does not match selection/path"
                    ),
                )
        row = compare_pair(eager, cinn, atol, rtol)
        row.update(case=case, mode=mode)
        if registered_model:
            row["registered_model"] = registered_model
        rows.append(row)
    summary = {
        "atol": atol,
        "rtol": rtol,
        "pairs": len(rows),
        "passed": sum(row["status"] == "passed" for row in rows),
        "failed": sum(row["status"] != "passed" for row in rows),
        "results": rows,
    }
    if selected:
        summary["coverage"] = registered_coverage(selected, rows, missing)
    root.mkdir(parents=True, exist_ok=True)
    (root / "comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    fields = (
        "case",
        "registered_model",
        "mode",
        "status",
        "loss_accuracy",
        "metric_accuracy",
        "eager_loss",
        "cinn_loss",
        "eager_metric",
        "cinn_metric",
        "loss_max_abs_diff",
        "eager_ms_per_step",
        "cinn_ms_per_step",
        "speedup",
        "eager_first_seconds",
        "cinn_first_seconds",
        "error",
    )
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {
                key: (
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, dict)
                    else value
                )
                for key, value in row.items()
            }
            for row in rows
        )
    lines = [
        "# CINN accuracy and performance comparison",
        "",
        f"Tolerance: abs(CINN - eager) <= {atol} + {rtol} * abs(eager).",
        "",
        "Speedup = eager / CINN median warm time. Only accuracy-passed rows qualify.",
        "",
        "| Case | Mode | Status | Loss check | Metric check | Eager loss | CINN loss |"
        " Eager ms/batch | CINN ms/batch | Speedup |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if selected:
        coverage = summary["coverage"]
        lines[6:6] = [
            f"Registered coverage: {coverage['registered_models']} weights, "
            f"{coverage['requested_pairs']} requested model/mode pairs; "
            f"{coverage['status_counts']['unconfigured']} unconfigured, "
            f"{coverage['status_counts']['execution_failed']} "
            "invalid/execution failures.",
            "",
        ]
    for row in rows:
        values = [
            row.get(k, "-")
            for k in (
                "case",
                "mode",
                "status",
                "loss_accuracy",
                "metric_accuracy",
                "eager_loss",
                "cinn_loss",
                "eager_ms_per_step",
                "cinn_ms_per_step",
                "speedup",
            )
        ]
        lines.append(
            "| "
            + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in values)
            + " |"
        )
        if row.get("error"):
            lines.append(f"\n{row['case']}/{row['mode']}: {row['error']}\n")
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if any(not math.isfinite(t) or t < 0 for t in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    selected = registered_selection(args.root)
    pairs = (
        [(job["case"], job["mode"]) for job in selected]
        if selected
        else sorted(
            {
                (p.parent.parent.name, p.parent.name)
                for p in args.root.glob("*/*/*.json")
                if p.stem in {"eager", "cinn"}
            }
        )
    )
    if not pairs:
        parser.error("No benchmark result pairs found")
    summary = write_report(args.root, pairs, args.atol, args.rtol)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    raise SystemExit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()
