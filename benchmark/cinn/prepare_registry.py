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

"""Build the full CINN accuracy manifest from registered training workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

if __package__:
    from .common import ROOT
    from .common import enumerate_registered_cases
    from .common import requires_full_graph
else:
    from common import ROOT
    from common import enumerate_registered_cases
    from common import requires_full_graph


# Paths produced by prepare_inputs, relative to the user's input directory.
INPUT_FILES = {
    "MPTrjDataset": "mptrj/{split}.json",
    "MP2018Dataset": "mp2018_{target}/{split}.json",
    "MP2024Dataset": "mp2024_{target}/mp2024_{split}.txt",
    "QM9Dataset": "qm9_{target}/{split}.csv",
    "MD17Dataset": "md17/{molecule}/{split}.npz",
    "MSDnmrDataset": "diffnmr/{split}.csv",
    "HighLevelWaterDataset": "potential/{split}.xyz",
    "MP20Dataset": "mp20_{target}/{split}.csv",
    "MP20MatterGenDataset": "mp20cs_{target}/{split}.csv",
    "AlexMP20MatterGenDataset": "alex_mp20_{target}/{split}.csv",
    "JarvisDataset": "jarvis_{model}",
}
SAMPLE_SIZE = 8


def dataset_options(model, node, split, work):
    kind = node["__class_name__"]
    params = node["__init_params__"]
    cache = work / "case_cache" / model / split
    options = {"cache_path": cache, "overwrite": False}
    # This profile measures validation inference. Keep unused test inputs isolated
    # so selecting the test split cannot silently compare unrelated data.
    if kind == "BinaryActivityDataset" and (
        split != "test" or model == "gegnn_binary_activity_3edge"
    ):
        relative = Path(params["path"]).relative_to("data")
        return dict(options, path=work / "inputs" / relative)
    if split == "test":
        return dict(options, path=work / "unused_test_inputs" / model / split)
    if kind == "SFINDataset":
        dataset = model.rsplit("_", 1)[0]
        return dict(
            options, path=work / "datasets" / dataset / dataset, data_count=SAMPLE_SIZE
        )
    if kind not in INPUT_FILES:
        raise ValueError(f"{model}: no prepared input mapping for {kind}")
    targets = params.get("property_names") or ["structures"]
    target = targets if isinstance(targets, str) else "_".join(targets)
    relative = INPUT_FILES[kind].format(
        target=target, molecule=params.get("name"), split=split, model=model
    )
    path = work / "inputs" / relative
    options["path"] = path
    if kind == "MD17Dataset":
        # The NPZ already contains the selected official split.
        options["split"] = None
    elif kind == "MSDnmrDataset":
        options.update(
            statistics_cache_path=path.parent / "statistics_no_h.pdparams",
            datadir=path.parent,
        )
    return options


def walk_config(node, prefix):
    if isinstance(node, dict):
        yield prefix, node
        for key, child in node.items():
            yield from walk_config(child, f"{prefix}.{key}")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from walk_config(child, f"{prefix}.{index}")


def workflow_options(model, config, work):
    options = {}
    for section in ("Dataset", "Sample"):
        for prefix, node in walk_config(config.get(section), section):
            if "num_workers" in node:
                options[prefix + ".num_workers"] = 0
            if "num_cpus" in node:
                options[prefix + ".num_cpus"] = 1
            if section != "Dataset":
                continue
            kind = node.get("__class_name__", "")
            params = prefix + ".__init_params__."
            if kind.endswith("Dataset"):
                split = next(
                    (k for k in prefix.split(".") if k in {"train", "val", "test"}),
                    "shared",
                )
                for key, value in dataset_options(model, node, split, work).items():
                    options[params + key] = value
            elif kind in {"BatchSampler", "DistributedBatchSampler"}:
                options[params + "batch_size"] = 1 if requires_full_graph(model) else 2
                options[params + "shuffle"] = False
                options[params + "drop_last"] = False
    if model.startswith(("diffcsp_", "mattergen_")):
        sample = config["Sample"]
        metric = sample.get("metrics", {}).get("__class_name__")
        options["Sample.data.sampler.__init_params__.batch_size"] = SAMPLE_SIZE
        options["Sample.data.sampler.__init_params__.shuffle"] = False
        options["Sample.model_sample_params.num_inference_steps"] = 1000
        if metric == "CSPMetric":
            path = work / "inputs" / ("csp_sample_" + model) / "val.csv"
            options["Sample.metrics.__init_params__.gt_file_path"] = path
            options["Sample.data.dataset.__init_params__.path"] = path
            options["Sample.data.dataset.__init_params__.cache_path"] = (
                work / "case_cache" / model / "sample"
            )
        elif metric == "SUMMetric":
            options["Sample.data.dataset.__init_params__.total_num"] = SAMPLE_SIZE
        else:
            raise ValueError(
                f"{model}: expected CSPMetric or SUMMetric, found {metric!r}"
            )
    return options


def build_manifest(work_dir, *, root=ROOT, models=None):
    """Plan registered workflows without downloading data or importing Paddle."""
    work = Path(work_dir).expanduser().resolve()
    root = Path(root).resolve()
    cases = enumerate_registered_cases(root=root)
    if models:
        selected = set(models)
        unknown = selected.difference(case["name"] for case in cases)
        if unknown:
            raise ValueError(
                "Unknown CINN registered models: " + ", ".join(sorted(unknown))
            )
        cases = [case for case in cases if case["name"] in selected]
    for case in cases:
        model = case["name"]
        if case.get("inference_scope") == "sampling_only":
            conditions = {
                "mattergen_ml2ddb_chemical_system": {"chemical_system": "O"},
                "mattergen_ml2ddb_space_group": {"spacegroup": 1},
            }
            case["sampling_fixture"] = {
                "num_atoms": 8,
                "conditions": conditions.get(model, {}),
                "sample_params": {"num_inference_steps": 2},
            }
            case["overrides"] = [
                "Sample.data.dataset.__init_params__.total_num=1",
                "Sample.data.sampler.__init_params__.batch_size=1",
                "Sample.model_sample_params.num_inference_steps=2",
            ]
            continue
        if not case["config"]:
            raise ValueError(f"{model}: no checked-in training workflow")
        path = Path(case["config"])
        config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        case["config"] = path.relative_to(root).as_posix()
        options = workflow_options(model, config, work)
        case["overrides"] = [
            f"{key}={json.dumps(value, default=str, ensure_ascii=False)}"
            for key, value in options.items()
        ]
    return {
        "profile": {
            "eval_split": "val",
            "subset_size": SAMPLE_SIZE,
            "test_split_prepared": any(
                case.get("eval_split") == "test" for case in cases
            ),
        },
        "cases": cases,
    }


def write_manifest(work_dir, *, models=None, check_inputs=True):
    work = Path(work_dir).expanduser().resolve()
    manifest = build_manifest(work, models=models)
    if check_inputs:
        missing = set()
        for case in manifest["cases"]:
            for override in case["overrides"]:
                key, _, value = override.partition("=")
                if key.startswith("Dataset.test.") and case.get("eval_split") != "test":
                    continue
                if not key.endswith(
                    (".path", ".statistics_cache_path", ".gt_file_path")
                ):
                    continue
                path = Path(json.loads(value))
                if not path.exists():
                    missing.add(str(path))
        if missing:
            raise FileNotFoundError(
                "Missing prepared benchmark inputs:\n" + "\n".join(sorted(missing))
            )
    work.mkdir(parents=True, exist_ok=True)
    path = work / "registered_accuracy_cases.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", help="Prepare only these registered weights"
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Write the manifest before downloading inputs",
    )
    args = parser.parse_args()
    print(
        write_manifest(
            args.work_dir, models=args.models, check_inputs=not args.plan_only
        )
    )


if __name__ == "__main__":
    main()
