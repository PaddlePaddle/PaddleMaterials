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

"""Prepare complete original training splits for the registered CINN workflows."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from omegaconf import OmegaConf

if __package__:
    from .benchmark_config import load_benchmark_config
    from .common import ROOT
    from .common import enumerate_registered_cases
    from .prepare_inputs import SOURCE_FILE
    from .prepare_inputs import get_archive
    from .prepare_inputs import sfin_split
else:
    from benchmark_config import load_benchmark_config
    from common import ROOT
    from common import enumerate_registered_cases
    from prepare_inputs import SOURCE_FILE
    from prepare_inputs import get_archive
    from prepare_inputs import sfin_split


KINDS = {
    "BinaryActivityDataset": "binary_activity",
    "MPTrjDataset": "mptrj",
    "MP2018Dataset": "mp2018",
    "MP2024Dataset": "mp2024",
    "MP20Dataset": "mp20",
    "MP20MatterGenDataset": "mp20cs",
    "AlexMP20MatterGenDataset": "alex_mp20",
    "QM9Dataset": "qm9",
    "MD17Dataset": "md17",
    "MSDnmrDataset": "msd_nmr",
    "HighLevelWaterDataset": "high_level_water",
}


def source_specs():
    pinned = json.loads(SOURCE_FILE.read_text())
    training = json.loads(Path(__file__).with_name("epoch_sources.json").read_text())
    return {key: {**pinned.get(key, {}), **spec} for key, spec in training.items()}


def source_key(model, node):
    kind = node["__class_name__"]
    if kind == "JarvisDataset":
        return "jarvis_" + node["__init_params__"]["jarvis_data_name"]
    if kind == "SFINDataset":
        return model.rsplit("_", 1)[0]
    return KINDS[kind]


def prepare_md17(archive, root):
    """Reproduce the documented 1,000 training indices for each full trajectory."""
    import numpy as np

    split = root / "splits"
    split.mkdir()
    with tarfile.open(archive, "r|gz") as packed:
        for member in packed:
            name = Path(member.name).name
            if not (
                member.isfile() and name.startswith("md17_") and name.endswith(".npz")
            ):
                continue
            path = root / name
            with packed.extractfile(member) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest, length=1 << 20)
            mol = name[5:-4]
            if mol == "benzene2017":
                mol = "benzene_old"
            with np.load(path, allow_pickle=False) as data:
                indices = np.random.RandomState(42).permutation(len(data["E"]))
            np.save(split / f"{mol}_train_idx.npy", indices[:1000])


def extract_training_source(key, spec, archive, root):
    if key == "md17":
        prepare_md17(archive, root)
    elif key == "qm9":
        from ppmat.datasets.script_split_qm9 import export

        export(archive, root, seed=42)
    elif key.startswith("jarvis_"):
        # The production loader resolves the registered release by ZIP filename.
        shutil.copyfile(archive, root / spec["filename"])
    else:
        with zipfile.ZipFile(archive) as packed:
            if key == "binary_activity":
                for name in ("all.csv", "fold_0/train.csv", "solvent_list.csv"):
                    packed.extract("binary_activity/" + name, root)
            elif key.startswith("sfin_"):
                sfin_split(packed, root / key / "train")
            else:
                member = spec["member"]
                with packed.open(member) as src, (root / Path(member).name).open(
                    "wb"
                ) as dest:
                    shutil.copyfileobj(src, dest, length=1 << 20)


def materialize(key, spec, work, archives, offline):
    # A content-addressed directory published by rename is either complete or absent.
    base = work / "full_inputs" / key
    base.mkdir(parents=True, exist_ok=True)
    root = base / spec["checksum"]
    with (base / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not root.is_dir():
            archive = get_archive(spec, archives, offline)
            with tempfile.TemporaryDirectory(dir=base) as scratch:
                staging = Path(scratch) / "source"
                staging.mkdir()
                extract_training_source(key, spec, archive, staging)
                staging.rename(root)
    return root


def input_path(key, spec, params, root):
    if key == "binary_activity":
        return root / Path(params["path"]).relative_to("data")
    if key == "md17":
        return root / Path(params["path"]).name
    if key == "qm9":
        return root / "train.csv"
    if key.startswith("sfin_"):
        return root / key
    if key.startswith("jarvis_"):
        return root
    return root / Path(spec["member"]).name


def prepared_case(
    case,
    work,
    archives,
    specs,
    offline,
    *,
    mptrj_workers=None,
    reuse_mptrj_structures=None,
):
    # The package supplies model parameters. Paths and split definitions come
    # from this weight's checked-in training workflow.
    cfg = OmegaConf.to_container(OmegaConf.load(case["config"]), resolve=True)[
        "Dataset"
    ]
    shared = "split_dataset_ratio" in cfg
    data = cfg if shared else cfg["train"]
    node = data["dataset"]
    params = node["__init_params__"]
    key = source_key(case["name"], node)
    spec = specs[key]
    root = materialize(key, spec, work, archives, offline)
    path = input_path(key, spec, params, root)
    prefix = "Dataset" if shared else "Dataset.train"
    dataset = prefix + ".dataset.__init_params__."
    sampler = "Dataset.train_sampler" if shared else "Dataset.train.sampler"
    cache = work / "full_dataset_cache" / case["name"]
    options = {
        dataset + "path": str(path),
        dataset + "cache_path": str(cache / "train"),
        sampler + ".__init_params__.drop_last": False,
    }
    if key == "msd_nmr":
        options[dataset + "datadir"] = str(root)
    if key.startswith("sfin_"):
        options[dataset + "data_count"] = None
    if key.startswith("jarvis_"):
        options[dataset + "url"] = None
    case = dict(
        case,
        modes=["train"],
        overrides=[f"{k}={json.dumps(v)}" for k, v in options.items()],
    )
    count = spec["train_samples"]
    if key == "mptrj":
        if __package__:
            from .mptrj_cache import prepare_cache
        else:
            from mptrj_cache import prepare_cache
        full, _ = load_benchmark_config(dict(case, mode="train"))
        prepare_cache(
            full["Dataset"]["train"]["dataset"]["__init_params__"],
            count,
            spec["train_sha256"],
            workers=mptrj_workers,
            reuse=reuse_mptrj_structures,
        )
        case["mptrj_cache_sha256"] = spec["train_sha256"]

    if isinstance(count, dict):
        targets = params.get("property_names") or []
        signature = targets if isinstance(targets, str) else "+".join(targets)
        count = count[signature]
    if count == "from_loader":
        # MP2024 and JARVIS remove invalid graphs using the weight's graph converter.
        from ppmat.datasets import build_dataloader

        full, _ = load_benchmark_config(dict(case, mode="train"))
        kwargs = {}
        if key == "binary_activity":
            from ppmat.vocab import build_vocab

            kwargs["vocab"] = build_vocab(full["Vocabulary"])
        loader = build_dataloader(
            full["Dataset"] if shared else full["Dataset"]["train"], **kwargs
        )
        count = len((loader["train"] if shared else loader).dataset)
    case.update(
        config=Path(case["config"]).relative_to(ROOT).as_posix(),
        train_samples=count,
        train_dataset=key,
        train_source_sha256=spec["checksum"],
        train_scope="registered_finetuning"
        if key == "high_level_water"
        else "registered_workflow",
    )
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--archive-dir",
        type=Path,
        help="Directory containing complete released archives",
    )
    parser.add_argument(
        "--models", nargs="+", help="Prepare only these registered training workflows"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Defaults to WORK_DIR/full_epoch_cases.json"
    )
    parser.add_argument(
        "--mptrj-workers",
        type=int,
        help="CPU processes for the CHGNet training cache (default: up to 8)",
    )
    parser.add_argument(
        "--reuse-mptrj-structures",
        type=Path,
        help="Reuse native structures/ and build_structure_cfg.pkl from this cache",
    )
    args = parser.parse_args()
    work = args.work_dir.expanduser().resolve()
    archives = (args.archive_dir or work / "archives").expanduser().resolve()
    cases = [c for c in enumerate_registered_cases() if "train" in c["modes"]]
    if args.models:
        selected = set(args.models)
        unknown = selected.difference(c["name"] for c in cases)
        if unknown:
            parser.error("Unknown training weights: " + ", ".join(sorted(unknown)))
        cases = [c for c in cases if c["name"] in selected]
    output = args.output or work / "full_epoch_cases.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "cases": [],
        "unprepared": {},
        "requested_models": [c["name"] for c in cases],
    }
    specs = source_specs()
    for case in cases:
        try:
            manifest["cases"].append(
                prepared_case(
                    case,
                    work,
                    archives,
                    specs,
                    args.offline,
                    mptrj_workers=args.mptrj_workers,
                    reuse_mptrj_structures=args.reuse_mptrj_structures,
                )
            )
        except Exception as error:
            manifest["unprepared"][case["name"]] = f"{type(error).__name__}: {error}"
        # Publish each completed case so GPU workers can start while other
        # archives download or their filtered datasets are being constructed.
        with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False) as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        Path(f.name).replace(output)
    print(output, flush=True)
    if manifest["unprepared"]:
        count = len(manifest["unprepared"])
        raise SystemExit(f"Failed to prepare {count} workflows. See {output}")


if __name__ == "__main__":
    main()
