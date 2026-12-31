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


"""Build native MPtrj caches with bounded structure and graph memory."""

from __future__ import annotations

import fcntl
import json
import multiprocessing
import os
import re
import shutil
import sys
from functools import partial
from itertools import islice
from pathlib import Path

if __package__:
    from .prepare_inputs import file_hash
else:
    from prepare_inputs import file_hash


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    tmp.replace(path)


def frames(path, reuse, expected):
    import ijson

    seen = set()
    # Recheck representative native cached structures against the original frame.
    stride = max(1, expected // 128)
    with path.open("rb") as source:
        for material, rows in ijson.kvitems(source, "", use_float=True):
            for key, row in rows.items():
                name = f"{material}_{key}.pkl"
                if not re.fullmatch(r"[\w.-]+", name, re.ASCII) or name in seen:
                    raise ValueError(f"Invalid or duplicate MPtrj cache key: {name}")
                verify = len(seen) % stride == 0
                seen.add(name)
                yield name, row["structure"] if not reuse or verify else None


def link_structure(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        if destination.exists() and source.samefile(destination):
            return
        tmp = destination.with_suffix(".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(destination)


def save_frame(task, *, stage, reuse, build, convert, native):
    name, raw = task
    structure_file = stage / "structures" / name
    if reuse:
        source = reuse / "structures" / name
        link_structure(source, structure_file)
        structure = native.load_from_cache(str(structure_file))
        if raw is not None and build(raw).as_dict() != structure.as_dict():
            raise ValueError(
                f"Cached structure disagrees with the original frame: {name}"
            )
    else:
        structure = build(raw)
        native.save_to_cache(str(structure_file), structure)
    # Preserve the converter result (including None) and all native frame keys.
    graph_file = stage / "graphs" / name
    native.save_to_cache(str(graph_file), convert(structure))
    return [name, file_hash(structure_file), file_hash(graph_file)]


def verify_block(root, receipt, batch):
    rows = json.loads(receipt.read_text())
    if len(rows) != len(batch):
        raise ValueError(f"Wrong number of frames in {receipt}")
    for (name, structure_hash, graph_hash), (expected, _) in zip(rows, batch):
        if name != expected or any(
            file_hash(root / group / name) != expected_hash
            for group, expected_hash in [
                ("structures", structure_hash),
                ("graphs", graph_hash),
            ]
        ):
            raise ValueError(f"Incomplete MPtrj cache block: {receipt} / {name}")


def prepare_cache(
    params, expected, source_sha256, *, workers=None, reuse=None, block_size=1024
):
    from ppmat.datasets.build_structure import BuildStructure
    from ppmat.datasets.mptrj_dataset import MPTrjDataset
    from ppmat.models import build_graph_converter

    source, target = Path(params["path"]), Path(params["cache_path"])
    structure_cfg, graph_cfg = params["build_structure_cfg"], params["build_graph_cfg"]
    if params.get("overwrite") or graph_cfg["__class_name__"] != "CHGNetGraphConverter":
        raise ValueError("Expected a reusable CHGNet MPtrj training cache")
    if workers is None:
        workers = min(
            8,
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1,
        )
    if min(workers, block_size, expected) < 1:
        raise ValueError("Worker, block and frame counts must be positive")
    if file_hash(source) != source_sha256:
        raise ValueError(f"Incorrect MPtrj training split: {source}")
    sig = dict(
        source_sha256=source_sha256,
        frames=expected,
        structure=structure_cfg,
        graph=graph_cfg,
        block_size=block_size,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    native = MPTrjDataset.__new__(MPTrjDataset)
    if reuse:
        reuse = Path(reuse).resolve()
        if (
            native.load_from_cache(str(reuse / "build_structure_cfg.pkl"))
            != structure_cfg
        ):
            raise ValueError(f"Incompatible native structure configuration: {reuse}")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        published = target.is_dir()
        root = target if published else target.with_suffix(".building")
        identity = root / "source.json"
        root.mkdir(exist_ok=True)
        if identity.exists():
            if json.loads(identity.read_text()) != sig:
                raise ValueError(f"MPtrj cache source or settings changed: {root}")
        elif published or any(root.iterdir()):
            raise ValueError(f"Unverified MPtrj cache: {root}")
        else:
            write_json(identity, sig)
        for group in ["structures", "graphs", "blocks"]:
            (root / group).mkdir(exist_ok=True)
        if published and json.loads((root / "complete.json").read_text()) != sig:
            raise ValueError(f"Unfinished MPtrj cache: {root}")
        fn = partial(
            save_frame,
            stage=root,
            reuse=reuse,
            build=BuildStructure(**structure_cfg),
            convert=build_graph_converter(graph_cfg),
            native=native,
        )
        tasks = frames(source, reuse or published, expected)
        total = 0
        with multiprocessing.Pool(workers) as pool:
            for index, batch in enumerate(
                iter(lambda: list(islice(tasks, block_size)), [])
            ):
                receipt = root / "blocks" / f"{index:06d}.json"
                if published or receipt.exists():
                    verify_block(root, receipt, batch)
                else:
                    rows = list(pool.imap(fn, batch, chunksize=8))
                    write_json(receipt, rows)
                total += len(batch)
                if index % 32 == 0:
                    print(
                        f"MPtrj cache: {total}/{expected} frames",
                        file=sys.stderr,
                        flush=True,
                    )
        if total != expected:
            raise ValueError(f"Expected {expected} MPtrj frames, found {total}")
        for group in ["structures", "graphs"]:
            with os.scandir(root / group) as entries:
                count = sum(p.name.endswith(".pkl") and p.is_file() for p in entries)
            if count != expected:
                raise ValueError(f"Wrong number of {group} cache files: {count}")
        for name, cfg in [
            ("build_structure_cfg.pkl", structure_cfg),
            ("build_graph_cfg.pkl", graph_cfg),
        ]:
            path = root / name
            if published:
                if native.load_from_cache(str(path)) != cfg:
                    raise ValueError(f"Incorrect native cache settings: {path}")
            else:
                native.save_to_cache(str(path), cfg)
        if not published:
            write_json(root / "complete.json", sig)
            root.rename(target)
    return target
