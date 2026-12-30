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

import gzip
import hashlib
import importlib
import json
import pickle
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path

import lmdb
import pytest


@pytest.fixture
def reference_asset(tmp_path, monkeypatch):
    assets = importlib.import_module("ppmat.assets")
    lmdb_path = tmp_path / "source.lmdb"
    with lmdb.open(str(lmdb_path), subdir=False, map_size=1 << 20) as environment:
        with environment.begin(write=True) as transaction:
            transaction.put(b"name", pickle.dumps("asset_fixture"))
            transaction.put(b"chemical_systems", pickle.dumps([]))
    raw = lmdb_path.read_bytes()
    payload = gzip.compress(raw)
    state = {"payload": payload, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(state["payload"])))
            self.end_headers()
            self.wfile.write(state["payload"])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    spec = {
        "url": f"http://127.0.0.1:{server.server_port}/reference.gz",
        "filename": "reference.gz",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "unpacked_filename": "reference.lmdb",
        "unpacked_sha256": hashlib.sha256(raw).hexdigest(),
    }
    monkeypatch.setitem(assets.ASSET_REGISTRY, "test_reference", spec)
    monkeypatch.setenv("PADDLEMATERIALS_ASSET_HOME", str(tmp_path / "cache"))
    try:
        yield assets, spec, state, raw
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_verified_cache_works_offline_without_repeated_decompression(
    reference_asset, monkeypatch
):
    assets, _, state, raw = reference_asset
    original_open = Path.open

    def reject_temp_reread(path, mode="r", *args, **kwargs):
        if path.name == "reference.lmdb.tmp" and "r" in mode:
            raise AssertionError("The unpacked data should be hashed while writing")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_temp_reread)
    first = assets.get_asset_path("test_reference")
    assert Path(first).read_bytes() == raw

    def forbidden(*args, **kwargs):
        raise AssertionError("A verified cache needs no download or decompression")

    monkeypatch.setattr(assets.download, "_download", forbidden)
    monkeypatch.setattr(gzip, "open", forbidden)
    assert assets.get_asset_path("test_reference") == first
    assert state["requests"] == 1


def test_asset_lock_does_not_enter_distributed_rank_barriers(
    reference_asset, monkeypatch
):
    assets, _, state, raw = reference_asset

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "A process holding the asset lock cannot wait for other ranks"
        )

    monkeypatch.setattr(assets.download.misc, "RankZeroOnly", forbidden)
    assert Path(assets.get_asset_path("test_reference")).read_bytes() == raw
    assert state["requests"] == 1


def test_concurrent_processes_share_one_cold_download(reference_asset, tmp_path):
    assets, spec, state, raw = reference_asset
    cache = tmp_path / "concurrent"
    code = (
        "import json,sys; from ppmat.assets import ASSET_REGISTRY,get_asset_path; "
        "ASSET_REGISTRY['test_reference']=json.loads(sys.argv[1]); "
        "print('ASSET_PATH='+get_asset_path('test_reference',sys.argv[2]))"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, json.dumps(spec), str(cache)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=45)
            assert process.returncode == 0, (stdout, stderr)
            assert (
                "ASSET_PATH=" + str(cache / "test_reference/reference.lmdb") in stdout
            )
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert state["requests"] == 1
    assert assets.get_asset_path("test_reference", cache_dir=cache) == str(
        cache / "test_reference/reference.lmdb"
    )
    assert (cache / "test_reference/reference.lmdb").read_bytes() == raw


def test_archive_checksum_fails_before_decompression(reference_asset, monkeypatch):
    assets, _, state, _ = reference_asset
    state["payload"] = b"corrupt downloaded bytes"

    def forbidden(*args, **kwargs):
        raise AssertionError("Unverified bytes must not be decompressed or loaded")

    monkeypatch.setattr(gzip, "open", forbidden)
    with pytest.raises(ValueError, match="checksum"):
        assets.get_asset_path("test_reference")


def test_unpacked_checksum_failure_does_not_publish_a_cache(reference_asset, tmp_path):
    assets, spec, _, _ = reference_asset
    spec["unpacked_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum mismatch for unpacked"):
        assets.get_asset_path("test_reference")
    directory = tmp_path / "cache/test_reference"
    assert not (directory / "reference.lmdb").exists()
    assert not (directory / "reference.lmdb.tmp").exists()


def test_gzip_crc_failure_does_not_publish_a_cache(reference_asset, tmp_path):
    assets, spec, state, _ = reference_asset
    payload = bytearray(state["payload"])
    payload[-8] ^= 1
    state["payload"] = bytes(payload)
    spec["sha256"] = hashlib.sha256(state["payload"]).hexdigest()
    with pytest.raises(gzip.BadGzipFile):
        assets.get_asset_path("test_reference")
    assert not (tmp_path / "cache/test_reference/reference.lmdb").exists()
    assert not (tmp_path / "cache/test_reference/reference.lmdb.tmp").exists()


def test_corrupt_unpacked_cache_is_repaired_before_use(reference_asset):
    assets, _, state, raw = reference_asset
    path = Path(assets.get_asset_path("test_reference"))
    path.write_bytes(b"x" * len(raw))
    assert Path(assets.get_asset_path("test_reference")).read_bytes() == raw
    assert state["requests"] == 1


def test_explicit_cache_directory_overrides_environment(reference_asset, tmp_path):
    assets, _, _, _ = reference_asset
    path = assets.get_asset_path("test_reference", cache_dir=tmp_path / "explicit")
    assert Path(path) == tmp_path / "explicit/test_reference/reference.lmdb"
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "../outside.gz"),
        ("unpacked_filename", "../outside.lmdb"),
        ("url", "https://example.invalid/different.gz"),
        ("sha256", ""),
    ],
)
def test_invalid_registry_metadata_is_rejected_before_network(
    reference_asset, field, value
):
    assets, spec, state, _ = reference_asset
    spec[field] = value
    with pytest.raises(ValueError):
        assets.get_asset_path("test_reference")
    assert state["requests"] == 0


def test_asset_name_cannot_escape_cache(reference_asset):
    assets, spec, state, _ = reference_asset
    assets.ASSET_REGISTRY["../escape"] = spec
    try:
        with pytest.raises(ValueError):
            assets.get_asset_path("../escape")
    finally:
        assets.ASSET_REGISTRY.pop("../escape")
    with pytest.raises(KeyError):
        assets.get_asset_path("unknown")
    assert state["requests"] == 0


def test_sum_metric_resolves_default_registered_reference(reference_asset, monkeypatch):
    from ppmat.metrics.sum_metric import SUMMetric

    assets, spec, state, _ = reference_asset
    monkeypatch.setitem(assets.ASSET_REGISTRY, "mattergen_mp2020", spec)
    metric = SUMMetric()
    assert metric.reference_path.endswith("mattergen_mp2020/reference.lmdb")
    metric._load_reference()
    assert metric.reference.name == "asset_fixture"
    assert state["requests"] == 1


def test_sum_explicit_local_path_keeps_positional_compatibility_and_stays_offline(
    reference_asset, monkeypatch, tmp_path
):
    from ppmat.metrics import sum_metric

    _, _, state, raw = reference_asset
    reference = tmp_path / "local.lmdb"
    reference.write_bytes(raw)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "An explicit local path must not resolve a registered asset"
        )

    monkeypatch.setattr(sum_metric, "get_asset_path", forbidden)
    metric = sum_metric.SUMMetric(
        str(reference), "mattersim_1M", reference_name="unknown"
    )
    assert metric.reference_path == str(reference)
    assert metric.potential_name == "mattersim_1M"
    metric._load_reference()
    assert metric.reference.name == "asset_fixture"
    for invalid in ("", str(tmp_path / "missing.lmdb")):
        with pytest.raises(FileNotFoundError):
            sum_metric.SUMMetric(reference_path=invalid)
    assert state["requests"] == 0


def test_explicit_local_sum_reference_needs_no_asset_lock_dependency(
    reference_asset, tmp_path
):
    _, _, _, raw = reference_asset
    reference = tmp_path / "offline.lmdb"
    reference.write_bytes(raw)
    code = """
import builtins
import sys

original_import = builtins.__import__
def without_filelock(name, *args, **kwargs):
    if name == "filelock" or name.startswith("filelock."):
        raise ImportError("Optional asset lock dependency is unavailable")
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_filelock
from ppmat.metrics.sum_metric import SUMMetric
metric = SUMMetric(sys.argv[1])
metric._load_reference()
assert metric.reference.name == "asset_fixture"
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(reference)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
