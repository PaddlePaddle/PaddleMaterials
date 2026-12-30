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

"""Registered, checksum-verified assets shared by model workflows."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from ppmat.utils import download

__all__ = ["ASSET_REGISTRY", "ASSET_MD5_REGISTRY", "build_assets"]

ASSET_REGISTRY = {
    "mattergen_mp2020": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/databases/reference_MP2020correction.gz",
}

ASSET_MD5_REGISTRY = {
    "mattergen_mp2020": "7f374fcd92e8b8fa3d3fb940a4b7f2c9",
}


def build_assets(
    name: str | None, cache_dir: str | os.PathLike | None = None
) -> str | None:
    """Return the cached LMDB path for a registered gzip archive.

    ``cache_dir`` overrides ``PADDLEMATERIALS_ASSET_HOME``, which defaults to
    ``~/.paddlemat/assets``. Each name has its own directory and process lock.
    """
    if name is None:
        return None
    return build_assets_from_name(name, cache_dir=cache_dir)


def build_assets_from_name(
    name: str, cache_dir: str | os.PathLike | None = None
) -> str:
    """Resolve a registered asset by name and refresh its cache if needed."""
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
    ):
        raise ValueError(f"Invalid asset name: {name!r}")

    url, md5 = ASSET_REGISTRY[name], ASSET_MD5_REGISTRY[name]
    parsed = urlsplit(url)
    filename = parsed.path.rsplit("/", 1)[-1]
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gz", filename)
        or not re.fullmatch(r"[0-9a-f]{32}", md5)
    ):
        raise ValueError(f"Invalid asset URL or MD5 for {name}")

    from filelock import FileLock

    if cache_dir is None:
        cache_dir = os.environ.get("PADDLEMATERIALS_ASSET_HOME", "~/.paddlemat/assets")
    directory = Path(cache_dir).expanduser() / name
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / filename).with_suffix(".lmdb")
    checksum = target.with_suffix(".md5")
    with FileLock(str(directory / ".asset.lock"), timeout=1800):
        # Bind the local LMDB checksum to the registered archive version.
        if target.is_file() and checksum.is_file():
            archive_md5, _, unpacked_md5 = checksum.read_text().partition(":")
            if archive_md5 == md5 and download._md5check(target, unpacked_md5):
                return str(target)

        # The public wrapper would wait for ranks blocked on this lock.
        archive = download._download(url, str(directory), md5)
        unpacked_md5 = _unpack_asset(archive, target)
        checksum.write_text(f"{md5}:{unpacked_md5}")
    return str(target)


def _unpack_asset(archive: str, target: Path) -> str:
    """Unpack atomically and compute the LMDB checksum in the same pass."""
    temporary = target.with_suffix(".lmdb.tmp")
    digest = hashlib.md5()
    try:
        with gzip.open(archive, "rb") as source, temporary.open("wb") as output:
            while block := source.read(16 * 1024 * 1024):
                output.write(block)
                digest.update(block)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return digest.hexdigest()
