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

__all__ = ["ASSET_REGISTRY", "get_asset_path"]

ASSET_REGISTRY = {
    "mattergen_mp2020": {
        "url": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/databases/reference_MP2020correction.gz",
        "filename": "reference_MP2020correction.gz",
        "md5": "7f374fcd92e8b8fa3d3fb940a4b7f2c9",
        "sha256": "c722f72c7d0cd398fc382870f0b731425b54bd4492b089ca36e3119e49f469b5",
        "unpacked_filename": "reference_MP2020correction.lmdb",
        "unpacked_sha256": (
            "086d179b9cdce36f883ce9dcee0032c23" "f49d2b3724e56018c5f812d20a870b0"
        ),
    },
}


def _validate_name(value, field="name"):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", value
    ):
        raise ValueError(f"Invalid asset {field}: {value!r}")


def _get_asset(name):
    _validate_name(name)
    asset = ASSET_REGISTRY[name]
    for field in ("filename", "unpacked_filename"):
        _validate_name(asset[field], field)
    for field in ("sha256", "unpacked_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", asset[field]):
            raise ValueError(f"Invalid asset checksum: {field}")
    url = urlsplit(asset["url"])
    if (
        url.scheme not in {"http", "https"}
        or not url.netloc
        or url.query
        or url.fragment
        or url.path.rsplit("/", 1)[-1] != asset["filename"]
    ):
        raise ValueError("Asset URL must identify its registered archive filename")
    return asset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_asset_path(name: str, cache_dir: str | os.PathLike | None = None) -> str:
    """Return a verified, unpacked asset, downloading it once when necessary.

    ``cache_dir`` overrides ``PADDLEMATERIALS_ASSET_HOME``, whose default is
    ``~/.paddlemat/assets``. Each name has its own directory and process lock.
    """
    asset = _get_asset(name)
    from filelock import FileLock

    root = Path(
        cache_dir
        if cache_dir is not None
        else os.environ.get("PADDLEMATERIALS_ASSET_HOME", "~/.paddlemat/assets")
    ).expanduser()
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / asset["unpacked_filename"]
    with FileLock(str(directory / ".asset.lock"), timeout=1800):
        if target.is_file() and _sha256(target) == asset["unpacked_sha256"]:
            return str(target)
        # The public wrapper would wait for ranks blocked on this lock.
        archive = Path(
            download._download(asset["url"], str(directory), asset.get("md5"))
        )
        if _sha256(archive) != asset["sha256"]:
            raise ValueError(f"SHA256 checksum mismatch for asset archive {name}")
        temporary = target.with_name(target.name + ".tmp")
        try:
            digest = hashlib.sha256()
            with gzip.open(archive, "rb") as source, temporary.open("wb") as output:
                while block := source.read(16 * 1024 * 1024):
                    output.write(block)
                    digest.update(block)
            if digest.hexdigest() != asset["unpacked_sha256"]:
                raise ValueError(f"SHA256 checksum mismatch for unpacked asset {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return str(target)
