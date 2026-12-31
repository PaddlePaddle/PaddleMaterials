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
    url = ASSET_REGISTRY[name]
    md5 = ASSET_MD5_REGISTRY[name]
    parsed = urlsplit(url)
    filename = parsed.path.rsplit("/", 1)[-1]
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gz", filename)
        or not re.fullmatch(r"[0-9a-f]{32}", md5 or "")
    ):
        raise ValueError(f"Invalid asset URL or MD5 for {name}")

    from filelock import FileLock

    if cache_dir is None:
        cache_dir = os.environ.get("PADDLEMATERIALS_ASSET_HOME", "~/.paddlemat/assets")
    directory = Path(cache_dir).expanduser() / name
    directory.mkdir(parents=True, exist_ok=True)
    # Only some ranks may load an asset. Avoid the collective download barriers.
    with FileLock(directory / f"{filename}.lock", timeout=1800):
        archive = download._download(url, directory, md5)
        return download._decompress(archive)
