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


def get_asset_path(name: str, cache_dir: str | os.PathLike | None = None) -> str:
    """Return a verified, unpacked asset, downloading it once when necessary.

    ``cache_dir`` overrides ``PADDLEMATERIALS_ASSET_HOME``, whose default is
    ``~/.paddlemat/assets``. Each name has its own directory and process lock.
    """
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
    ):
        raise ValueError(f"Invalid asset name: {name!r}")
    return download.get_asset_path_from_url(
        name=name, cache_dir=cache_dir, **ASSET_REGISTRY[name]
    )
