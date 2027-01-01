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

"""Keep production package extraction private while reusing immutable archives."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse


def configure_package_cache(cache_root, model_name, registry, download):
    """Redirect production download globals without changing package loading."""
    if model_name not in registry or Path(model_name).name != model_name:
        raise ValueError(f"Invalid registered package cache key: {model_name}")
    original = getattr(download, "_benchmark_cache_sources", None)
    if original is None:
        original = (Path(download.WEIGHTS_HOME), Path(download.DATASETS_HOME))
        download._benchmark_cache_sources = original
    old_weights, old_datasets = original
    root = Path(cache_root).expanduser().resolve()
    weights = root / "weights" / model_name
    datasets = root / "datasets"
    if weights == old_weights.resolve() or old_weights.resolve() in weights.parents:
        raise ValueError("Benchmark extraction must not write into the original cache")
    if datasets == old_datasets.resolve() or old_datasets.resolve() in datasets.parents:
        raise ValueError("Benchmark datasets must not write into the original cache")
    weights.mkdir(parents=True, exist_ok=True)
    datasets.mkdir(parents=True, exist_ok=True)

    def seed(source, destination):
        if not source.is_file():
            return
        if destination.exists():
            if os.path.samefile(source, destination):
                return

            def digest(path):
                result = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1048576), b""):
                        result.update(block)
                return result.digest()

            if digest(source) != digest(destination):
                raise ValueError(f"Existing cache archive differs: {destination}")
            return
        try:
            os.link(source, destination)
        except FileExistsError:
            # Another case may publish the shared vocabulary after our check.
            seed(source, destination)
        except OSError:
            descriptor, temporary = tempfile.mkstemp(
                prefix=".cache-seed-", dir=destination.parent
            )
            os.close(descriptor)
            temporary = Path(temporary)
            try:
                shutil.copyfile(source, temporary)
                if destination.exists():
                    seed(source, destination)
                else:
                    os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)

    names = [model_name]
    if model_name.startswith(("mattergen_", "diffcsp_")) and "mattersim_5M" in registry:
        names.append("mattersim_5M")
    for name in names:
        filename = Path(urlparse(registry[name]).path).name
        seed(old_weights / filename, weights / filename)
    seed(
        old_datasets / "diffnmr_msdnmr_nless15.json",
        datasets / "diffnmr_msdnmr_nless15.json",
    )
    download.WEIGHTS_HOME, download.DATASETS_HOME = str(weights), str(datasets)
    return {"weights_home": str(weights), "datasets_home": str(datasets)}
