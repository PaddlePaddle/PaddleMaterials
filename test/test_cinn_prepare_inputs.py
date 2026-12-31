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

"""Regression tests for relocatable, hash-pinned public benchmark inputs."""

import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from benchmark.cinn import prepare_inputs as inputs


class PreparedInputTests(unittest.TestCase):
    def test_pin_public_archives_and_unique_relative_outputs(self):
        catalog = json.loads(inputs.SOURCE_FILE.read_text())
        paths = []
        for source in catalog.values():
            self.assertTrue(source["url"].startswith("https://"))
            self.assertRegex(source["checksum"], "^[0-9a-f]{64}$")
            for spec in source["outputs"]:
                self.assertRegex(spec["sha256"], "^[0-9a-f]{64}$")
                paths.extend(map(Path, spec["paths"]))
        self.assertEqual(len(paths), len(set(paths)))
        self.assertTrue(
            all(
                p.parts[0] in ("inputs", "datasets") and ".." not in p.parts
                for p in paths
            )
        )
        self.assertEqual(sum(p.parts[0] == "datasets" for p in paths), 4)

    def test_small_source_retry_offline_and_relocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "original.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("sample/train.csv", "x,y\r\n0,left\r\n1,right\r\n")
            source = {
                "url": archive.as_uri(),
                "filename": archive.name,
                "checksum": inputs.file_hash(archive),
                "format": "csv",
                "directory": "sample",
                "outputs": [
                    {
                        "paths": ["inputs/one/train.csv", "inputs/two/train.csv"],
                        "rows": [1],
                        "sha256": hashlib.sha256(b"x,y\n1,right\n").hexdigest(),
                    }
                ],
            }
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"demo": source}))
            with patch.object(inputs, "SOURCE_FILE", manifest):
                work = root / "work"
                inputs.prepare_inputs(work)
                first = work / "inputs/one/train.csv"
                second = work / "inputs/two/train.csv"
                self.assertEqual(first.read_bytes(), second.read_bytes())
                first.write_text("wrong")
                (work / "archives" / archive.name).write_text("damaged")
                with self.assertRaisesRegex(ValueError, "Missing or incorrect archive"):
                    inputs.prepare_inputs(work, offline=True)
                inputs.prepare_inputs(work)
                self.assertEqual(first.read_bytes(), b"x,y\n1,right\n")
                shutil.move(work / "inputs", root / "inputs")
                inputs.prepare_inputs(root, root / "unavailable-archives", offline=True)

    def test_md17_reads_disjoint_original_frame_indices(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.npz"
            values = np.arange(15).reshape(5, 1, 3)
            np.savez(source, z=[6], R=values, E=np.arange(5), F=-values)
            archive = root / "md17.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(source, arcname="md17/md17_benzene2017.npz")
            folder = root / "inputs/md17/benzene_old"
            folder.mkdir(parents=True)
            specs = [
                {"paths": [f"inputs/md17/benzene_old/{name}.npz"], "rows": rows}
                for name, rows in [("train", [3, 1]), ("val", [2, 0])]
            ]
            inputs.md17_inputs(archive, root, specs)
            for spec in specs:
                with np.load(root / spec["paths"][0], allow_pickle=False) as result:
                    self.assertEqual(result["z"].tolist(), [6])
                    rows = spec["rows"]
                    self.assertEqual(result["E"].tolist(), rows)
                    np.testing.assert_array_equal(result["R"], values[rows])
                    np.testing.assert_array_equal(result["F"], -values[rows])

    def test_download_resumes_a_short_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive"
            first = io.BytesIO(b"abc")
            first.headers = {"Content-Length": "6"}
            first.status = 200
            rest = io.BytesIO(b"def")
            rest.headers = {"Content-Length": "3", "Content-Range": "bytes 3-5/6"}
            rest.status = 206
            with patch("urllib.request.urlopen", side_effect=(first, rest)) as get:
                inputs.download("https://example.org/archive", path)
            self.assertEqual(path.read_bytes(), b"abcdef")
            self.assertEqual(
                get.call_args_list[1].args[0].get_header("Range"), "bytes=3-"
            )

    def test_generated_archives_compare_members_even_if_zip_metadata_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {"sha256": "0" * 64}
            data = b'[{"property": 12}]'
            member_digest = hashlib.sha256(data).hexdigest()
            spec["members_sha256"] = hashlib.sha256(
                f"data.json {member_digest}\n".encode()
            ).hexdigest()
            for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                path = root / f"sample-{method}.zip"
                with zipfile.ZipFile(path, "w", method) as z:
                    z.writestr("data.json", data)
                self.assertTrue(inputs.matches(path, spec))
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("data.json", b"[]")
            self.assertFalse(inputs.matches(path, spec))
