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

"""Rebuild the fixed registry benchmark inputs from versioned public datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from itertools import islice
from pathlib import Path

SOURCE_FILE = Path(__file__).with_name("input_sources.json")
ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hash(path):
    if path.is_file():
        return file_hash(path)
    if path.is_dir():
        digest = hashlib.sha256()
        for image in sorted(path.rglob("*.png")):
            digest.update(
                f"{image.relative_to(path).as_posix()} {file_hash(image)}\n".encode()
            )
        return digest.hexdigest()
    return None


def matches(path, spec):
    if input_hash(path) == spec["sha256"]:
        return True
    if "members_sha256" not in spec or not zipfile.is_zipfile(path):
        return False
    # ZIP/NPZ timestamps and deflate output differ across writers. Pin names
    # and uncompressed payloads, including the dtype and shape in every NPY.
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                member = hashlib.sha256(archive.read(name)).hexdigest()
                digest.update(f"{name} {member}\n".encode())
    except (OSError, zipfile.BadZipFile):
        return False
    return digest.hexdigest() == spec["members_sha256"]


def download(url, path):
    """Resume a short HTTP transfer before verifying the whole archive."""
    for attempt in range(3):
        offset = path.stat().st_size if path.exists() else 0
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={offset}-"} if offset else {}
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as remote:
                append = offset and remote.status == 206
                if append and not remote.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError(f"Incorrect response range from {url}")
                with path.open("ab" if append else "wb") as f:
                    shutil.copyfileobj(remote, f, length=1 << 20)
                length = remote.headers.get("Content-Length")
                if length and path.stat().st_size != (offset if append else 0) + int(
                    length
                ):
                    raise OSError(f"Incomplete download from {url}")
            return
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise


def get_archive(source, directory, offline):
    path = directory / source["filename"]
    expected = source["checksum"]
    if path.is_file() and file_hash(path) == expected:
        return path
    if offline:
        raise ValueError(
            f"Missing or incorrect archive {path}. Expected SHA-256 {expected}"
        )
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        local = Path(tmp) / path.name
        download(source["url"], local)
        if file_hash(local) != expected:
            raise ValueError(f"Archive checksum mismatch: {source['url']}")
        local.replace(path)
    return path


def selected_rows(rows, indices):
    """Preserve source order and stop after the last required record."""
    wanted = set(indices)
    return [row for i, row in enumerate(islice(rows, max(wanted) + 1)) if i in wanted]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def split_file(source, archive, dest, spec):
    """Extract one CSV, column-oriented MP2018 JSON, or MP2024 JSON-lines split."""
    directory = source["directory"]
    if source["format"] == "mp2018":
        with archive.open(f"{directory}/mp.2018.6.1_{dest.name}") as stream:
            data = json.load(stream)
        write_json(
            dest,
            {
                key: {str(i): col[str(row)] for i, row in enumerate(spec["rows"])}
                for key, col in data.items()
            },
        )
    else:
        member = spec.get("member", f"{directory}/{dest.name}")
        if "rows" not in spec:
            dest.write_bytes(archive.read(member))
            return
        with archive.open(member) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8") as text:
                if source["format"] == "mp2024":
                    lines = selected_rows(text, spec["rows"])
                    dest.write_text(
                        "".join(line.rstrip("\r\n") + "\n" for line in lines),
                        encoding="utf-8",
                    )
                else:
                    write_csv(dest, selected_rows(csv.DictReader(text), spec["rows"]))


def jarvis_file(archive, archive_path, dest, spec):
    if "member" not in spec:
        # The production DFT2D loader opens the full published zip by this alias.
        shutil.copyfile(archive_path, dest)
        return
    member = spec["member"]
    with archive.open(member) as stream:
        rows = json.load(stream)
    # Use a stable timestamp for the generated archive.
    info = zipfile.ZipInfo(member)
    info.create_system = 3
    with zipfile.ZipFile(dest, "w") as z:
        z.writestr(info, json.dumps(rows[:32]), compress_type=zipfile.ZIP_DEFLATED)


def sfin_split(archive, dest):
    prefix = f"{dest.parent.name}/{dest.name}/"
    for member in archive.namelist():
        if not member.startswith(prefix) or not member.endswith(".png"):
            continue
        relative = Path(member[len(prefix) :])
        if (
            len(relative.parts) != 2
            or relative.parts[0] not in ("noisy", "gt_detect", "gt_enhance")
            or not relative.stem.isdigit()
        ):
            raise ValueError(f"Unexpected SFIN image: {member}")
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def nmr_statistics(train_csv, destination):
    """Count the full n<15 training set, using the registered atom/bond order."""
    import numpy as np
    import paddle
    from rdkit import Chem

    # Token order in the diffnmr_msdnmr_nless15 vocabulary.
    atom_types = ("C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
    bond_types = ("NO_BOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
    n_nodes = np.zeros(16, dtype=np.int64)
    atoms = np.zeros(len(atom_types), dtype=np.int64)
    edges = np.zeros(len(bond_types), dtype=np.int64)
    valencies = np.zeros(43, dtype=np.int64)
    with train_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mol = Chem.RemoveHs(Chem.MolFromSmiles(row["smiles"], sanitize=False))
            count = mol.GetNumAtoms()
            n_nodes[count] += 1
            edges[0] += count * (count - 1) - 2 * mol.GetNumBonds()
            for atom in mol.GetAtoms():
                atoms[atom_types.index(atom.GetSymbol())] += 1
                valence = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
                valencies[int(valence)] += 1
            for bond in mol.GetBonds():
                edges[bond_types.index(str(bond.GetBondType()))] += 2
    histograms = dict(
        n_nodes=n_nodes,
        node_types=atoms,
        edge_types=edges,
        valency_distribution=valencies,
    )
    stats = {}
    for i, (key, counts) in enumerate(histograms.items()):
        tensor = paddle.to_tensor(counts / counts.sum(), dtype="float32")
        # Paddle serializes tensor names in the state dictionary.
        tensor.name = f"generated_tensor_{i}"
        stats[key] = tensor
    paddle.save(stats, str(destination))


def nmr_inputs(archive, stage, source):
    full = stage / "inputs/diffnmr_full"
    full.mkdir(parents=True, exist_ok=True)
    small = stage / "inputs/diffnmr"
    small.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = full / f"{split}.csv"
        with archive.open(f"{source['directory']}/{path.name}") as src, path.open(
            "wb"
        ) as dst:
            shutil.copyfileobj(src, dst)
        if split != "test":
            with path.open(encoding="utf-8", newline="") as f:
                write_csv(small / path.name, list(islice(csv.DictReader(f), 8)))
    nmr_statistics(full / "train.csv", small / "statistics_no_h.pdparams")


def md17_inputs(archive_path, stage, specs):
    import numpy as np

    by_member = {}
    for spec in specs:
        dest = stage / spec["paths"][0]
        molecule = dest.parent.name
        raw_name = "benzene2017" if molecule == "benzene_old" else molecule
        by_member.setdefault(f"md17/md17_{raw_name}.npz", []).append(
            (dest, spec["rows"])
        )
    # The source is gzip-compressed tar. Read each of the eight molecules once.
    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            if member.name not in by_member:
                continue
            with tempfile.TemporaryFile() as temp, tar.extractfile(member) as src:
                shutil.copyfileobj(src, temp, length=1 << 20)
                temp.seek(0)
                with np.load(temp, allow_pickle=False) as packed:
                    outputs = {
                        dest: {"z": packed["z"]} for dest, _ in by_member[member.name]
                    }
                    for key in ("R", "E", "F"):
                        values = packed[key]
                        for dest, rows in by_member[member.name]:
                            outputs[dest][key] = values[rows]
                        del values
                    for dest, arrays in outputs.items():
                        np.savez_compressed(dest, **arrays)


def qm9_inputs(archive_path, stage, specs):
    import numpy as np

    # Use the production DimeNet split exporter, including its eV units.
    from ppmat.datasets.script_split_qm9 import TARGETS
    from ppmat.datasets.script_split_qm9 import split_indices
    from ppmat.datasets.script_split_qm9 import xyz_block

    with np.load(archive_path, allow_pickle=False) as packed:
        arrays = {key: packed[key] for key in ("N", "R", "Z", "id", *TARGETS)}
    indices = split_indices(len(arrays["N"]), seed=42)
    offsets = np.r_[0, np.cumsum(arrays["N"], dtype=np.int64)]
    for spec in specs:
        path = stage / spec["paths"][0]
        rows = []
        for index in indices[path.stem][:8]:
            xyz, identifier = xyz_block(arrays, offsets, index)
            rows.append(
                dict(
                    standard_xyz=xyz,
                    molecule_id=identifier,
                    **{key: float(arrays[key][index]) for key in TARGETS},
                )
            )
        write_csv(path, rows)


def mptrj_inputs(archive, stage, source):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    # Both benchmark splits select distinct frames from the published validation
    # archive. Only decode materials referenced by a stable material/frame ID.
    frames = source["frames"]
    wanted = {entry.split("/")[0] for ids in frames.values() for entry in ids}
    matched = {}
    with archive.open("MPtrj_2022.9_full/val.json") as src:
        material = None
        for line in src:
            if line.startswith(b'  "'):
                material = line.split(b'"', 2)[1].decode()
                if material in wanted:
                    lines = [line]
            elif material in wanted:
                lines.append(line)
                if line.startswith(b"  }"):
                    lines[-1] = b"  }"
                    matched.update(json.loads(b"{" + b"".join(lines) + b"}"))
                    wanted.remove(material)
                    if not wanted:
                        break
    for split, ids in frames.items():
        subset = {}
        images = []
        for index, entry in enumerate(ids):
            material, key = entry.split("/")
            row = matched[material][key]
            if index < 8:
                subset.setdefault(material, {})[key] = row
            structure = row["structure"]
            sites = structure["sites"]
            atoms = Atoms(
                [s["species"][0]["element"] for s in sites],
                positions=[s["xyz"] for s in sites],
                cell=structure["lattice"]["matrix"],
                pbc=True,
            )
            atoms.calc = SinglePointCalculator(
                atoms, energy=row["uncorrected_total_energy"], forces=row["force"]
            )
            images.append(atoms)
        write_json(stage / "inputs/mptrj" / f"{split}.json", subset)
        write(stage / "inputs/potential" / f"{split}.xyz", images, format="extxyz")


def prepare_source(source, archive_path, stage):
    specs = source["outputs"]
    for spec in specs:
        (stage / spec["paths"][0]).parent.mkdir(parents=True, exist_ok=True)
    fmt = source["format"]
    if fmt == "md17":
        md17_inputs(archive_path, stage, specs)
    elif fmt == "qm9":
        qm9_inputs(archive_path, stage, specs)
    else:
        with zipfile.ZipFile(archive_path) as archive:
            if fmt == "msd_nmr":
                nmr_inputs(archive, stage, source)
            elif fmt == "mptrj":
                mptrj_inputs(archive, stage, source)
            else:
                for spec in specs:
                    dest = stage / spec["paths"][0]
                    if fmt == "sfin":
                        sfin_split(archive, dest)
                    elif fmt == "jarvis":
                        jarvis_file(archive, archive_path, dest, spec)
                    else:
                        split_file(source, archive, dest, spec)
    for spec in specs:
        first, *aliases = spec["paths"]
        path = stage / first
        if not matches(path, spec):
            raise ValueError(f"Prepared input differs from its pinned SHA-256: {first}")
        for alias in aliases:
            dest = stage / alias
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


def prepare_inputs(work_dir, archive_dir=None, datasets=None, offline=False):
    """Populate relocatable inputs/ and datasets/ under work_dir, verifying each."""
    from filelock import FileLock

    work_dir = Path(work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = (
        Path(archive_dir) if archive_dir is not None else work_dir / "archives"
    )
    sources = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    names = list(dict.fromkeys(datasets if datasets is not None else sources))
    for name in names:
        source = sources[name]
        checks = [(path, spec) for spec in source["outputs"] for path in spec["paths"]]
        lock_dir = work_dir / ".locks"
        lock_dir.mkdir(exist_ok=True)
        with FileLock(str(lock_dir / (name + ".lock"))):
            if all(matches(work_dir / path, spec) for path, spec in checks):
                print(f"{name}: verified prepared inputs", flush=True)
                continue
            archive = get_archive(source, archive_dir, offline)
            print(f"{name}: preparing from {archive}", flush=True)
            with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
                stage = Path(tmp)
                prepare_source(source, archive, stage)
                for i, (relative, _) in enumerate(checks):
                    dest = work_dir / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.is_dir():
                        # A stale SFIN directory may include extra matched images.
                        dest.replace(stage / f"replaced-{i}")
                    (stage / relative).replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--archive-dir", type=Path, help="Use or populate a shared public-archive cache"
    )
    parser.add_argument(
        "--dataset",
        choices=list(json.loads(SOURCE_FILE.read_text())),
        action="append",
        help="Prepare a single dataset (repeatable); default: all",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require existing verified inputs or source archives",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    prepare_inputs(args.work_dir, args.archive_dir, args.dataset, args.offline)


if __name__ == "__main__":
    main()
