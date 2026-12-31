import gzip
import hashlib
import multiprocessing
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

from ppmat.utils import download
from ppmat.utils.download import _uncompress_file_zip


def test_uncompress_single_directory_preserves_archive_root(tmp_path):
    archive_path = tmp_path / "model.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("model/", b"")
        archive.writestr("model/checkpoints/best.pdparams", b"weights")
        archive.writestr("model/model.yaml", b"Model: {}")

    extracted_path = _uncompress_file_zip(str(archive_path))

    assert Path(extracted_path) == tmp_path / "model"
    assert (tmp_path / "model" / "model" / "model.yaml").exists()


def test_single_file_zip_returns_the_extracted_file(tmp_path, monkeypatch):
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sample.xyz", b"molecule")

    url = f"https://example.com/{path.name}"
    expected = tmp_path / "sample" / "sample.xyz"
    assert Path(download.get_path_from_url(url, tmp_path)) == expected
    assert expected.read_bytes() == b"molecule"
    monkeypatch.setattr(download, "DATASETS_HOME", str(tmp_path))
    assert Path(download.get_datasets_path_from_url(url)) == expected

    # A peer must return the file published by rank zero, not just its parent.
    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "1")
    assert Path(download.get_path_from_url(url, tmp_path)) == expected


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("charge", [True, False])
@pytest.mark.parametrize("bond", [True, False])
def test_tmqm_loads_enabled_properties(tmp_path, monkeypatch, local, charge, bond):
    from ppmat.datasets import TmqmDataset

    path = tmp_path / "tmQM.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("tmqm_train_108k/", b"")
        archive.writestr(
            "tmqm_train_108k/tmQM.xyz", "2\nElectronic_E=-1.5\nH 0 0 0\nH 0 0 0.74\n"
        )
        archive.writestr("tmqm_train_108k/tmQM_X.q", "CSD_code = A\nH 0.1\nH -0.1\n")
        archive.writestr(
            "tmqm_train_108k/tmQM_X.BO", "CSD_code = A\n1 H 1 H 2 1\n2 H 1 H 1 1\n"
        )
    monkeypatch.setattr(download, "DATASETS_HOME", str(tmp_path))
    monkeypatch.setattr(
        download, "_download", lambda *args: pytest.fail("Unexpected download")
    )
    monkeypatch.setattr(TmqmDataset, "md5", hashlib.md5(path.read_bytes()).hexdigest())
    xyz = tmp_path / "tmQM/tmqm_train_108k/tmQM.xyz"
    if local:
        shutil.unpack_archive(path, tmp_path / "tmQM")
        path.unlink()

    dataset = TmqmDataset(
        path=str(xyz if local else tmp_path / "missing/tmQM.xyz"),
        electronic_e_key="energy",
        use_atomic_charge=charge,
        use_chemical_bonding=bond,
    )
    assert Path(dataset.path) == xyz
    assert dataset.property_data["energy"] == [-1.5]
    assert dataset.charge_data == ([[0.1, -0.1]] if charge else None)
    if bond:
        assert dataset.bond_data[0][0]["neighbors"][0]["bond_order"] == 1.0
    else:
        assert dataset.bond_data is None


def test_plain_gzip_extracts_once_and_preserves_the_original_suffix(
    tmp_path, monkeypatch
):
    path = tmp_path / "tmQM_X.q.gz"
    path.write_bytes(gzip.compress(b"charges"))
    url = f"https://example.com/{path.name}"
    target = path.with_suffix("")
    assert Path(download.get_path_from_url(url, tmp_path, decompress=False)) == path
    assert not target.exists()
    assert Path(download.get_path_from_url(url, tmp_path)) == target
    assert target.read_bytes() == b"charges"
    assert path.exists()

    def forbidden(*args, **kwargs):
        raise AssertionError("Repeated gzip extraction")

    monkeypatch.setattr(download, "_uncompress_file_gzip", forbidden)
    assert Path(download.get_path_from_url(url, tmp_path)) == target

    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "1")
    assert Path(download.get_path_from_url(url, tmp_path)) == target
    cache_path = Path(f"{path}.extract.json")
    cache_path.unlink()
    with pytest.raises(RuntimeError, match="extraction cache"):
        download.get_path_from_url(url, tmp_path)
    assert not cache_path.exists()


@pytest.mark.parametrize("name", ["reference", "reference.tmp"])
def test_gzip_detection_preserves_input_without_gz_suffix(tmp_path, name):
    path = tmp_path / name
    compressed = gzip.compress(b"data")
    path.write_bytes(compressed)
    target = download.get_path_from_url(f"https://example.com/{name}", tmp_path)
    assert Path(target).read_bytes() == b"data"
    assert path.read_bytes() == compressed


def test_plain_file_with_gz_suffix_is_not_extracted(tmp_path):
    plain = tmp_path / "plain.gz"
    plain.write_bytes(b"plain text")
    url = "https://example.com/plain.gz"
    assert download.get_path_from_url(url, tmp_path) == str(plain)


def test_plain_gzip_failed_refresh_keeps_previous_file(tmp_path):
    path = tmp_path / "points.csv.gz"
    path.write_bytes(gzip.compress(b"first"))
    target = Path(download._decompress(str(path)))
    assert target == tmp_path / "points.csv"
    path.write_bytes(gzip.compress(b"second version"))
    assert Path(download._decompress(str(path))).read_bytes() == b"second version"
    path.write_bytes(gzip.compress(b"broken")[:-5])
    with pytest.raises(EOFError):
        download._decompress(str(path))
    assert target.read_bytes() == b"second version"
    assert not (tmp_path / "points.csv.gz.tmp").exists()


@pytest.fixture(params=["zip", "tar.gz"])
def cached_archive(tmp_path, request):
    source_path = tmp_path / "source"
    source_path.mkdir()
    (source_path / "source.txt").write_text("dataset")
    archive_path = tmp_path / f"dataset.{request.param}"
    if request.param == "zip":
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.write(source_path, "dataset")
            archive.write(source_path / "source.txt", "dataset/source.txt")
    else:
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(source_path, arcname="dataset")
    return archive_path


def test_download_reuses_completed_extraction(cached_archive, monkeypatch):
    url = f"https://example.com/{cached_archive.name}"
    extracted_path = download.get_path_from_url(url, str(cached_archive.parent))
    extracted_file = next(Path(extracted_path).rglob("source.txt"))
    original_stat = extracted_file.stat()

    def reject_extraction(*args, **kwargs):
        raise AssertionError("Completed archives must not be extracted again")

    monkeypatch.setattr(download, "_uncompress_file_zip", reject_extraction)
    monkeypatch.setattr(download, "_uncompress_file_tar", reject_extraction)

    assert download.get_path_from_url(url, str(cached_archive.parent)) == extracted_path
    assert extracted_file.read_text() == "dataset"
    assert extracted_file.stat().st_mtime_ns == original_stat.st_mtime_ns


@pytest.mark.parametrize("invalidate", ["archive", "directory", "metadata"])
def test_download_rebuilds_stale_extraction(cached_archive, invalidate, monkeypatch):
    extracted_path = download._decompress(str(cached_archive))
    if invalidate == "archive":
        archive_stat = cached_archive.stat()
        os.utime(
            cached_archive,
            ns=(archive_stat.st_atime_ns, archive_stat.st_mtime_ns + 1_000_000_000),
        )
    elif invalidate == "directory":
        shutil.rmtree(download._get_extract_dir(str(cached_archive)))
    else:
        Path(f"{cached_archive}.extract.json").write_text("incomplete")

    calls = []
    extractor_name = (
        "_uncompress_file_zip"
        if cached_archive.suffix == ".zip"
        else "_uncompress_file_tar"
    )
    extractor = getattr(download, extractor_name)

    def record_extraction(path):
        calls.append(path)
        return extractor(path)

    monkeypatch.setattr(download, extractor_name, record_extraction)

    url = f"https://example.com/{cached_archive.name}"
    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "1")
    with pytest.raises(RuntimeError, match="extraction cache"):
        download.get_path_from_url(url, cached_archive.parent)
    assert not calls

    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "0")
    assert download.get_path_from_url(url, cached_archive.parent) == extracted_path
    assert calls == [str(cached_archive)]
    assert next(Path(extracted_path).rglob("source.txt")).read_text() == "dataset"


def _download_with_late_peer(rank, archive_path, cache_dir, barrier, published):
    os.environ["PADDLE_RANK_IN_NODE"] = str(rank)
    download.misc.dist.get_world_size = lambda: 2
    download.misc.dist.barrier = lambda: barrier.wait(timeout=10)

    def publish_archive(url, path, md5sum):
        target = Path(path) / archive_path.name
        shutil.copyfile(archive_path, target)
        published.set()
        return str(target)

    download._download = publish_archive
    if rank == 1:
        assert published.wait(timeout=10)
    extracted_path = download.get_path_from_url(
        f"https://example.com/{archive_path.name}", str(cache_dir)
    )
    assert next(Path(extracted_path).rglob("source.txt")).read_text() == "dataset"


def test_first_download_waits_for_late_peer(cached_archive, tmp_path):
    cache_dir = tmp_path / "downloads"
    cache_dir.mkdir()
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    published = context.Event()
    processes = [
        context.Process(
            target=_download_with_late_peer,
            args=(rank, cached_archive, cache_dir, barrier, published),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=30)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
