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

    assert download._decompress(str(cached_archive)) == extracted_path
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
