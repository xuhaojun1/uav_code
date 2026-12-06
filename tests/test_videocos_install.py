"""Offline deployment-contract tests; no downloads or Blender required."""

import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from scripts.bootstrap_videocos import checked, extract_query_demo, extract_tar


def demo_zip(path, *, mixed=False, corrupt=False):
    records = [{"task": "T1", "id": "query-1"}]
    if mixed:
        records.append({"task": "T5", "id": "update-1"})
    files = {
        "demo/examples/rooms/room1/bench_records.json": json.dumps(records).encode(),
        "demo/examples/rooms/room1/scene.blend": b"fixture-scene",
        "demo/examples/rooms/room1/scene.py": b"# fixture scene code",
        "demo/examples/T5/other/bench_records.json": b'[{"task":"T5","id":"update-2"}]',
        "demo/reference_outputs/render.mp4": b"not-needed",
    }
    checksum_lines = []
    for name, data in files.items():
        digest = "0" * 64 if corrupt and name.endswith(".blend") else hashlib.sha256(data).hexdigest()
        checksum_lines.append(f"{digest}  {name}")
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("demo/SHA256SUMS", "\n".join(checksum_lines))


def test_demo_only_extracts_queries(tmp_path):
    archive, destination = tmp_path / "demo.zip", tmp_path / "demo"
    demo_zip(archive)
    assert extract_query_demo(archive, destination) == [{"id": "query-1", "family": "T1"}]
    assert sorted(path.name for path in destination.rglob("*") if path.is_file()) == [
        "bench_records.json", "scene.blend", "scene.py",
    ]
    assert extract_query_demo(archive, destination) == [{"id": "query-1", "family": "T1"}]


def test_demo_never_overwrites_modified_evidence(tmp_path):
    archive, destination = tmp_path / "demo.zip", tmp_path / "demo"
    demo_zip(archive)
    extract_query_demo(archive, destination)
    scene = destination / "examples/rooms/room1/scene.blend"
    scene.write_bytes(b"user-change")
    with pytest.raises(ValueError, match="overwrite modified"):
        extract_query_demo(archive, destination)
    assert scene.read_bytes() == b"user-change"


@pytest.mark.parametrize("option, message", [("mixed", "Mixed query/update"), ("corrupt", "checksum mismatch")])
def test_demo_rejects_invalid_bundle(tmp_path, option, message):
    archive = tmp_path / "demo.zip"
    demo_zip(archive, **{option: True})
    with pytest.raises(ValueError, match=message):
        extract_query_demo(archive, tmp_path / "demo")


def test_tar_rejects_traversal(tmp_path):
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as bundle:
        member = tarfile.TarInfo("../outside")
        member.size = 1
        bundle.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe tar member"):
        extract_tar(archive, tmp_path / "source")
    assert not (tmp_path / "outside").exists()


def test_tar_rejects_external_symlink(tmp_path):
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as bundle:
        member = tarfile.TarInfo("link")
        member.type, member.linkname = tarfile.SYMTYPE, "/etc/passwd"
        bundle.addfile(member)
    with pytest.raises(tarfile.FilterError):
        extract_tar(archive, tmp_path / "source")


def test_archive_hash_checked(tmp_path):
    archive = tmp_path / "input"
    archive.write_bytes(b"checked")
    checked(archive, hashlib.sha256(b"checked").hexdigest())
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        checked(archive, "0" * 64)
