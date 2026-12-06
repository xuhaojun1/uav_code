"""Install a pinned, query-only VideoCoS runtime without sudo or model downloads.

Run on Linux with a source archive produced by ``git archive`` at SOURCE_COMMIT.
Upstream source is installed separately, not vendored into the UAV repository.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

SOURCE_COMMIT = "91e105d6c9637030207d31c249937960ebd35507"
SOURCE_SHA256 = "4d5babff02f6d84dfd3a3eaaa476cc0dad71813ea464d6147474f224a7ab6570"
BLENDER_NAME = "blender-4.5.14-linux-x64"
BLENDER_SHA256 = "9ba871ff2ecd36526b77432745980b7e6664ecd0c7ca11c48849073dcfe06da3"
BLENDER_URL = f"https://download.blender.org/release/Blender4.5/{BLENDER_NAME}.tar.xz"
DEMO_COMMIT = "d96a0f74996bd7185a5cc91fdbfaac6565b83fc4"
DEMO_SHA256 = "70cda44b6f00da4f1a83f54f1710bed6d1cca193dd14b5c006f17bdb336bad1e"
DEMO_URL = f"https://hf-mirror.com/datasets/Shoubin/VideoCoS-demo/resolve/{DEMO_COMMIT}/VideoCoS-demo.zip"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def download(url, path, expected):
    if path.is_file():
        checked(path, expected)
        return
    partial = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        ["curl", "-L", "--fail", "--retry", "2", "--connect-timeout", "20", "--max-time", "1200",
         "--proto", "=https", "--proto-redir", "=https", "-C", "-", "-o", str(partial), url],
        check=True,
    )
    checked(partial, expected)
    partial.rename(path)


def extract_tar(archive, destination):
    """Reject traversal and special files; tar's data filter checks internal links."""
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as bundle:
        members = bundle.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or not (
                member.isfile() or member.isdir() or member.issym() or member.islnk()
            ):
                raise ValueError(f"Unsafe tar member: {member.name}")
        bundle.extractall(destination, members=members, filter="data")


def extract_query_demo(archive, destination):
    """Extract only scenes with T1-T4 records, not videos or update/reference outputs."""
    queries = []
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        checksums = {}
        for line in bundle.read("demo/SHA256SUMS").decode().splitlines():
            digest, name = line.split(maxsplit=1)
            checksums[name.lstrip("*")] = digest
        for name in sorted(names):
            if not name.startswith("demo/examples/") or not name.endswith("/bench_records.json"):
                continue
            records = json.loads(bundle.read(name))
            selected = [record for record in records if record["task"] in {"T1", "T2", "T3", "T4"}]
            if not selected:
                continue
            if len(selected) != len(records):
                raise ValueError("Mixed query/update records: refusing to rewrite upstream data")
            parent = PurePosixPath(name).parent
            for filename in ("bench_records.json", "scene.blend", "scene.py"):
                source = str(parent / filename)
                relative = PurePosixPath(source).relative_to("demo")
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe zip member: {source}")
                data = bundle.read(source)
                if checksums.get(source) != hashlib.sha256(data).hexdigest():
                    raise ValueError(f"Demo file checksum mismatch: {source}")
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f"Refusing to overwrite modified evidence: {target}")
                if not target.exists():
                    target.write_bytes(data)
            queries.extend({"id": record["id"], "family": record["task"]} for record in selected)
    if not queries:
        raise ValueError("No query scenes in demo archive")
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-archive", required=True)
    parser.add_argument("--demo-archive", help="Optional locally downloaded, SHA256-checked demo zip")
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if root == Path.home() or len(root.parts) < 4 or platform.system() != "Linux":
        raise SystemExit("An explicit Linux project directory is required")
    if platform.machine() != "x86_64":
        raise SystemExit("This pinned Blender runtime requires Linux x86_64")
    downloads = root / "third_party/videocos/downloads"
    runtime = root / "runtime/videocos"
    source = root / "third_party/videocos" / SOURCE_COMMIT
    demo = root / "benchmarks/videocos/demo"
    for folder in (downloads, runtime):
        folder.mkdir(parents=True, exist_ok=True)
    archive = Path(args.source_archive).resolve()
    checked(archive, SOURCE_SHA256)
    if not source.exists():
        extract_tar(archive, source)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            if member.isfile():
                data = bundle.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != sha256(source / member.name):
                    raise ValueError(f"Upstream checkout modified: {member.name}")
    blender_archive = downloads / f"{BLENDER_NAME}.tar.xz"
    download(BLENDER_URL, blender_archive, BLENDER_SHA256)
    blender = runtime / "blender" / BLENDER_NAME
    if not blender.exists():
        extract_tar(blender_archive, runtime / "blender")
    # This container lacks libxkbcommon. Extract one apt-verified package into
    # a dedicated sysroot, not the OS or the existing AirSim graphics sysroot.
    sysroot = runtime / "sysroot"
    debs = runtime / "debs"
    debs.mkdir(exist_ok=True)
    if not list(debs.glob("libxkbcommon0_*.deb")):
        subprocess.run(["apt-get", "download", "libxkbcommon0"], cwd=debs, check=True)
    packages = sorted(debs.glob("libxkbcommon0_*.deb"))
    if len(packages) != 1:
        raise ValueError("Expected exactly one libxkbcommon package")
    subprocess.run(["dpkg-deb", "-x", str(packages[0]), str(sysroot)], check=True)
    launcher = runtime / "launcher"
    launcher.mkdir(exist_ok=True)
    launcher_source = Path(__file__).with_name("videocos_blender_launcher.sh")
    shutil.copy2(launcher_source, launcher / "blender")
    (launcher / "blender").chmod(0o755)
    venv = runtime / "venv"
    if not (venv / "bin/python").is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    python = str(venv / "bin/python")
    subprocess.run([python, "-m", "pip", "install", "pytest==8.3.5", "imageio-ffmpeg==0.6.0"], check=True)
    ffmpeg = subprocess.check_output(
        [python, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"], text=True,
    ).strip()
    link = venv / "bin/ffmpeg"
    if link.exists() and link.resolve() != Path(ffmpeg).resolve():
        raise ValueError(f"Refusing to replace existing ffmpeg: {link}")
    if not link.exists():
        link.symlink_to(ffmpeg)
    manifest = {
        "source_commit": SOURCE_COMMIT, "source_archive_sha256": SOURCE_SHA256, "source": str(source),
        "blender": str(launcher), "blender_binary": str(blender / "blender"),
        "blender_archive_sha256": BLENDER_SHA256, "python": python,
        "graphics_sysroot": str(sysroot), "graphics_deb_sha256": sha256(packages[0]),
        "ffmpeg": str(link), "demo": str(demo), "demo_commit": DEMO_COMMIT,
        "demo_archive_sha256": DEMO_SHA256, "query_only": True, "docker_installed": False,
        "perception_models_installed": False, "video_generation_installed": False, "demo_ready": False,
    }
    if not args.skip_demo:
        try:
            demo_archive = Path(args.demo_archive) if args.demo_archive else downloads / "VideoCoS-demo.zip"
            if args.demo_archive:
                checked(demo_archive, DEMO_SHA256)
            else:
                download(DEMO_URL, demo_archive, DEMO_SHA256)
            manifest["query_tasks"] = extract_query_demo(demo_archive, demo)
            manifest["demo_ready"] = True
        except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
            manifest["demo_error"] = f"{type(exc).__name__}: {exc}"
            print("Query runtime installed; demo not ready:", manifest["demo_error"], flush=True)
    (runtime / "install.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
