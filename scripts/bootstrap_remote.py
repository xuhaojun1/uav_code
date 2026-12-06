"""Create an isolated environment and unpack an existing AirSim archive, without sudo."""

import argparse
import json
import os
import subprocess
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--python", default="/opt/conda/bin/python")
parser.add_argument("--blocks-zip")
parser.add_argument("--vlm", action="store_true")
parser.add_argument("--env-name", default="venv-stable")
args = parser.parse_args()
root = Path(args.root).resolve()
if root in (Path("/"), Path.home()) or len(root.parts) < 4:
    raise SystemExit("An explicit isolated project directory is required")
for name in ["runtime", "assets", "runs", "models", "runtime/cache/pip", "runtime/cache/huggingface"]:
    (root / name).mkdir(parents=True, exist_ok=True)
if "/" in args.env_name or args.env_name.startswith("."):
    raise ValueError("env-name must be a plain directory name")
env_dir = root / "runtime" / args.env_name
if not (env_dir / "bin/python").exists():
    subprocess.run([args.python, "-m", "venv", "--system-site-packages", str(env_dir)], check=True)
environment = dict(os.environ, PIP_CACHE_DIR=str(root / "runtime/cache/pip"))
extra = ".[dev,vlm]" if args.vlm else ".[dev]"
subprocess.run(
    [str(env_dir / "bin/python"), "-m", "pip", "install", "-e", extra], cwd=root, env=environment, check=True
)
if args.blocks_zip:
    asset_dir = root / "assets/airsim"
    asset_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.blocks_zip) as archive:
        for info in archive.infolist():
            destination = (asset_dir / info.filename).resolve()
            if not destination.is_relative_to(asset_dir.resolve()):
                raise ValueError("Archive traversal rejected")
            if destination.exists():
                continue
            archive.extract(info, asset_dir)
            if info.external_attr >> 16:
                destination.chmod((info.external_attr >> 16) & 0o777)
    executables = list(asset_dir.glob("**/Binaries/Linux/Blocks"))
    for executable in executables:
        executable.chmod(0o755)
    (root / "runtime/airsim_manifest.json").write_text(
        json.dumps({"archive": args.blocks_zip, "executables": [str(p) for p in executables]}, indent=2)
    )
print(json.dumps({"root": str(root), "python": str(env_dir / "bin/python"), "vlm": args.vlm}))
