"""Extract Ubuntu graphics dependencies into a project sysroot, without sudo.

This never upgrades the machine's NVIDIA driver or installs system packages.
Vulkan -RenderOffscreen is the tested path; Xvfb is optional and not required.
"""

import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()
root = Path(args.root).resolve()
if root in {Path("/"), Path.home()} or len(root.parts) < 4:
    raise SystemExit("An explicit project root is required")
debs, sysroot = root / "runtime/debs", root / "runtime/sysroot"
debs.mkdir(parents=True, exist_ok=True)
sysroot.mkdir(parents=True, exist_ok=True)
packages = [
    "libvulkan1",
    "libunwind8",
    "libgl1",
    "libegl1",
    "libglx0",
    "libglvnd0",
    "libxcb1",
    "libxcb-randr0",
    "libxcb-xfixes0",
    "libxcb-shape0",
    "libxcb-render0",
    "libxcb-render-util0",
    "libxcb-util1",
    "libxcb-image0",
    "libxcb-keysyms1",
    "libxcb-icccm4",
    "libxcb-xkb1",
    "libxkbcommon0",
    "libxkbcommon-x11-0",
    "libxcursor1",
    "libxi6",
    "libxinerama1",
    "libxrandr2",
    "libxss1",
]
for package in packages:
    if not list(debs.glob(package + "_*.deb")):
        subprocess.run(["apt-get", "download", package], cwd=debs, check=True)
# Current Ubuntu apt indices can reference a removed SDL2 update; use the known
# base release only if an ordinary download fails. Never disable TLS checks.
if not list(debs.glob("libsdl2-2.0-0_*.deb")):
    result = subprocess.run(["apt-get", "download", "libsdl2-2.0-0"], cwd=debs, check=False)
    if result.returncode:
        subprocess.run(["apt-get", "download", "libsdl2-2.0-0=2.0.20+dfsg-2build1"], cwd=debs, check=True)
for package in sorted(debs.glob("*.deb")):
    subprocess.run(["dpkg-deb", "-x", str(package), str(sysroot)], check=True)
print(json.dumps({"sysroot": str(sysroot), "packages": len(list(debs.glob("*.deb")))}))
