#!/usr/bin/env bash
# Installed as runtime/videocos/launcher/blender. Only this process sees the sysroot.
set -euo pipefail
runtime_dir="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
lib_dir="$runtime_dir/sysroot/usr/lib/x86_64-linux-gnu"
exec env LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$runtime_dir/blender/blender-4.5.14-linux-x64/blender" "$@"
