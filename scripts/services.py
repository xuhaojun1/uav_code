"""Start/status/stop only this project's detached local services, with PID ownership checks."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import requests

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["start", "status", "stop"])
parser.add_argument("--root", required=True)
parser.add_argument("--only", choices=["airsim", "models", "all"], default="all")
parser.add_argument("--vision-gpu", default="1")
parser.add_argument("--code-gpu", default="2")
parser.add_argument("--display", default=":97")
parser.add_argument(
    "--xvfb", action="store_true", help="Opt in to a virtual X display (not needed for Vulkan offscreen)"
)
parser.add_argument("--no-xvfb", action="store_true", help=argparse.SUPPRESS)
args = parser.parse_args()
root = Path(args.root).resolve()
runtime = root / "runtime"
runtime.mkdir(parents=True, exist_ok=True)
manifest_path = runtime / "services.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
python = root / "runtime/venv-stable/bin/python"


def own_process(entry):
    try:
        cmdline = Path(f"/proc/{entry['pid']}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        return str(root) in cmdline and entry["executable_hint"] in cmdline
    except (FileNotFoundError, PermissionError):
        return False


def start(name, command, environment):
    if name in manifest and own_process(manifest[name]):
        print(f"{name}: already running pid={manifest[name]['pid']}")
        return
    log_path = runtime / f"{name}.log"
    with log_path.open("a") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
        )
    manifest[name] = {
        "pid": process.pid,
        "command": command,
        "log": str(log_path),
        "executable_hint": Path(command[0]).name,
        "started_at": time.time(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"service": name, "pid": process.pid, "log": str(log_path)}), flush=True)


if args.command == "start":
    if not python.exists():
        raise SystemExit("Run bootstrap_remote.py first (venv-stable)")
    environment = dict(
        os.environ,
        HF_HOME=str(runtime / "cache/huggingface"),
        HF_HUB_DISABLE_XET="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if args.only in {"airsim", "all"}:
        executable_manifest = json.loads((runtime / "airsim_manifest.json").read_text())
        executable = executable_manifest["executables"][0]
        sysroot = runtime / "sysroot"
        graphics = dict(environment)
        graphics["LD_LIBRARY_PATH"] = (
            str(sysroot / "usr/lib/x86_64-linux-gnu") + ":" + environment.get("LD_LIBRARY_PATH", "")
        )
        graphics["XDG_RUNTIME_DIR"] = str(runtime / "xdg")
        graphics["XDG_CONFIG_HOME"] = str(runtime / "config")
        graphics["XDG_CACHE_HOME"] = str(runtime / "cache")
        graphics["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
        graphics["PATH"] = str(sysroot / "usr/bin") + ":" + environment.get("PATH", "")
        for name in ["xdg", "config", "unreal"]:
            (runtime / name).mkdir(exist_ok=True)
        (runtime / "xdg").chmod(0o700)
        if args.xvfb and not args.no_xvfb:
            graphics["DISPLAY"] = args.display
            xvfb = sysroot / "usr/bin/Xvfb"
            start(
                "xvfb",
                [
                    str(xvfb),
                    args.display,
                    "-screen",
                    "0",
                    "1024x768x24",
                    "-ac",
                    "-nolisten",
                    "tcp",
                    "-fp",
                    "built-ins",
                    "-xkbdir",
                    str(sysroot / "usr/share/X11/xkb"),
                ],
                graphics,
            )
            for _ in range(15):
                if Path(f"/tmp/.X11-unix/X{args.display.lstrip(':')}").exists():
                    break
                time.sleep(1)
        start(
            "airsim",
            [
                executable,
                "-settings=" + str(root / "configs/airsim_settings.json"),
                "-RenderOffscreen",
                "-windowed",
                "-ResX=640",
                "-ResY=360",
                "-graphicsadapter=0",
                "-nosound",
                "-NoVSync",
                "-abslog=" + str(runtime / "airsim_engine.log"),
                "-UserDir=" + str(runtime / "unreal"),
            ],
            graphics,
        )
    if args.only in {"models", "all"}:
        models = json.loads((runtime / "model_manifest.json").read_text())
        for kind, gpu, port in [("vision", args.vision_gpu, 8761), ("code", args.code_gpu, 8762)]:
            model_env = dict(environment, CUDA_VISIBLE_DEVICES=gpu)
            start(
                kind,
                [
                    str(python),
                    str(root / "scripts/gpu_model_server.py"),
                    "--model",
                    models[kind]["path"],
                    "--kind",
                    kind,
                    "--port",
                    str(port),
                ],
                model_env,
            )
elif args.command == "stop":
    selected = (
        {"airsim", "xvfb"}
        if args.only == "airsim"
        else {"vision", "code"}
        if args.only == "models"
        else set(manifest)
    )
    for name, entry in manifest.items():
        if name in selected and own_process(entry):
            try:
                os.kill(entry["pid"], signal.SIGTERM)
                for _ in range(30):
                    if not own_process(entry):
                        break
                    time.sleep(0.2)
                if own_process(entry):
                    raise SystemExit(
                        f"{name}: termination requested but process is still exiting; retry status before restarting"
                    )
                print(f"Stopped own service {name}, pid={entry['pid']}")
            except ProcessLookupError:
                print(f"{name}: already stopped")
else:
    for name, entry in manifest.items():
        print(
            json.dumps(
                {"name": name, "pid": entry["pid"], "running": own_process(entry), "log": entry["log"]}
            )
        )
    for name, port in [("vision", 8761), ("code", 8762)]:
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=3)
            print(json.dumps({name: response.json()}))
        except (requests.RequestException, ValueError) as exc:
            print(json.dumps({name: str(exc)}))
    try:
        with socket.create_connection(("127.0.0.1", 41451), timeout=3):
            print("AirSim RPC port 41451 is reachable")
    except OSError as exc:
        print(f"AirSim unavailable: {exc}")
