#!/usr/bin/env bash
set -euo pipefail

# Overlay the existing model environment without modifying it. The new venv
# owns PyAV; its Python base alone does not inherit another venv's packages.
UAV_ROOT="${UAV_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
UAV_PY="${UAV_BENCH_PYTHON:-$UAV_ROOT/benchmarks/sis/.venv/bin/python}"
UAV_RUNTIME_SITE="${UAV_RUNTIME_SITE:-$UAV_ROOT/runtime/venv-stable/lib/python3.11/site-packages}"
# The old selection is a regression set, not unseen efficacy data. Override it
# with an independently frozen selection before claiming a new benchmark gain.
UAV_SELECTION="${UAV_BENCH_SELECTION:-$UAV_ROOT/benchmarks/sis/data/smoke_2per_task_seed20261206.jsonl}"
UAV_OUTPUT="${UAV_BENCH_OUTPUT:-$UAV_ROOT/benchmarks/sis/runs/smoke_protocol_v02}"
test -x "$UAV_PY"
test -f "$UAV_SELECTION"
test -d "$UAV_RUNTIME_SITE"
cd "$UAV_ROOT"

PYTHONPATH="$UAV_ROOT:$UAV_RUNTIME_SITE${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES="${UAV_BENCH_GPU:-3}" \
"$UAV_PY" -u -m uav_codemem.benchmarks.sis_eval \
  --data "$UAV_ROOT/benchmarks/sis/data" \
  --selection "$UAV_SELECTION" \
  --model "$UAV_ROOT/models/vision" \
  --out "$UAV_OUTPUT" --phase "${1:-both}"
