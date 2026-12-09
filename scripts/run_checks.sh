#!/usr/bin/env bash
# One-command validation for layoutconv: native build + C++ ABI tests +
# Python test suite + contract benchmark.
#
# Prefers the project-local .venv (created with `uv venv && uv pip install
# numpy pytest`); falls back to the interpreter on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi
echo "== using $($PY --version 2>&1) at $PY"

# Keep compiler temp files on the workspace disk when /tmp is a small tmpfs.
export TMPDIR="$ROOT/build/tmp"
mkdir -p "$TMPDIR"

echo "== [1/4] build native library and run C++ ABI tests"
"$PY" tools/build_native.py --test

echo "== [2/4] Python test suite"
if "$PY" -m pytest --version >/dev/null 2>&1; then
  "$PY" -m pytest tests -q
else
  "$PY" tests/test_layoutconv.py
fi

echo "== [3/4] contract benchmark (correctness / latency / stability / memory)"
"$PY" bench/bench.py

echo "== [4/4] done; report: bench/benchmark_report.json"
