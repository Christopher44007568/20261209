#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${ACTRECOMPUTE_PYTHON:-python3}"
mkdir -p "$ROOT/.tmp"
export TMPDIR="$ROOT/.tmp"

echo "== compile =="
"$PYTHON_BIN" -m compileall -q actrecompute benchmarks examples tests

echo "== unit tests =="
"$PYTHON_BIN" -m unittest discover -s tests -v

echo "== example =="
"$PYTHON_BIN" examples/train_resume.py >"$ROOT/artifacts/example-output.json"
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/example-output.json')
with path.open(encoding='utf-8') as handle:
    report = json.load(handle)
assert report['trajectory_losses_match'] is True
assert report['max_parameter_abs_diff'] == 0.0
assert report['cancellation'] is not None
print('example trajectory and cancellation checks passed')
PY

echo "== acceptance benchmark =="
"$PYTHON_BIN" benchmarks/bench.py --repeats 3 --steps 8 --warmup 2 --assert \
  --out artifacts/recompute-benchmark.json

echo "ALL CHECKS PASSED"
