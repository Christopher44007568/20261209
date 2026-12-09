#!/usr/bin/env bash
# One-command acceptance check for mini_shard_clr.
# Runs the full test suite and regenerates artifacts/benchmark-cpu.json.
set -euo pipefail

cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

echo "==> Python: $($PY --version)"
echo "==> Unit / invariant tests"
"$PY" -m pytest

echo "==> Default CPU acceptance benchmark"
"$PY" -m mini_shard_clr --output artifacts/benchmark-cpu.json

"$PY" - <<'PY'
import json

report = json.load(open("artifacts/benchmark-cpu.json", encoding="utf-8"))
req = report["requirements"]
print("speedup=%.3f memory_reduction=%.4f loss_rel=%.3e grad_rel=%.3e" % (
    report["speedup"], report["memory_reduction"],
    report["correctness"]["loss_relative_error"],
    report["correctness"]["grad_relative_error"],
))
for key, ok in req.items():
    print(f"  {key}: {'PASS' if ok else 'FAIL'}")
if not report["all_requirements_met"]:
    raise SystemExit("acceptance gates failed")
PY

echo "==> All checks passed."
