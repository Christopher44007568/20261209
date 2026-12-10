#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

./build.sh
python3 -m compileall -q stringdict bench tests
PYTHONPATH="$ROOT" python3 -m unittest discover -s tests -v

PYTHONPATH="$ROOT" python3 bench/benchmark.py \
  --profile acceptance \
  --output artifacts/acceptance.json

python3 - <<'PY'
import json
from pathlib import Path

path = Path("artifacts/acceptance.json")
data = json.loads(path.read_text(encoding="utf-8"))
if not data.get("passed"):
    raise SystemExit(f"acceptance failed: {data['throughput']} {data['memory']} {data['correctness']}")
print(
    "ACCEPTANCE OK:",
    f"median={data['throughput']['medianWarmGBps']:.3f} GB/s",
    f"memory_ratio={data['memory']['ratioAllocatedToOriginal']:.4f}",
    f"tokens={data['workload']['tokenCount']}",
)
PY
