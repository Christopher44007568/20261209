#!/usr/bin/env bash
# One-command verification: full correctness/memory/perf test-suite plus the
# enforced 1.8x speed gate and the <10% temporary-memory gate.
#
# Usage: bash scripts/run_checks.sh [pytest args...]
# Override benchmark iterations with BENCH_ITERS (default 10).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Make torch/pytest importable even when HOME is an isolated relay home but
# the wheels live in the standard user site-packages.
if ! python3 -c "import torch" >/dev/null 2>&1; then
  for site in /home/*/.local/lib/python3.12/site-packages \
              "$HOME/.local/lib/python3.12/site-packages"; do
    if [ -d "$site/torch" ]; then
      export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "== environment =="
python3 -V
python3 -c "import torch; print('torch', torch.__version__, '| threads', torch.get_num_threads())"

echo "== pytest (correctness + distributed + memory + perf smoke) =="
python3 -m pytest tests/ -q "$@"

echo "== benchmark gate (fused vs unfused, N=2048 C=50257 W=4) =="
python3 -m fused_weighted_ce.benchmark --check --iters "${BENCH_ITERS:-10}"

echo "ALL CHECKS PASSED"
