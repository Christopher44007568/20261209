#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m compileall -q sparse_embedding_bag bench tests
python3 -m unittest discover -s tests -v

if [[ "${RUN_BENCH:-0}" == "1" ]]; then
  python3 bench/benchmark.py
fi
