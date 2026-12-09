#!/usr/bin/env bash
# Full local acceptance gate for the scale-control module.
# Runs syntax compilation, the stdlib unittest suite, the CLI acceptance
# report (2/4/8-node determinism + 1e-6 equivalence + 5% resource) and the
# performance benchmark (>=20% throughput vs fixed scale).
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== compileall =="
python3 -m compileall -q scale_control benchmarks tests

echo "== unit tests =="
python3 -m unittest discover -s tests -v

echo "== acceptance report =="
python3 -m scale_control verify

echo "== benchmark =="
python3 benchmarks/benchmark_scale.py

echo "ALL CHECKS PASSED"
