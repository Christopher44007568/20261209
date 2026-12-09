#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT/.tmp"
export TMPDIR="$ROOT/.tmp"
export ACTRECOMPUTE_PYTHON="${ACTRECOMPUTE_PYTHON:-python3}"
