#!/usr/bin/env bash
# Build the liblinearpost shared library loaded by the linearpost Python
# package through ctypes. No Python development headers or third-party
# dependencies are required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT/src"
OUT="$SRC_DIR/liblinearpost.so"

CXX="${CXX:-g++}"
# Keep compiler temporaries on the project filesystem: on some evaluation
# machines /tmp is a small full tmpfs shared with other workloads.
mkdir -p "$ROOT/build/tmp"
export TMPDIR="$ROOT/build/tmp"
# -ffp-contract=off keeps every add/mul as its own IEEE-754 rounding, so the
# fused kernel stays bit-identical to the float32 Python/NumPy reference for
# the bias+ReLU/identity/leaky path. AVX2 is enabled per-function via target
# attributes with a runtime CPU dispatch and a scalar fallback.
CXXFLAGS="${CXXFLAGS:--std=c++17 -O3 -fPIC -ffp-contract=off -Wall -Wextra -Wpedantic}"

echo "Building $OUT with $CXX"
"$CXX" $CXXFLAGS -shared \
    "$SRC_DIR/kernel.cpp" \
    -fopenmp \
    -o "$OUT"

echo "Built: $OUT"
