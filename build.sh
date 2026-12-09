#!/usr/bin/env bash
# Build the libfastresize shared library used by the Python ctypes binding.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT/src"
OUT="$SRC_DIR/libfastresize.so"

CXX="${CXX:-g++}"
# -ffp-contract=off keeps every multiply/add as separate IEEE-754 roundings so
# the kernel is bit-identical to the Python reference on every CPU (no FMA).
CXXFLAGS="${CXXFLAGS:--std=c++17 -O3 -fPIC -march=native -ffp-contract=off -Wall -Wextra -Wpedantic}"

echo "Building $OUT"
"$CXX" $CXXFLAGS -shared \
    "$SRC_DIR/resize.cpp" \
    "$SRC_DIR/c_api.cpp" \
    -o "$OUT"
echo "Done."
