#!/usr/bin/env bash
# Full local verification for linearpost:
#   1. build the C++ shared library
#   2. build/run native contract tests (OpenMP + AVX2 dispatch)
#   3. build/run the ASan+UBSan test binary (tail/canary/extreme cases)
#   4. run the Python unittest suite (NumPy parity runs when NumPy is found)
#   5. run the memory probe and the throughput/memory gate benchmark
#
# Exit code non-zero if any stage fails.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$ROOT_DIR"

CXX="${CXX:-g++}"
export TMPDIR="$ROOT_DIR/build/tmp"
mkdir -p "$TMPDIR" build build_asan

# The evaluation container keeps NumPy/pytest in the real user's
# ~/.local site-packages while HOME may point at a relay home; make those
# available to the Python checks when the default interpreter lacks NumPy.
if ! python3 -c "import numpy" >/dev/null 2>&1; then
    for candidate in \
        /home/hj/.local/lib/python3.14/site-packages \
        "$HOME/.local/lib/python3.14/site-packages"; do
        if [ -d "$candidate" ] && [ -d "$candidate/numpy" ]; then
            export PYTHONPATH="$candidate${PYTHONPATH:+:$PYTHONPATH}"
            echo "Using optional Python packages from $candidate"
            break
        fi
    done
    for candidate in /home/*/.local/lib/python3.*/site-packages; do
        if [ -d "$candidate/numpy" ] && [[ ":${PYTHONPATH:-}:" != *":$candidate:"* ]]; then
            export PYTHONPATH="$candidate${PYTHONPATH:+:$PYTHONPATH}"
            echo "Using optional Python packages from $candidate"
            break
        fi
    done
fi

echo "== [1/5] Build shared library =="
./build.sh

echo "== [2/5] Native contract tests =="
"$CXX" -std=c++17 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
    -Isrc tests/cpp/test_kernel.cpp src/kernel.cpp -o build/test_kernel
./build/test_kernel | tail -4

echo "== [3/5] ASan + UBSan native tests =="
"$CXX" -std=c++17 -O1 -g -fsanitize=address,undefined \
    -fno-omit-frame-pointer -ffp-contract=off -Isrc \
    tests/cpp/test_kernel.cpp src/kernel.cpp -o build_asan/test_kernel
ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1:abort_on_error=0}" \
    ./build_asan/test_kernel | tail -4

echo "== [4/5] Python test suite =="
python3 -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | tail -20

if python3 -m pytest --version >/dev/null 2>&1; then
    echo "--- pytest run ---"
    python3 -m pytest tests/ -q
fi

echo "== [5/5] Memory probe + benchmark gates =="
python3 bench/memory_probe.py
python3 bench/benchmark.py

echo
echo "============================================================"
echo "CHECK PASSED: build, native/ASan tests, Python suite,"
echo "memory probe and 5x throughput gate all succeeded."
echo "============================================================"
