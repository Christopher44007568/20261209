#!/usr/bin/env bash
# Build the Rust workspace and install the Python extension in-place.
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release
cp target/release/libcolfilter.so python/colfilter.so
echo "Built. Python module: python/colfilter.so"
