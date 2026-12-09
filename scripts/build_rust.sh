#!/usr/bin/env bash
# Build the Rust cdylib that the Python package loads via ctypes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

cargo build --release --manifest-path "$ROOT_DIR/rust_qdot/Cargo.toml"

echo
echo "Built:"
ls -1 "$ROOT_DIR"/rust_qdot/target/release/librust_qdot.* 2>/dev/null || true
