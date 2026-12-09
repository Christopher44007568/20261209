#!/usr/bin/env bash
# Build the Rust cdylib that the indexio Python package loads via ctypes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

cargo build --release --manifest-path "$ROOT_DIR/rust_indexio/Cargo.toml"

echo
echo "Built:"
ls -1 "$ROOT_DIR"/rust_indexio/target/release/librust_indexio.* 2>/dev/null || true
