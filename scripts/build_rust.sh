#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --manifest-path rust_rollsum/Cargo.toml
