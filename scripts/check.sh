#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/build_rust.sh
cargo fmt --manifest-path rust_rollsum/Cargo.toml -- --check
cargo clippy --release --manifest-path rust_rollsum/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path rust_rollsum/Cargo.toml
python3 -m unittest discover -s tests -v
python3 bench/benchmark.py
cargo run --release --manifest-path rust_rollsum/Cargo.toml --bin rollsum-bench -- \
    --bytes 134217728 --passes 5
