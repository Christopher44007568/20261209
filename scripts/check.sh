#!/usr/bin/env bash
# Full local verification: Rust lints/tests, Python parity tests, benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/build_rust.sh
cargo fmt --manifest-path rust_indexio/Cargo.toml -- --check
cargo clippy --release --manifest-path rust_indexio/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path rust_indexio/Cargo.toml
python3 -m unittest discover -s tests -v
python3 bench/benchmark.py
cargo run --release --manifest-path rust_indexio/Cargo.toml --bin bench
