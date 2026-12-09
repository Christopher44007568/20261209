#!/usr/bin/env bash
# Full verification: correctness (debug), then throughput + memory (release).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== unit + conformance tests (debug) =="
cargo test

echo "== formatting and strict clippy =="
cargo fmt --check
cargo clippy --all-targets -- -D warnings

echo "== conformance tests (release) =="
cargo test --release --test conformance --test errors --test truncation --test fuzz

echo "== throughput: chunked >= 80% of whole-buffer =="
cargo test --release --test throughput -- --ignored --nocapture

echo "== memory: RSS stable over long stream =="
cargo test --release --test memory -- --ignored --nocapture

echo "all checks passed"
