#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export TMPDIR="${TMPDIR:-$PWD/.tmp}"
mkdir -p "$TMPDIR"

echo "== formatting =="
cargo fmt --all -- --check

echo "== strict clippy =="
cargo clippy --all-targets -- -D warnings

echo "== correctness, recovery, fuzz and memory tests =="
cargo test --all-targets

echo "== bounded parser working set (release) =="
cargo run --release --bin resp3-memcheck

echo "== throughput gate: >= 4x a 100 MiB/s input rate =="
cargo run --release --bin resp3-bench -- \
  --bytes 67108864 \
  --runs 2 \
  --mode random \
  --chunk 4096 \
  --check-input-rate-mibs 100

echo "all RESP3 stream checks passed"
