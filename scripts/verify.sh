#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

cargo fmt --check
cargo clippy --all-targets --release -- -D warnings
cargo test --release
cargo run --release --bin acceptance -- --standard --output artifacts/acceptance.json

echo "Verification passed: artifacts/acceptance.json"
