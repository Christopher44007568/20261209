#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC_BIN="${CC:-gcc}"

"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Wpedantic \
  -fPIC -shared \
  "$ROOT/stringdict/native/stringdict.c" \
  -o "$ROOT/stringdict/libstringdict.so" -lpthread

python3 -m compileall -q "$ROOT/stringdict"
echo "built $ROOT/stringdict/libstringdict.so"
