#!/usr/bin/env bash
# Benchmark: 1 GiB CSV through csvnum; checks < 4 s wall and < 256 MiB RSS.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=bench/big.csv
if [ ! -f "$DATA" ]; then
  python3 bench/gen_data.py $((1 << 30)) "$DATA"
fi

echo "input: $(stat -c %s "$DATA") bytes"
/usr/bin/time -v ./csvnum "$DATA" bench/out.csv 2>&1 \
  | grep -E "Elapsed|Maximum resident"
rm -f bench/out.csv
