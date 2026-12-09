#!/usr/bin/env python3
"""Generate a ~1 GiB CSV for benchmarking csvnum.

Writes a diverse 1 MiB block (normal numbers, empties, nan/inf, extreme
exponents, invalid tokens) and repeats it until the target size is hit.
"""
import random
import sys


def make_block(rng):
    specials = ["", "nan", "NaN", "inf", "-inf", "Infinity", "1e400",
                "-1e400", "1e-400", "-1e-400", "5e-324", "abc", "1e", " ",
                " 3.5 ", "1_000"]
    lines = []
    size = 0
    while size < (1 << 20):
        fields = []
        for _ in range(8):
            r = rng.random()
            if r < 0.75:
                fields.append(f"{rng.uniform(-1e6, 1e6):.6f}")
            elif r < 0.85:
                fields.append(str(rng.randint(-10**12, 10**12)))
            elif r < 0.93:
                fields.append(f"{rng.uniform(1, 10):.12f}e{rng.randint(-300, 300)}")
            else:
                fields.append(rng.choice(specials))
        line = ",".join(fields) + "\n"
        size += len(line)
        lines.append(line)
    return "".join(lines)


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 30
    out = sys.argv[2] if len(sys.argv) > 2 else "bench/big.csv"
    rng = random.Random(20261209)
    block = make_block(rng)
    written = 0
    with open(out, "w") as f:
        while written < target:
            f.write(block)
            written += len(block)
    print(f"wrote {written} bytes to {out}")


if __name__ == "__main__":
    main()
