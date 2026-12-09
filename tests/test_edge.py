#!/usr/bin/env python3
"""Compare csvnum (C++) against the Python reference on edge cases.

Outputs are compared cell-by-cell: numeric cells must match bit-for-bit
(NaN == NaN), non-numeric passthrough cells must match as strings.
"""
import csv
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSVNUM = ROOT / "csvnum"
REF = ROOT / "reference" / "csvnum_ref.py"

EDGE_VALUES = [
    "", " ", "   ", "\t",
    "0", "-0", "0.0", "-0.0", "1", "-1", "+1", "1.5", "-1.5", "+2.5",
    ".5", "5.", "-.5", "0.1", "3.141592653589793", "1e0", "1e1", "1E1",
    "1e-1", "1e+1", "1.7976931348623157e308", "2.2250738585072014e-308",
    "5e-324", "2.4e-324", "4.9e-324", "1e-323",
    "1e400", "-1e400", "1e309", "9e999", "1e-400", "-1e-400", "1e-999",
    "nan", "NaN", "NAN", "-nan", "+nan", "inf", "Inf", "INF", "-inf",
    "+inf", "infinity", "Infinity", "-INFINITY",
    " 1.5 ", "  -2.25e3  ", "  nan  ", "  inf  ",
    "abc", "1e", "e5", "1.2.3", "--1", "+", "-", ".", "1..5", "0x10",
    "1,000", "12abc", "nan(1)", "1_000", "",
    "9007199254740993", "1e15", "1e16", "123456789.123456789",
]


def bits(s):
    """Parse a cell to comparable form: ('f', bits) | ('s', str)."""
    t = s.strip()
    if t == "":
        return ("s", "")
    try:
        v = float(t)
    except ValueError:
        return ("s", s)
    if math.isnan(v):
        return ("f", b"nan")
    return ("f", struct.pack("<d", v))


def compare(out_cpp, out_ref, label):
    with open(out_cpp, newline="") as f:
        rows_cpp = list(csv.reader(f))
    with open(out_ref, newline="") as f:
        rows_ref = list(csv.reader(f))
    errors = 0
    if len(rows_cpp) != len(rows_ref):
        print(f"[{label}] row count differs: {len(rows_cpp)} vs {len(rows_ref)}")
        return 1
    for ri, (rc, rr) in enumerate(zip(rows_cpp, rows_ref)):
        if len(rc) != len(rr):
            print(f"[{label}] row {ri}: col count {len(rc)} vs {len(rr)}")
            print(f"  cpp={rc}\n  ref={rr}")
            errors += 1
            continue
        for ci, (cc, cr) in enumerate(zip(rc, rr)):
            bc, br = bits(cc), bits(cr)
            if bc != br:
                print(f"[{label}] row {ri} col {ci}: {cc!r} != {cr!r}")
                errors += 1
                if errors > 20:
                    return errors
    return errors


def main():
    random.seed(42)
    tmp = Path(tempfile.mkdtemp(prefix="csvnum_test_"))
    total_errors = 0

    # --- Case 1: edge values, 3 columns, header -------------------------
    inp = tmp / "edge.csv"
    with open(inp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "c"])
        for i in range(0, len(EDGE_VALUES), 3):
            row = EDGE_VALUES[i:i + 3]
            while len(row) < 3:
                row.append("")
            w.writerow(row)
    for extra, label in [([], "plain"), (["--empty=nan"], "empty_nan"),
                         (["--invalid=nan"], "invalid_nan"),
                         (["-c", "2"], "col2"), (["-c", "1,3"], "col13")]:
        oc, orf = tmp / f"o_cpp_{label}.csv", tmp / f"o_ref_{label}.csv"
        ref_extra = []
        for a in extra:
            if a == "--empty=nan":
                ref_extra += ["--empty", "nan"]
            elif a == "--invalid=nan":
                ref_extra += ["--invalid", "nan"]
            elif a == "-c":
                ref_extra.append("-c")
            else:
                ref_extra.append(a)
        with open(oc, "wb") as fo:
            subprocess.run([str(CSVNUM), "--header", *extra, str(inp), "-"],
                           stdout=fo, check=True)
        with open(orf, "wb") as fo:
            subprocess.run([sys.executable, str(REF), "--header",
                            *ref_extra, str(inp), "-"],
                           stdout=fo, check=True)
        total_errors += compare(oc, orf, label)

    # --- Case 2: random fuzz, extreme exponents included ----------------
    inp2 = tmp / "fuzz.csv"
    with open(inp2, "w", newline="") as f:
        w = csv.writer(f)
        for _ in range(200000):
            kind = random.randrange(6)
            if kind == 0:
                s = f"{random.uniform(-1e6, 1e6):.6f}"
            elif kind == 1:
                s = f"{random.randint(-10**17, 10**17)}"
            elif kind == 2:
                mant = random.uniform(1, 10)
                expo = random.randint(-330, 330)
                s = f"{mant:.15f}e{expo}"
            elif kind == 3:
                s = random.choice(["", "nan", "inf", "-inf", "NaN", " "])
            elif kind == 4:
                s = f"{random.uniform(1, 10):.17f}e{random.randint(-400, 400)}"
            else:
                s = f" {random.uniform(-100, 100):.3f} "
            w.writerow([s, random.choice(EDGE_VALUES)])
    oc, orf = tmp / "f_cpp.csv", tmp / "f_ref.csv"
    with open(oc, "wb") as fo:
        subprocess.run([str(CSVNUM), str(inp2), "-"], stdout=fo, check=True)
    with open(orf, "wb") as fo:
        subprocess.run([sys.executable, str(REF), str(inp2), "-"],
                       stdout=fo, check=True)
    total_errors += compare(oc, orf, "fuzz")

    # --- Case 3: quoting, embedded comma/newline, CRLF ------------------
    inp3 = tmp / "quote.csv"
    with open(inp3, "wb") as f:
        f.write(b'"1,234.5","x""y",1.5\r\n"a\nb",2.5," 3.0 "\r\n')
    oc, orf = tmp / "q_cpp.csv", tmp / "q_ref.csv"
    with open(oc, "wb") as fo:
        subprocess.run([str(CSVNUM), str(inp3), "-"], stdout=fo, check=True)
    with open(orf, "wb") as fo:
        subprocess.run([sys.executable, str(REF), str(inp3), "-"],
                       stdout=fo, check=True)
    total_errors += compare(oc, orf, "quote")

    if total_errors:
        print(f"FAILED: {total_errors} mismatches")
        return 1
    print("all edge/fuzz tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
