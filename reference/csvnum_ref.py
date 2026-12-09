#!/usr/bin/env python3
"""Reference implementation of the csvnum numeric-column conversion.

Semantics (the C++ tool must match these):
  - fields are stripped of ASCII whitespace before parsing
  - empty field            -> empty output (or "nan" with --empty=nan)
  - anything float() accepts (nan/inf/infinity any case, decimals,
    extreme exponents) -> converted; overflow -> inf, underflow -> 0.0
  - anything float() rejects -> original field passed through unchanged
    (or "nan" with --invalid=nan)
  - converted numbers are re-emitted with repr() (shortest round-trip);
    nan -> "nan", inf -> "inf"/"-inf"
"""
import argparse
import csv
import sys


def convert(s, empty_nan, invalid_nan):
    t = s.strip()
    if t == "":
        return "nan" if empty_nan else ""
    try:
        v = float(t)
    except ValueError:
        return "nan" if invalid_nan else s
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "-inf" if v < 0 else "inf"
    return repr(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("-c", "--columns", default=None,
                    help="1-based comma list; default: all columns")
    ap.add_argument("-d", "--delimiter", default=",")
    ap.add_argument("--header", action="store_true")
    ap.add_argument("--empty", choices=["keep", "nan"], default="keep")
    ap.add_argument("--invalid", choices=["keep", "nan"], default="keep")
    args = ap.parse_args()

    cols = None
    if args.columns:
        cols = {int(x) - 1 for x in args.columns.split(",")}
    empty_nan = args.empty == "nan"
    invalid_nan = args.invalid == "nan"

    fin = sys.stdin if args.input == "-" else open(args.input, newline="")
    fout = sys.stdout if args.output == "-" else open(args.output, "w",
                                                      newline="")
    reader = csv.reader(fin, delimiter=args.delimiter)
    writer = csv.writer(fout, delimiter=args.delimiter, lineterminator="\n")
    first = True
    for row in reader:
        if args.header and first:
            writer.writerow(row)
            first = False
            continue
        first = False
        out = []
        for i, cell in enumerate(row):
            if cols is None or i in cols:
                out.append(convert(cell, empty_nan, invalid_nan))
            else:
                out.append(cell)
        writer.writerow(out)
    if fin is not sys.stdin:
        fin.close()
    if fout is not sys.stdout:
        fout.close()


if __name__ == "__main__":
    main()
