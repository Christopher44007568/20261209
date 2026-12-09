"""Command-line acceptance runner."""

from __future__ import annotations

import sys

from .acceptance import format_report, run_acceptance


def main() -> int:
    report = run_acceptance()
    print(format_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
