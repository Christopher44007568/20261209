"""Command-line acceptance runner."""

from __future__ import annotations

import sys

from .acceptance import format_report, run_acceptance


def main() -> int:
    result = run_acceptance()
    print(format_report(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
