"""Command-line entry point: ``python -m loramulti``."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from .benchmark import BenchmarkConfig, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m loramulti",
        description="Run the LoRA multi-adapter merge, apply, and restore benchmark.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run a smaller smoke benchmark (60 requests, 10 warmups)",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="do not write artifacts/loramulti-bench.json",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print the complete benchmark report as JSON",
    )
    parser.add_argument(
        "--output",
        default="",
        help="write the report to this path instead of artifacts/loramulti-bench.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = BenchmarkConfig()
    if args.quick:
        config = replace(config, requests=60, warmup=10)

    result = run_benchmark(
        config,
        write=not args.no_write,
        output_path=args.output or None,
    )

    if args.print_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            "loramulti benchmark: "
            f"passed={result['passed']} "
            f"contracts={result['contracts_passed']} "
            f"p95={result['latency']['p95_ms']:.2f}ms "
            f"memory_overhead={result['memory']['tool_overhead_ratio']:.4%} "
            f"wall={result['wall_seconds']:.1f}s"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
