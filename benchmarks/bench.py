#!/usr/bin/env python3
"""Run actrecompute acceptance benchmarks and write a JSON report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actrecompute.benchmark import run_comparison  # noqa: E402
from actrecompute.config import ModelConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--save-budget", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "recompute-benchmark.json",
    )
    parser.add_argument(
        "--assert",
        dest="assert_passed",
        action="store_true",
        help="exit non-zero when gates fail",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_config = ModelConfig(
        batch_size=args.batch_size,
        width=args.width,
        layers=args.layers,
        seed=args.seed,
    )
    report = run_comparison(
        model_config,
        warmup=args.warmup,
        steps=args.steps,
        repeats=args.repeats,
        window=args.window,
        save_budget=args.save_budget,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"report: {args.out}")
    for name, values in report["aggregate"].items():
        print(
            f"{name:10s} memory_reduction="
            f"{values['memory_reduction_total_median']:.3f} "
            f"(min {values['memory_reduction_total_min']:.3f}) "
            f"time_ratio_median={values['wall_time_ratio_median']:.3f} "
            f"(max {values['wall_time_ratio_max']:.3f}) "
            f"exact={values['losses_exact'] and values['parameter_digest_match']}"
        )
    checks = report["checks"]
    for name, check in checks["strategy_checks"].items():
        print(f"gate {name}: {'PASS' if check['passed'] else 'FAIL'} {check}")
    print(f"overall: {'PASS' if report['passed'] else 'FAIL'}")
    if args.assert_passed and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
