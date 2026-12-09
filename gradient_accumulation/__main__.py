"""Command-line entry point for the acceptance experiment."""

from __future__ import annotations

import argparse
import json
import sys

from .experiment import BenchmarkConfig, run_experiment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gradient_accumulation",
        description="Compare full-batch and segmented gradient updates.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def _report_dict(report) -> dict:
    config = report.config
    return {
        "passed": report.passed,
        "correctness_ok": report.correctness_ok,
        "throughput_ok": report.throughput_ok,
        "parameter_max_abs_error": report.parameter_max_abs_error,
        "max_param_deviation": config.max_param_deviation,
        "throughput_ratio": report.throughput_ratio,
        "min_throughput_ratio": config.min_throughput_ratio,
        "full_batch_throughput": report.full_batch_throughput,
        "accumulated_throughput": report.accumulated_throughput,
        "full_batch_loss": report.full_batch_loss,
        "accumulated_loss": report.accumulated_loss,
        "batch_size": config.batch_size,
        "segments": config.num_segments,
        "steps": config.steps,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = BenchmarkConfig(
        batch_size=args.batch_size,
        num_segments=args.segments,
        steps=args.steps,
        repetitions=args.repetitions,
        warmup=args.warmup,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )
    report = run_experiment(config)
    if args.json:
        print(json.dumps(_report_dict(report), indent=2, sort_keys=True))
    else:
        cfg = report.config
        print("=" * 72)
        print(
            f"gradient accumulation | batch={cfg.batch_size} "
            f"segments={cfg.num_segments} steps={cfg.steps}"
        )
        print("=" * 72)
        print(
            f"full-batch throughput      : {report.full_batch_throughput:,.0f} samples/s"
        )
        print(
            f"{cfg.num_segments}-segment throughput        : "
            f"{report.accumulated_throughput:,.0f} samples/s "
            f"({report.throughput_ratio * 100:.2f}% of full batch)"
        )
        print(
            f"max |parameter deviation|  : {report.parameter_max_abs_error:.6e} "
            f"(limit <= {cfg.max_param_deviation:.1e})"
        )
        print(
            f"mean loss (full / segmented): "
            f"{report.full_batch_loss:.8f} / {report.accumulated_loss:.8f}"
        )
        print("-" * 72)
        print(
            f"[{'PASS' if report.correctness_ok else 'FAIL'}] "
            f"parameter deviation <= {cfg.max_param_deviation:.1e}"
        )
        print(
            f"[{'PASS' if report.throughput_ok else 'FAIL'}] "
            f"throughput ratio >= {cfg.min_throughput_ratio:.0%}"
        )
        if not report.correctness_ok:
            print("[FAIL] parameter drift is not excused by a fast run")
        print(f"[{'PASS' if report.passed else 'FAIL'}] overall acceptance")
        print("=" * 72)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
