"""Reproducible acceptance benchmark and ``python -m mini_shard_clr`` CLI.

The emitted JSON follows the cross-shard contrastive benchmark contract:
config, merge accounting, correctness errors against the serial reference,
serial vs chunked throughput, modeled peak incremental bytes and the four
acceptance booleans.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from .loss import (
    chunked_contrastive_loss,
    chunked_train_step,
    grad_relative_error,
    serial_contrastive_loss,
    serial_train_step,
)
from .merge import merge_shards
from .memory import model_peak_memory
from .synthetic import make_synthetic_shards

LOSS_REL_TOL = 1e-5
GRAD_REL_TOL = 1e-5
SPEEDUP_MIN = 1.5
MEMORY_REDUCTION_MIN = 0.20


@dataclass(frozen=True)
class BenchmarkConfig:
    rows: int = 512
    dim: int = 96
    negatives_per_row: int = 16
    shards: int = 8
    duplicate_every: int = 3
    chunk_size: int = 16
    repeats: int = 5
    warmup: int = 1
    seed: int = 23
    device: str = "cpu"
    dtype: str = "float32"
    temperature: float = 0.07
    num_threads: int = 4


def _dtype(name: str) -> torch.dtype:
    try:
        return getattr(torch, name)
    except AttributeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unsupported dtype {name!r}") from exc


def _median_seconds(step: Callable[[], Any], repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        step()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def run_benchmark(config: BenchmarkConfig | None = None) -> dict[str, Any]:
    cfg = config or BenchmarkConfig()
    torch.set_num_threads(int(cfg.num_threads))
    torch.manual_seed(int(cfg.seed))
    dtype = _dtype(cfg.dtype)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")

    data = make_synthetic_shards(
        rows=cfg.rows,
        dim=cfg.dim,
        negatives_per_row=cfg.negatives_per_row,
        shards=cfg.shards,
        duplicate_every=cfg.duplicate_every,
        seed=cfg.seed,
        device=device,
        dtype=dtype,
    )

    merge_started = time.perf_counter()
    batch = merge_shards(data.shards)
    merge_seconds = time.perf_counter() - merge_started

    # ---- Correctness: serial reference vs chunked math, both single backward.
    emb_ref = batch.embeddings.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)
    emb_fast = batch.embeddings.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)

    loss_ref = serial_contrastive_loss(batch, emb_ref, cfg.temperature)
    loss_ref.backward()
    loss_fast = chunked_contrastive_loss(batch, emb_fast, cfg.temperature, cfg.chunk_size)
    loss_fast.backward()
    loss_error = abs(float(loss_ref.detach()) - float(loss_fast.detach())) / max(
        abs(float(loss_ref.detach())), 1e-12
    )
    grad_error = grad_relative_error(emb_ref.grad, emb_fast.grad)

    # ---- Throughput: fair same-process, same-thread comparison.
    emb_serial = batch.embeddings.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)
    emb_batched = batch.embeddings.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)

    def run_serial() -> None:
        if emb_serial.grad is not None:
            emb_serial.grad.zero_()
        serial_train_step(batch, emb_serial, cfg.temperature)

    def run_batched() -> None:
        if emb_batched.grad is not None:
            emb_batched.grad.zero_()
        chunked_train_step(batch, emb_batched, cfg.temperature, cfg.chunk_size)

    serial_seconds = _median_seconds(run_serial, cfg.repeats, cfg.warmup)
    batched_seconds = _median_seconds(run_batched, cfg.repeats, cfg.warmup)

    # ---- Memory ledger for the two actual schedules.
    ledger = model_peak_memory(batch, cfg.chunk_size, dtype)

    speedup = serial_seconds / batched_seconds if batched_seconds > 0 else float("inf")
    memory_reduction = ledger.reduction

    requirements = {
        "throughput_at_least_1_5x": bool(speedup >= SPEEDUP_MIN),
        "peak_memory_at_least_20pct_lower": bool(memory_reduction >= MEMORY_REDUCTION_MIN),
        "loss_relative_error_below_1e_5": bool(loss_error < LOSS_REL_TOL),
        "grad_relative_error_below_1e_5": bool(grad_error < GRAD_REL_TOL),
    }

    return {
        "config": asdict(cfg),
        "merge": {
            "seconds": merge_seconds,
            **batch.stats.as_dict(),
        },
        "correctness": {
            "loss_relative_error": float(loss_error),
            "grad_relative_error": float(grad_error),
        },
        "serial": {
            "seconds": serial_seconds,
            "rows_per_second": cfg.rows / serial_seconds,
            "peak_bytes": ledger.serial_peak_bytes,
        },
        "batched": {
            "seconds": batched_seconds,
            "rows_per_second": cfg.rows / batched_seconds,
            "chunks": (cfg.rows + cfg.chunk_size - 1) // cfg.chunk_size,
            "peak_bytes": ledger.batched_peak_bytes,
        },
        "speedup": float(speedup),
        "memory_reduction": float(memory_reduction),
        "memory_method": ledger.method,
        "requirements": requirements,
        "all_requirements_met": all(requirements.values()),
        "memory_breakdown": {
            "serial": ledger.serial_breakdown,
            "batched": ledger.batched_breakdown,
            "parameter_bytes": ledger.parameter_bytes,
        },
        "environment": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "threads": int(torch.get_num_threads()),
            "cuda_available": bool(torch.cuda.is_available()),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-shard-clr",
        description="Cross-shard contrastive merge/alignment benchmark",
    )
    parser.add_argument("--rows", type=int, default=BenchmarkConfig.rows)
    parser.add_argument("--dim", type=int, default=BenchmarkConfig.dim)
    parser.add_argument("--negatives-per-row", dest="negatives_per_row", type=int,
                        default=BenchmarkConfig.negatives_per_row)
    parser.add_argument("--shards", type=int, default=BenchmarkConfig.shards)
    parser.add_argument("--duplicate-every", dest="duplicate_every", type=int,
                        default=BenchmarkConfig.duplicate_every)
    parser.add_argument("--chunk-size", dest="chunk_size", type=int,
                        default=BenchmarkConfig.chunk_size)
    parser.add_argument("--repeats", type=int, default=BenchmarkConfig.repeats)
    parser.add_argument("--warmup", type=int, default=BenchmarkConfig.warmup)
    parser.add_argument("--seed", type=int, default=BenchmarkConfig.seed)
    parser.add_argument("--device", default=BenchmarkConfig.device)
    parser.add_argument("--dtype", default=BenchmarkConfig.dtype)
    parser.add_argument("--temperature", type=float, default=BenchmarkConfig.temperature)
    parser.add_argument("--num-threads", dest="num_threads", type=int,
                        default=BenchmarkConfig.num_threads)
    parser.add_argument("--json", action="store_true", help="emit JSON to stdout")
    parser.add_argument("--output", default="", help="write the JSON report to this path")
    return parser


def format_human(report: dict[str, Any]) -> str:
    lines = [
        "mini_shard_clr benchmark",
        f"  config: rows={report['config']['rows']} dim={report['config']['dim']} "
        f"neg/row={report['config']['negatives_per_row']} shards={report['config']['shards']} "
        f"dup_every={report['config']['duplicate_every']} chunk={report['config']['chunk_size']} "
        f"seed={report['config']['seed']} threads={report['config']['num_threads']}",
        f"  merge: {report['merge']['records']} records -> "
        f"{report['merge']['unique_samples']} unique samples, "
        f"{report['merge']['deduplicated_negatives']} redundant neg copies removed "
        f"({report['merge']['seconds'] * 1000:.1f} ms)",
        f"  correctness: loss_rel_err={report['correctness']['loss_relative_error']:.3e} "
        f"grad_rel_err={report['correctness']['grad_relative_error']:.3e}",
        f"  serial:  {report['serial']['seconds'] * 1000:8.2f} ms "
        f"{report['serial']['rows_per_second']:9.1f} rows/s "
        f"peak={report['serial']['peak_bytes']} B",
        f"  batched: {report['batched']['seconds'] * 1000:8.2f} ms "
        f"{report['batched']['rows_per_second']:9.1f} rows/s "
        f"chunks={report['batched']['chunks']} peak={report['batched']['peak_bytes']} B",
        f"  speedup={report['speedup']:.3f}x  memory_reduction={report['memory_reduction']:.2%} "
        f"({report['memory_method']})",
        "  gates: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in report["requirements"].items()),
        f"  all_requirements_met={report['all_requirements_met']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = BenchmarkConfig(
        rows=args.rows,
        dim=args.dim,
        negatives_per_row=args.negatives_per_row,
        shards=args.shards,
        duplicate_every=args.duplicate_every,
        chunk_size=args.chunk_size,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        temperature=args.temperature,
        num_threads=args.num_threads,
    )
    report = run_benchmark(config)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    if args.json or not args.output:
        print(payload if args.json else format_human(report))
    else:
        print(format_human(report))
    return 0 if report["all_requirements_met"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
