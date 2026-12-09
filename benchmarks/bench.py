"""Throughput / memory benchmark: mptrainer (AMP) vs a plain FP32 loop.

Usage:
    python benchmarks/bench.py                # report only
    python benchmarks/bench.py --assert       # exit 1 if targets missed

Targets (acceptance): throughput >= 1.3x FP32 baseline, peak CUDA memory
<= 0.8x baseline.  Requires CUDA with tensor cores (fp16).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mptrainer import MixedPrecisionTrainer, sum_cross_entropy  # noqa: E402


def make_model(vocab: int, d_model: int, d_ff: int, n_layers: int,
               device: str) -> nn.Module:
    torch.manual_seed(0)
    layers: list[nn.Module] = []
    for _ in range(n_layers):
        layers += [nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)]
    layers += [nn.LayerNorm(d_model), nn.Linear(d_model, vocab)]
    return nn.Sequential(*layers).to(device)


def make_data(n_batches: int, batch: int, seq: int, d_model: int, vocab: int,
              device: str):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(n_batches, batch, seq, d_model, generator=gen).to(device)
    y = torch.randint(0, vocab, (n_batches, batch, seq), generator=gen).to(device)
    return x, y


def run_fp32_baseline(model, optimizer, x, y) -> None:
    model.train()
    for i in range(x.shape[0]):
        logits = model(x[i])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y[i].reshape(-1),
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def run_mptrainer(model, optimizer, x, y, accum_steps: int) -> None:
    trainer = MixedPrecisionTrainer(
        model, optimizer, accum_steps=accum_steps, device_type="cuda",
        check_loss_finite=False,
    )
    model.train()
    for i in range(x.shape[0]):
        trainer.micro_batch(
            lambda: sum_cross_entropy(model(x[i]), y[i], ignore_index=None)
        )
    trainer.flush()


def measure(fn, model, optimizer, x, y, warmup: int, timed: int):
    tokens_per_batch = x.shape[1] * x.shape[2]
    fn(model, optimizer, x[:warmup], y[:warmup])  # warmup / autotune
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    fn(model, optimizer, x[warmup:warmup + timed], y[warmup:warmup + timed])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    throughput = timed * tokens_per_batch / elapsed
    return throughput, peak


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assert", dest="do_assert", action="store_true")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--timed", type=int, default=16)
    parser.add_argument("--accum-steps", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; benchmark requires a GPU.")
        return 2

    device = "cuda"
    x, y = make_data(args.warmup + args.timed, args.batch, args.seq,
                     args.d_model, args.vocab, device)

    results = {}
    for name in ("fp32", "amp"):
        model = make_model(args.vocab, args.d_model, args.d_ff,
                           args.layers, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        if name == "amp":
            fn = lambda m, o, xx, yy: run_mptrainer(  # noqa: E731
                m, o, xx, yy, args.accum_steps)
        else:
            fn = run_fp32_baseline
        throughput, peak = measure(fn, model, optimizer, x, y,
                                   args.warmup, args.timed)
        results[name] = (throughput, peak)
        del model, optimizer
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t32, m32 = results["fp32"]
    tamp, mamp = results["amp"]
    speedup = tamp / t32
    mem_ratio = mamp / m32
    print(f"FP32 baseline : {t32:12.0f} tok/s, peak {m32 / 2**20:8.1f} MiB")
    print(f"mptrainer AMP : {tamp:12.0f} tok/s, peak {mamp / 2**20:8.1f} MiB")
    print(f"speedup       : {speedup:.2f}x  (target >= 1.30x)")
    print(f"peak memory   : {mem_ratio:.2f}x  (target <= 0.80x)")

    if args.do_assert:
        ok = speedup >= 1.3 and mem_ratio <= 0.8
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
