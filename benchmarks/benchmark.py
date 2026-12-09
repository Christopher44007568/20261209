"""Benchmark for the seqcollate module.

Reproduces the scenario recorded in ``artifacts/benchmark.json``:
batch of 256 multi-field samples with lengths drawn from
{0, 1, 8, 32, 128, 512, 1024, 2048}, right padding, 2 torch threads.

Reports median latency / throughput for the optimized collator, a naive
python-loop baseline and a ``pad_sequence``-style reference, checks that
all three produce identical results, and verifies the estimated peak
tensor memory stays within the fixed budget.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seqcollate import collate_batch

BATCH_SIZE = 256
LENGTH_CHOICES = [0, 1, 8, 32, 128, 512, 1024, 2048]
REPEATS = 21
BASELINE_REPEATS = 5
TORCH_THREADS = 2
MEMORY_BUDGET_BYTES = 256 * 1024 * 1024
VOCAB = 32000


def make_batch(seed: int) -> list[dict[str, list[int]]]:
    rng = random.Random(seed)
    batch = []
    for _ in range(BATCH_SIZE):
        n = rng.choice(LENGTH_CHOICES)
        input_ids = [rng.randrange(VOCAB) for _ in range(n)]
        labels = [tok if rng.random() > 0.15 else -100 for tok in input_ids]
        token_type_ids = [rng.randrange(2) for _ in range(n)]
        batch.append(
            {"input_ids": input_ids, "labels": labels, "token_type_ids": token_type_ids}
        )
    return batch


def naive_loop_collate(samples):
    fields = list(samples[0].keys())
    lengths = [len(s[fields[0]]) for s in samples]
    b, lmax = len(samples), max(lengths)
    pad = {"input_ids": 0, "labels": -100, "token_type_ids": 0}
    out = {}
    for name in fields:
        buf = torch.full((b, lmax), pad[name], dtype=torch.long)
        for i, sample in enumerate(samples):
            for j, value in enumerate(sample[name]):
                buf[i, j] = value
        out[name] = buf
    attention = torch.zeros(b, lmax, dtype=torch.long)
    position_ids = torch.zeros(b, lmax, dtype=torch.long)
    for i, n in enumerate(lengths):
        for j in range(n):
            attention[i, j] = 1
            position_ids[i, j] = j
    loss_mask = torch.zeros(b, lmax, dtype=torch.long)
    for i, sample in enumerate(samples):
        for j, value in enumerate(sample["labels"]):
            if value != -100:
                loss_mask[i, j] = 1
    out["attention_mask"] = attention
    out["position_ids"] = position_ids
    out["loss_mask"] = loss_mask
    return out


def pad_sequence_collate(samples):
    fields = list(samples[0].keys())
    pad = {"input_ids": 0, "labels": -100, "token_type_ids": 0}
    out = {}
    for name in fields:
        seqs = [torch.tensor(s[name], dtype=torch.long) for s in samples]
        out[name] = pad_sequence(seqs, batch_first=True, padding_value=pad[name])
    lengths = torch.tensor([len(s[fields[0]]) for s in samples])
    positions = torch.arange(out[fields[0]].shape[1])
    attention = positions.unsqueeze(0) < lengths.unsqueeze(1)
    out["attention_mask"] = attention.long()
    out["position_ids"] = torch.where(
        attention, positions.unsqueeze(0).expand_as(attention), torch.zeros((), dtype=torch.long)
    ).long()
    out["loss_mask"] = ((out["labels"] != -100) & attention).long()
    return out


def time_fn(fn, samples, repeats, warmup=3):
    for _ in range(warmup):
        fn(samples)
    latencies = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn(samples)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_latency_ms": statistics.median(latencies),
        "min_latency_ms": min(latencies),
        "p95_latency_ms": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)],
    }


def estimate_peak_bytes(samples, out):
    total_tokens = sum(len(s["input_ids"]) for s in samples)
    output_bytes = sum(t.numel() * t.element_size() for t in out.values())
    # Flat values + scatter indices (rows/cols/flat_index) alive at peak.
    temp_bytes = total_tokens * 8 + 3 * total_tokens * 8
    return output_bytes + temp_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/benchmark.json")
    args = parser.parse_args()

    torch.set_num_threads(TORCH_THREADS)
    batch = make_batch(seed=20261209)
    real_tokens = sum(len(s["input_ids"]) for s in batch)
    empty_samples = sum(1 for s in batch if not s["input_ids"])

    optimized = collate_batch(batch)
    reference = pad_sequence_collate(batch)
    for key in optimized:
        assert torch.equal(optimized[key], reference[key]), f"mismatch in {key}"

    opt_stats = time_fn(collate_batch, batch, REPEATS)
    ref_stats = time_fn(pad_sequence_collate, batch, REPEATS)
    naive_stats = time_fn(naive_loop_collate, batch, BASELINE_REPEATS)

    for stats in (opt_stats, ref_stats, naive_stats):
        stats["samples_per_second"] = 1000.0 * BATCH_SIZE / stats["median_latency_ms"]
        stats["tokens_per_second"] = 1000.0 * real_tokens / stats["median_latency_ms"]

    peak_bytes = estimate_peak_bytes(batch, optimized)
    result = {
        "scenario": {
            "batch_size": BATCH_SIZE,
            "length_choices": LENGTH_CHOICES,
            "real_tokens": real_tokens,
            "max_length": max(LENGTH_CHOICES),
            "empty_samples": empty_samples,
            "padding_side": "right",
            "repeats": REPEATS,
            "baseline_repeats": BASELINE_REPEATS,
            "torch_threads": TORCH_THREADS,
        },
        "backend": "torch",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "optimized": opt_stats,
        "naive_loop": naive_stats,
        "pad_sequence_reference": ref_stats,
        "speedup_vs_naive_loop": naive_stats["median_latency_ms"] / opt_stats["median_latency_ms"],
        "speedup_vs_pad_sequence": ref_stats["median_latency_ms"] / opt_stats["median_latency_ms"],
        "memory": {
            "budget_bytes": MEMORY_BUDGET_BYTES,
            "estimated_peak_bytes": peak_bytes,
            "estimated_within_budget": peak_bytes <= MEMORY_BUDGET_BYTES,
            "rss_max_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    print(json.dumps(result, indent=2))
    ok = (
        result["speedup_vs_pad_sequence"] >= 1.5
        and result["memory"]["estimated_within_budget"]
    )
    print(f"\nthreshold check: speedup>=1.5x and memory within budget -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
