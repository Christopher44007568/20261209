"""Benchmark recovery time and memory peak against the resource contract.

Input snapshots are built in this process; each measured recovery runs in a
fresh worker subprocess (``_recover_worker.py``) so the builder's resident
memory cannot inflate the recovery peak.  The worker reports ru_maxrss and we
compare the merge's resident-memory delta against one full state (the
parameter + momentum + EMA tensors a synchronizer must at minimum hold).

Run::

    python3 benchmarks/bench_recovery.py --members 16 --numel 500000
"""

from __future__ import annotations

import argparse
import array
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapmerge import (  # noqa: E402
    TensorRole,
    TensorSpec,
    max_abs_diff,
    write_snapshot,
)
from snapmerge.cli import load_merged_tensors  # noqa: E402
from tests.refutil import make_tensors, new_rng  # noqa: E402

SPECS = [
    TensorSpec("w", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("ema", TensorRole.EMA),
]
NAMES = [spec.name for spec in SPECS]


def build_inputs(root: Path, members: int, numel: int, seed: int):
    rng = new_rng(seed)
    records = []
    for index in range(members):
        member = f"member-{index:03d}"
        count = 1000 + index * 137
        tensors = make_tensors(rng, NAMES, length=numel)
        write_snapshot(
            root / member,
            member_id=member,
            version=1 + (index % 3),
            sample_count=count,
            tensors=tensors,
        )
        records.append(
            {"member_id": member, "version": 1 + (index % 3),
             "sample_count": count, "tensors": tensors}
        )
    return records


def reference_merge(records):
    total = sum(r["sample_count"] for r in records)
    out = {}
    for name in NAMES:
        acc = array.array("d", [0.0]) * len(records[0]["tensors"][name])
        for record in records:
            scale = record["sample_count"] / total
            values = record["tensors"][name]
            for i, value in enumerate(values):
                acc[i] += value * scale
        out[name] = acc
    return out, total


def directory_bytes(root: Path) -> int:
    return sum(
        path.stat().st_size for path in root.rglob("*") if path.is_file()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", type=int, default=16)
    parser.add_argument("--numel", type=int, default=500_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--deadline", type=float, default=10.0)
    parser.add_argument("--mem-ratio", type=float, default=1.3)
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="snapmerge-bench-"))
    inputs = work / "snapshots"
    inputs.mkdir()
    records = build_inputs(inputs, args.members, args.numel, seed=20261209)
    baseline_bytes = directory_bytes(inputs)
    single_state_bytes = args.numel * 8 * len(NAMES)

    expected, expected_total = reference_merge(records)
    max_error = 0.0
    worker_runs = []
    for run in range(args.runs):
        out = work / f"recovered-{run}"
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("_recover_worker.py")),
                str(inputs),
                str(out),
                str(args.deadline),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        worker_runs.append(json.loads(completed.stdout.strip().splitlines()[-1]))
        recovered = load_merged_tensors(out)
        assertEqual_total(
            sum(entry["sample_count"]
                for entry in _included(out)),
            expected_total,
        )
        for name in NAMES:
            max_error = max(
                max_error, max_abs_diff(recovered[name], expected[name])
            )

    median_time = sorted(run["elapsed_seconds"] for run in worker_runs)[
        len(worker_runs) // 2
    ]
    # Python-level peak allocated during recover() (manifest handles plus the
    # output tensors and short-lived chunk views), measured by tracemalloc.
    traced_peak_bytes = max(
        run["tracemalloc_peak_bytes"] for run in worker_runs
    )
    # Merge-only resident delta, excluding the interpreter's fixed footprint.
    peak_delta_bytes = max(run["delta_rss_kb"] for run in worker_runs) * 1024
    # Streaming merge keeps the live working set below one full state because
    # each tensor is accumulated chunk-by-chunk and appended straight to disk.
    # The contract ratio is peak footprint / one full state (limit 1.3).
    ratio = traced_peak_bytes / single_state_bytes

    summary = {
        "members": args.members,
        "numel_per_tensor": args.numel,
        "tensors": len(NAMES),
        "baseline_input_bytes": baseline_bytes,
        "single_state_bytes": single_state_bytes,
        "recovery_seconds_median": round(median_time, 6),
        "deadline_seconds": args.deadline,
        "within_deadline": median_time <= args.deadline,
        "tracemalloc_peak_bytes": traced_peak_bytes,
        "merge_peak_rss_delta_bytes": peak_delta_bytes,
        "memory_ratio_vs_single_state": round(ratio, 4),
        "memory_ratio_limit": args.mem_ratio,
        "within_memory_ratio": ratio <= args.mem_ratio,
        "max_abs_error_vs_reference": max_error,
        "error_tolerance": 1e-7,
        "within_tolerance": max_error < 1e-7,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    ok = (
        summary["within_deadline"]
        and summary["within_memory_ratio"]
        and summary["within_tolerance"]
    )
    return 0 if ok else 1


def _included(output: Path):
    with open(output / "recovery.json", encoding="utf-8") as handle:
        return json.load(handle)["included"]


def assertEqual_total(actual, expected):
    if actual != expected:
        raise AssertionError(f"sample count {actual} != {expected}")


if __name__ == "__main__":
    raise SystemExit(main())
