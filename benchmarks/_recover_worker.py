"""Isolated recovery worker used for honest peak-memory measurement.

Building the input snapshots and running the merge happen in separate
processes, so the builder's resident memory can never inflate the reported
recovery peak.  The worker prints a JSON line with ru_maxrss (kilobytes on
Linux), elapsed time and the merged tensors' checksum.
"""

from __future__ import annotations

import json
import resource
import sys
import tracemalloc
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapmerge import TensorRole, TensorSpec, recover  # noqa: E402
from snapmerge.cli import load_merged_tensors  # noqa: E402

SPECS = [
    TensorSpec("w", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("ema", TensorRole.EMA),
]


def main() -> int:
    inputs = Path(sys.argv[1])
    output = Path(sys.argv[2])
    deadline = float(sys.argv[3])

    # Pass A: measure the Python allocation peak.  tracemalloc heavily slows
    # element-wise loops, so it runs in a separate, untimed recovery.
    mem_output = output.with_name(output.name + "-memprobe")
    tracemalloc.start()
    mem_result, _ = recover(mem_output, [inputs], specs=SPECS,
                            deadline_seconds=1e9)
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Pass B: timed recovery with no instrumentation overhead.
    baseline_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    result, report = recover(output, [inputs], specs=SPECS,
                             deadline_seconds=deadline)
    elapsed = time.perf_counter() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = {
        "elapsed_seconds": elapsed,
        "report_elapsed_seconds": report.elapsed_seconds,
        "baseline_rss_kb": baseline_rss,
        "peak_rss_kb": peak_rss,
        "delta_rss_kb": max(peak_rss - baseline_rss, 0),
        "tracemalloc_peak_bytes": traced_peak,
        "member_count": result.member_count,
        "total_sample_count": result.total_sample_count,
        "tensor_numel": len(load_merged_tensors(output)["w"]),
        "checksum": sum(load_merged_tensors(mem_output)["w"][:1024]),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
