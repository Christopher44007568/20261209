"""End-to-end acceptance run over real worker processes and TCP sockets."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import socket
import tracemalloc
from dataclasses import asdict
from typing import Any

from .clipping import clip_local_shard, dense_reference_clip, squared_norm
from .metrics import AcceptanceThresholds, evaluate_acceptance
from .transport import TcpScalarAllReduce, serve_scalar_all_reduce


def _make_shard(seed: int, rank: int, elements: int) -> list[float]:
    generator = random.Random(f"{seed}:{rank}")
    return [generator.gauss(0.0, 1.0) for _ in range(elements)]


def _worker(
    rank: int,
    elements: int,
    max_norm: float,
    seed: int,
    host: str,
    port: int,
    output: Any,
    queue: Any,
) -> None:
    try:
        shard = _make_shard(seed, rank, elements)
        offset = rank * elements
        with TcpScalarAllReduce(host, port, timeout=30.0) as collective:
            tracemalloc.start()
            result = clip_local_shard(shard, max_norm, collective.all_reduce_sum)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            protocol_bytes = collective.protocol_bytes
        for index, value in enumerate(shard):
            output[offset + index] = value
        queue.put(
            {
                "rank": rank,
                "global_norm": result.global_norm,
                "scale": result.scale,
                "protocol_bytes": protocol_bytes,
                "peak_extra_bytes": max(peak, 1),
            }
        )
    except BaseException as exc:
        queue.put({"rank": rank, "error": f"{type(exc).__name__}: {exc}"})


def run_acceptance(
    *,
    workers: int = 4,
    elements_per_worker: int = 65_536,
    seed: int = 20_261_209,
    bytes_per_parameter: int = 8,
    max_norm: float | None = None,
    thresholds: AcceptanceThresholds | None = None,
) -> dict[str, Any]:
    """Run workers, compare against dense clipping, and apply all gates."""
    if workers < 2:
        raise ValueError("workers must be at least two")
    if elements_per_worker < 1:
        raise ValueError("elements_per_worker must be positive")

    shards = [
        _make_shard(seed, rank, elements_per_worker) for rank in range(workers)
    ]
    reference_norm = math.sqrt(
        math.fsum(squared_norm(shard) for shard in shards)
    )
    if not math.isfinite(reference_norm) or reference_norm == 0.0:
        raise ValueError("generated gradient has an invalid norm")
    threshold = max_norm if max_norm is not None else reference_norm * 0.60

    reference, dense_norm, dense_scale = dense_reference_clip(shards, threshold)
    total_elements = workers * elements_per_worker
    context = mp.get_context("spawn")
    output = context.Array("d", total_elements, lock=False)
    queue = context.Queue()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(workers)
    host, port = listener.getsockname()

    processes = [
        context.Process(
            target=_worker,
            args=(
                rank,
                elements_per_worker,
                threshold,
                seed,
                host,
                port,
                output,
                queue,
            ),
        )
        for rank in range(workers)
    ]
    server_bytes = (0, 0)
    records: list[dict[str, Any]] = []
    try:
        for process in processes:
            process.start()
        server_bytes = serve_scalar_all_reduce(listener, workers, timeout=30.0)
        for _ in range(workers):
            records.append(queue.get(timeout=30.0))
        for process in processes:
            process.join(timeout=30.0)
            if process.exitcode != 0:
                raise RuntimeError(f"worker {process.pid} exited {process.exitcode}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
        listener.close()
        queue.close()

    errors = [record for record in records if "error" in record]
    if errors:
        raise RuntimeError(f"worker failure: {errors}")

    max_parameter_error = max(
        abs(output[index] - reference[index]) for index in range(total_elements)
    )
    max_worker_scale_error = max(
        abs(record["scale"] - dense_scale) for record in records
    )
    max_worker_norm_error = max(
        abs(record["global_norm"] - dense_norm) for record in records
    )
    worker_bytes = sum(record["protocol_bytes"] for record in records)
    protocol_bytes_per_worker = math.ceil(worker_bytes / workers)
    peak_extra_bytes = max(record["peak_extra_bytes"] for record in records)
    report = evaluate_acceptance(
        world_size=workers,
        local_elements=elements_per_worker,
        bytes_per_parameter=bytes_per_parameter,
        protocol_bytes_per_worker=protocol_bytes_per_worker,
        protocol_extra_bytes=peak_extra_bytes,
        max_parameter_error=max_parameter_error,
        thresholds=thresholds,
    )
    result = {
        "report": asdict(report),
        "configuration": {
            "workers": workers,
            "elements_per_worker": elements_per_worker,
            "total_elements": total_elements,
            "seed": seed,
            "max_norm": threshold,
            "bytes_per_parameter": bytes_per_parameter,
        },
        "numerics": {
            "dense_global_norm": dense_norm,
            "dense_scale": dense_scale,
            "max_parameter_error": max_parameter_error,
            "max_worker_scale_error": max_worker_scale_error,
            "max_worker_norm_error": max_worker_norm_error,
        },
        "transport": {
            "worker_bytes_total": worker_bytes,
            "server_bytes_total": sum(server_bytes),
            "bytes_per_worker": protocol_bytes_per_worker,
        },
    }
    output = None
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--elements-per-worker", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=20_261_209)
    parser.add_argument("--max-norm", type=float)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_acceptance(
        workers=args.workers,
        elements_per_worker=args.elements_per_worker,
        seed=args.seed,
        max_norm=args.max_norm,
    )
    print(json.dumps(result, indent=2 if args.json else None, sort_keys=True))
    return 0 if result["report"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
