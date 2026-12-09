"""Coordinator: shards data, supervises workers, recovers from one exit.

Guarantees:
  - exactly-once: a shard partial is committed atomically and accepted
    only once; a lost shard is recomputed from scratch, never partially
    accumulated twice;
  - unique result: shard boundaries and the final shard-order reduction
    are deterministic, so a run with a failure returns the same value as
    a run without one;
  - fast recovery: only the lost shard is recomputed, reassigned to a
    surviving worker immediately after detection.
"""

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field

from .compensated import neumaier_sum
from .worker import CMD_STOP, CMD_SUM, worker_main

POLL_INTERVAL = 0.01


@dataclass
class ReduceResult:
    value: float
    nprocs: int
    committed_counts: dict = field(default_factory=dict)
    recovered_shards: list = field(default_factory=list)
    recovery_seconds: float = 0.0

    @property
    def elements_committed(self):
        return sum(self.committed_counts.values())


def shard_bounds(size, nshards):
    """Deterministic contiguous shard boundaries."""
    base, rem = divmod(size, nshards)
    bounds = []
    start = 0
    for shard_id in range(nshards):
        stop = start + base + (1 if shard_id < rem else 0)
        bounds.append((start, stop))
        start = stop
    return bounds


def reduce_sum(data, nprocs, fail_spec=None, worker_timeout=30.0):
    """Sum `data` with `nprocs` workers, tolerating a single worker exit.

    fail_spec: optional (victim_shard_id, fail_after_fraction) for tests.
    Returns a ReduceResult; `value` is deterministic for fixed (data, nprocs)
    regardless of failures.
    """
    if nprocs < 1:
        raise ValueError("nprocs must be >= 1")
    bounds = shard_bounds(len(data), nprocs)
    ctx = mp.get_context("fork")
    result_queue = ctx.Queue()
    workers = []
    for worker_id in range(nprocs):
        cmd_queue = ctx.Queue()
        proc = ctx.Process(
            target=worker_main,
            args=(worker_id, cmd_queue, result_queue, data, fail_spec),
        )
        proc.start()
        workers.append({"proc": proc, "cmd": cmd_queue, "alive": True})

    pending = {}
    for shard_id, (start, stop) in enumerate(bounds):
        workers[shard_id]["cmd"].put((CMD_SUM, shard_id, start, stop))
        pending[shard_id] = shard_id

    committed = {}
    recovered_shards = []
    recovery_seconds = 0.0
    recovery_started = {}  # shard_id -> detection time
    failure_deadline = time.monotonic() + worker_timeout

    try:
        while len(committed) < nprocs:
            if time.monotonic() > failure_deadline:
                raise TimeoutError("reduction did not complete in time")
            try:
                msg = result_queue.get(timeout=POLL_INTERVAL)
            except queue.Empty:
                msg = None
            if msg is not None:
                _, worker_id, shard_id, partial, count = msg
                if shard_id not in committed:
                    committed[shard_id] = (partial, count)
                    pending.pop(shard_id, None)
                    if shard_id in recovery_started:
                        recovery_seconds = max(
                            recovery_seconds,
                            time.monotonic() - recovery_started.pop(shard_id),
                        )
                continue
            for worker_id, worker in enumerate(workers):
                if not worker["alive"]:
                    continue
                proc = worker["proc"]
                if proc.is_alive():
                    continue
                worker["alive"] = False
                proc.join()
                lost = [s for s, w in pending.items() if w == worker_id]
                if not lost:
                    continue
                healthy = [w for w in workers if w["alive"]]
                if not healthy:
                    raise RuntimeError("all workers exited; cannot recover")
                for shard_id in lost:
                    target = healthy[shard_id % len(healthy)]
                    start, stop = bounds[shard_id]
                    target["cmd"].put((CMD_SUM, shard_id, start, stop))
                    pending[shard_id] = workers.index(target)
                    recovered_shards.append(shard_id)
                    recovery_started[shard_id] = time.monotonic()
    finally:
        for worker in workers:
            if worker["alive"]:
                worker["cmd"].put((CMD_STOP,))
        for worker in workers:
            worker["proc"].join(timeout=5)
            if worker["proc"].is_alive():
                worker["proc"].terminate()

    value = neumaier_sum([committed[s][0] for s in range(nprocs)])
    return ReduceResult(
        value=value,
        nprocs=nprocs,
        committed_counts={s: committed[s][1] for s in range(nprocs)},
        recovered_shards=sorted(recovered_shards),
        recovery_seconds=recovery_seconds,
    )
