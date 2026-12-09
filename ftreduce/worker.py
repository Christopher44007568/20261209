"""Worker process: computes compensated partial sums for assigned shards."""

import os

from .compensated import neumaier_sum

CMD_SUM = "sum"
CMD_STOP = "stop"


def _maybe_inject_failure(fail_spec, worker_id, shard_id):
    """Exit abruptly to simulate a crash, if this shard is the victim.

    fail_spec is None or (victim_worker_id, fail_after_fraction). The
    victim worker dies via os._exit (no cleanup, like a real crash) on
    its first assignment, BEFORE committing any partial result. The
    crash is tied to the worker rank, not the shard, so a shard
    reassigned to a healthy worker completes normally.
    """
    if fail_spec is None:
        return
    victim_worker, _fraction = fail_spec
    if worker_id == victim_worker:
        os._exit(1)


def worker_main(worker_id, cmd_queue, result_queue, data, fail_spec=None):
    """Loop: receive shard assignments, compute, commit results atomically.

    A shard partial is committed with a single result-queue put, so a shard
    contributes to the final reduction either once or not at all.
    """
    while True:
        msg = cmd_queue.get()
        if msg[0] == CMD_STOP:
            return
        _, shard_id, start, stop = msg
        total = stop - start
        _maybe_inject_failure(fail_spec, worker_id, shard_id)
        partial = neumaier_sum(data, start, stop)
        result_queue.put(("result", worker_id, shard_id, partial, total))
