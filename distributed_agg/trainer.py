"""Multi-worker trainer with weighted loss/gradient aggregation."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from .aggregator import aggregate
from .partition import shard_slices, uneven_shard_sizes
from .worker import worker_loop, _STOP


class MultiWorkerTrainer:
    """Synchronous data-parallel trainer over persistent processes.

    Each worker keeps its (possibly unevenly sized) shard and returns
    sum-statistics; the master aggregates them weighted by sample
    count, matching full-batch training up to float rounding.
    """

    def __init__(self, params, X, Y, n_workers, lr=0.01, shard_seed=0,
                 shard_sizes=None, mp_context="fork"):
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        self.lr = lr
        self.n_workers = n_workers
        if shard_sizes is None:
            shard_sizes = uneven_shard_sizes(X.shape[0], n_workers, seed=shard_seed)
        if sum(shard_sizes) != X.shape[0]:
            raise ValueError("shard sizes must sum to n_samples")
        self.shard_sizes = list(shard_sizes)

        ctx = mp.get_context(mp_context)
        self._in_qs = []
        self._out_qs = []
        self._procs = []
        for sl in shard_slices(self.shard_sizes):
            in_q = ctx.Queue()
            out_q = ctx.Queue()
            proc = ctx.Process(
                target=worker_loop,
                args=(in_q, out_q, X[sl], Y[sl]),
                daemon=True,
            )
            proc.start()
            self._in_qs.append(in_q)
            self._out_qs.append(out_q)
            self._procs.append(proc)
        self.last_loss_ = None

    def step(self):
        for in_q in self._in_qs:
            in_q.put(self.params)
        results = [out_q.get() for out_q in self._out_qs]
        loss, grads = aggregate(results)
        self.last_loss_ = loss
        for name in self.params:
            self.params[name] -= self.lr * grads[name]
        return loss

    def close(self):
        for in_q in self._in_qs:
            in_q.put(_STOP)
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
        self._procs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
