"""Persistent worker process: owns one shard, computes sum-loss/grads."""

from __future__ import annotations

from . import model

_STOP = "STOP"


def worker_loop(in_q, out_q, X_shard, Y_shard):
    n = X_shard.shape[0]
    while True:
        msg = in_q.get()
        if msg == _STOP:
            return
        loss_sum, grad_sums = model.loss_and_grad_sum(msg, X_shard, Y_shard)
        out_q.put((loss_sum, grad_sums, n))
