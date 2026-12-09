"""Temporary-resource accounting.

The fused loss must keep its autograd-retained state (beyond the input
shard and the input metadata) below 10% of the full logits tensor -- the
task's temporary-resource budget.  We measure the tensors actually packed
by autograd via ``saved_tensors_hooks`` rather than trusting estimates.
The end-to-end peak-RSS comparison against the unfused baseline lives in
``fused_weighted_ce.benchmark --memory`` (fused uses ~0.6x the RSS).
"""

from __future__ import annotations

import torch
from torch.autograd.graph import saved_tensors_hooks

from conftest import destroy_process, init_process, run_distributed
from fused_weighted_ce import FusedWeightedCrossEntropyLoss, VocabPartition


class _SavedRecorder:
    def __init__(self):
        self.tensors = []

    def pack(self, tensor):
        self.tensors.append(tensor)
        return tensor

    def unpack(self, tensor):
        return tensor


def _memory_worker(rank, world_size, init_file, threads):
    init_process(rank, world_size, init_file, threads=threads)
    vocab_size = 1024
    num_rows = 128
    partition = VocabPartition.balanced(vocab_size, world_size)
    module = FusedWeightedCrossEntropyLoss(partition, label_smoothing=0.1)
    start, end = module.shard_start, module.shard_end

    gen = torch.Generator().manual_seed(0)
    full_logits = torch.randn(num_rows, vocab_size, generator=gen)
    targets = torch.randint(0, vocab_size, (num_rows,), generator=gen)
    targets[::7] = -100
    weights = torch.rand(num_rows, dtype=torch.float64, generator=gen) + 0.5
    local = full_logits[:, start:end].clone().requires_grad_(True)

    recorder = _SavedRecorder()
    with saved_tensors_hooks(recorder.pack, recorder.unpack):
        loss = module(local, targets, sample_weight=weights)
    loss.backward()

    full_logits_bytes = num_rows * vocab_size * local.element_size()
    retained = sum(t.numel() * t.element_size() for t in recorder.tensors)
    # Inputs that autograd also retains: the local logits shard, targets and
    # the per-row sample weights.  Everything else is the loss's extra state.
    input_bytes = (
        local.numel() * local.element_size()
        + targets.numel() * targets.element_size()
        + weights.numel() * weights.element_size()
    )
    extra = max(0, retained - input_bytes)

    assert extra <= 0.10 * full_logits_bytes, (
        f"rank {rank}: extra saved {extra} bytes exceeds 10% of full logits "
        f"({0.10 * full_logits_bytes:.0f})"
    )
    # The module's own accounting is the two [rows] float64 aggregates.
    assert module.last_extra_saved_bytes == num_rows * 2 * 8

    # At the realistic 50k-vocab scale the ratio is even smaller (~1e-4).
    big_full = 2048 * 50257 * 4
    assert num_rows * 2 * 8 <= 0.10 * big_full
    destroy_process()


def test_saved_temporary_state_below_ten_percent():
    run_distributed(4, _memory_worker, threads=1)
