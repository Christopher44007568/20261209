"""Memory-accounting tests.

The autograd state retained per rank beyond its own logits shard must stay
below 30% of the *full* logits tensor.  We measure the actual tensors stashed
by autograd via saved-tensor hooks rather than trusting estimates.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.autograd.graph import saved_tensors_hooks

from conftest import init_process, run_distributed
from vocab_parallel_ce import VocabParallelCrossEntropyLoss, VocabPartition


class _SavedBytes:
    def __init__(self):
        self.tensors = []

    def pack(self, tensor):
        self.tensors.append(tensor)
        return tensor

    def unpack(self, tensor):
        return tensor


def _memory_worker(rank, world_size, init_file):
    init_process(rank, world_size, init_file)
    vocab_size = 512
    num_rows = 128
    partition = VocabPartition.balanced(vocab_size, world_size)
    module = VocabParallelCrossEntropyLoss(partition)

    gen = torch.Generator().manual_seed(0)
    full_logits = torch.randn(num_rows, vocab_size, generator=gen)
    targets = torch.randint(0, vocab_size, (num_rows,), generator=gen)
    start, end = module.shard_start, module.shard_end
    local = full_logits[:, start:end].clone().requires_grad_(True)

    recorder = _SavedBytes()
    with saved_tensors_hooks(recorder.pack, recorder.unpack):
        loss = module(local, targets)
    loss.backward()

    full_logits_bytes = num_rows * vocab_size * local.element_size()
    retained = sum(t.numel() * t.element_size() for t in recorder.tensors)
    extra = retained - local.numel() * local.element_size()
    extra -= targets.numel() * targets.element_size()  # targets are an input

    # Extra state (per-row max + sum-exp scalars) must be far under 30%.
    assert extra <= 0.30 * full_logits_bytes, (
        f"rank {rank}: extra saved bytes {extra} exceeds 30% of full logits"
    )
    # With a balanced 4-way split even the *total* retained state per rank
    # (shard logits + scalars) stays under 30% of the full logits.
    assert retained - targets.numel() * targets.element_size() <= (
        0.30 * full_logits_bytes
    ), f"rank {rank}: retained {retained} exceeds 30% of full logits"
    # The module's own accounting must agree with the hook measurement.
    assert module.last_extra_saved_bytes == extra

    dist.barrier()
    dist.destroy_process_group()


def test_saved_memory_below_thirty_percent_of_full_logits():
    run_distributed(4, _memory_worker)
