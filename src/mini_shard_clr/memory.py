"""Transparent peak-memory model for the two compute schedules.

The acceptance machine is CPU-only and the workload is a miniature toy, so
hardware allocator high-water marks (RSS / ``cuda.max_memory_allocated``) are
dominated by the PyTorch runtime and cannot isolate the contrastive
activation footprint. Following the benchmark contract, we therefore report
``modeled_incremental_tensor_bytes``: a deterministic ledger of the tensor
buffers that each schedule keeps live at its peak.

* The serial reference builds one graph over **all rows** and runs a single
  backward, so every row's forward activations stay live simultaneously.
* The chunked path runs forward + backward per chunk and releases the chunk
  graph immediately, so only ``chunk_size`` rows worth of activations are live.

The shared canonical embedding table and its gradient are model parameters
(identical for both paths) and are excluded; the persistent index/weight
tensors produced by the merge are counted in both paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .types import MergedBatch


@dataclass(frozen=True)
class MemoryLedger:
    serial_peak_bytes: int
    batched_peak_bytes: int
    reduction: float
    method: str
    serial_breakdown: dict[str, int]
    batched_breakdown: dict[str, int]
    parameter_bytes: int


def _per_row_forward_elements(dim: int, candidates: int) -> dict[str, int]:
    l = candidates
    return {
        "query_raw": dim,
        "query_normalized": dim,
        "candidate_raw": l * dim,
        "candidate_normalized": l * dim,
        "similarity": l,
        "logits": l,
        "log_probabilities": l,
        "gathered_weights": l,
        "log_weights": l,
    }


def _per_row_backward_elements(dim: int, candidates: int) -> dict[str, int]:
    l = candidates
    return {
        "grad_candidate_normalized": l * dim,
        "grad_candidate_raw": l * dim,
        "grad_query": dim,
        "grad_logits": l,
    }


def _persistent_bytes(batch: MergedBatch, bytes_per_element: int) -> dict[str, int]:
    r = batch.num_rows
    k = batch.max_negatives
    u = batch.num_samples
    return {
        "anchor_index_int64": r * 8,
        "positive_index_int64": r * 8,
        "negative_index_int64": r * k * 8,
        "negative_mask_bool": r * k,
        "negative_counts_int64": r * 8,
        "canonical_weights_fp32": u * 4,
    }


def model_peak_memory(
    batch: MergedBatch,
    chunk_size: int,
    dtype: torch.dtype = torch.float32,
) -> MemoryLedger:
    """Compute the modeled peak incremental bytes for both schedules."""

    bytes_per_element = torch.empty((), dtype=dtype).element_size()
    dim = batch.dim
    candidates = 1 + batch.max_negatives
    rows = batch.num_rows
    chunk = max(1, min(int(chunk_size), rows))

    fwd_row = _per_row_forward_elements(dim, candidates)
    bwd_row = _per_row_backward_elements(dim, candidates)
    fwd_per_row = sum(fwd_row.values())
    bwd_per_row = sum(bwd_row.values())
    persistent = _persistent_bytes(batch, bytes_per_element)
    persistent_bytes = sum(persistent.values())

    # Serial: all rows' forward graphs retained until the single backward;
    # at backward start one row's gradient transient is added on top.
    serial_activation_elements = rows * fwd_per_row + bwd_per_row
    serial_breakdown = {
        "retained_forward_activations": rows * sum(fwd_row.values()) * bytes_per_element,
        "single_row_backward_transient": bwd_per_row * bytes_per_element,
        **{k: v for k, v in persistent.items()},
    }
    serial_peak = serial_activation_elements * bytes_per_element + persistent_bytes
    serial_breakdown["total_peak"] = serial_peak

    # Chunked: one chunk's retained forward graph plus that chunk's backward
    # transient coexist; earlier chunk graphs are already released.
    chunk_rows = chunk
    batched_activation_elements = chunk_rows * (fwd_per_row + bwd_per_row)
    batched_breakdown = {
        "chunk_forward_activations": chunk_rows * sum(fwd_row.values()) * bytes_per_element,
        "chunk_backward_transient": chunk_rows * sum(bwd_row.values()) * bytes_per_element,
        **{k: v for k, v in persistent.items()},
    }
    batched_peak = batched_activation_elements * bytes_per_element + persistent_bytes
    batched_breakdown["total_peak"] = batched_peak

    reduction = 1.0 - batched_peak / serial_peak if serial_peak > 0 else 0.0
    parameter_bytes = batch.num_samples * dim * bytes_per_element
    return MemoryLedger(
        serial_peak_bytes=serial_peak,
        batched_peak_bytes=batched_peak,
        reduction=reduction,
        method="modeled_incremental_tensor_bytes",
        serial_breakdown=serial_breakdown,
        batched_breakdown=batched_breakdown,
        parameter_bytes=parameter_bytes,
    )
