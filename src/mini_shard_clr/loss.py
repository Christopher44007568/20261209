"""Weighted InfoNCE-style contrastive loss with two equivalent schedules.

Semantics (shared by every path)
-------------------------------
For canonical row ``r`` the candidate set is ``[positive, negative_1, ...,
negative_K]`` (positive at slot 0). All vectors are L2-normalized, the logit
is ``cosine / temperature + log(semantic_weight[sample])`` and the target is
the positive slot. The row loss is the cross-entropy; the batch loss is the
mean over rows.

The serial reference evaluates rows one by one and keeps one full autograd
graph. The chunked path evaluates ``chunk_size`` rows at once with batched
ops; :func:`chunked_train_step` back-propagates each chunk immediately and
accumulates gradients, which is mathematically the same mean loss while only
one chunk graph is live.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .types import MergedBatch


def _candidate_indices_chunk(batch: MergedBatch, row_slice: slice, device: torch.device) -> torch.Tensor:
    positive = batch.positive_idx[row_slice].unsqueeze(1)
    negatives = batch.negative_idx[row_slice]
    return torch.cat([positive, negatives], dim=1).to(device)


def _weighted_logits(
    query_norm: torch.Tensor,
    candidate_norm: torch.Tensor,
    candidate_idx: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
    candidate_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``[C, L]`` weighted logits.

    ``query_norm`` is ``[C, D]`` (or ``[D]`` for a single row),
    ``candidate_norm`` is ``[C, L, D]`` (or ``[L, D]``).
    """

    if query_norm.ndim == 1:
        similarity = query_norm @ candidate_norm.t()
    else:
        similarity = (query_norm.unsqueeze(1) * candidate_norm).sum(dim=-1)
    log_weights = torch.log(weights[candidate_idx])
    logits = similarity / temperature + log_weights
    if candidate_mask is not None:
        logits = logits.masked_fill(~candidate_mask, -1e9)
    return logits


def serial_contrastive_loss(
    batch: MergedBatch,
    embeddings: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Faithful single-machine reference: one Python iteration per row."""

    if not 0.0 < temperature < 1.0:
        raise ValueError(f"temperature must be in (0, 1), got {temperature}")
    device = embeddings.device
    total = embeddings.new_zeros(())
    target = torch.zeros(1, dtype=torch.long, device=device)

    for row in range(batch.num_rows):
        count = int(batch.negative_counts[row])
        candidate_idx = torch.cat(
            (
                batch.positive_idx[row : row + 1],
                batch.negative_idx[row, :count],
            )
        ).to(device)
        query = F.normalize(embeddings[batch.anchor_idx[row].to(device)], dim=0)
        candidates = F.normalize(embeddings[candidate_idx], dim=-1)
        logits = _weighted_logits(
            query,
            candidates,
            candidate_idx,
            batch.weights.to(device),
            temperature,
        )
        row_loss = F.cross_entropy(logits.unsqueeze(0), target)
        total = total + row_loss
    return total / batch.num_rows


def chunked_contrastive_loss(
    batch: MergedBatch,
    embeddings: torch.Tensor,
    temperature: float = 0.07,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Batched chunk math returning one scalar with a single retained graph.

    Used by the equivalence tests/benchmark so gradients can be compared with
    the serial reference under identical single-backward semantics.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    device = embeddings.device
    weights = batch.weights.to(device)
    total = embeddings.new_zeros(())
    rows = batch.num_rows

    for start in range(0, rows, chunk_size):
        row_slice = slice(start, min(start + chunk_size, rows))
        chunk_rows = batch.anchor_idx[row_slice].numel()
        candidate_idx = _candidate_indices_chunk(batch, row_slice, device)
        query = F.normalize(embeddings[batch.anchor_idx[row_slice].to(device)], dim=-1)
        candidates = F.normalize(embeddings[candidate_idx], dim=-1)
        positive_mask = torch.ones(chunk_rows, 1, dtype=torch.bool, device=device)
        candidate_mask = torch.cat([positive_mask, batch.negative_mask[row_slice].to(device)], dim=1)
        logits = _weighted_logits(
            query,
            candidates,
            candidate_idx,
            weights,
            temperature,
            candidate_mask,
        )
        target = torch.zeros(chunk_rows, dtype=torch.long, device=device)
        chunk_ce_sum = F.cross_entropy(logits, target, reduction="sum")
        total = total + chunk_ce_sum / rows
    return total


def serial_train_step(
    batch: MergedBatch,
    embeddings: torch.Tensor,
    temperature: float = 0.07,
) -> float:
    """Timed serial baseline: full per-row graph, one backward."""

    loss = serial_contrastive_loss(batch, embeddings, temperature)
    loss.backward()
    return float(loss.detach())


def chunked_train_step(
    batch: MergedBatch,
    embeddings: torch.Tensor,
    temperature: float = 0.07,
    chunk_size: int = 16,
) -> float:
    """Optimized schedule: chunked forward with immediate per-chunk backward.

    Gradients accumulate into ``embeddings.grad`` exactly as the gradient of
    the mean row loss; callers zero ``embeddings.grad`` between steps.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    device = embeddings.device
    weights = batch.weights.to(device)
    rows = batch.num_rows
    loss_sum = 0.0

    for start in range(0, rows, chunk_size):
        row_slice = slice(start, min(start + chunk_size, rows))
        chunk_rows = batch.anchor_idx[row_slice].numel()
        candidate_idx = _candidate_indices_chunk(batch, row_slice, device)
        query = F.normalize(embeddings[batch.anchor_idx[row_slice].to(device)], dim=-1)
        candidates = F.normalize(embeddings[candidate_idx], dim=-1)
        positive_mask = torch.ones(chunk_rows, 1, dtype=torch.bool, device=device)
        candidate_mask = torch.cat([positive_mask, batch.negative_mask[row_slice].to(device)], dim=1)
        logits = _weighted_logits(
            query,
            candidates,
            candidate_idx,
            weights,
            temperature,
            candidate_mask,
        )
        target = torch.zeros(chunk_rows, dtype=torch.long, device=device)
        chunk_ce_sum = F.cross_entropy(logits, target, reduction="sum")
        chunk_loss = chunk_ce_sum / rows
        chunk_loss.backward()
        loss_sum += float(chunk_loss.detach())
    return loss_sum


def relative_error(reference: torch.Tensor, candidate: torch.Tensor, eps: float = 1e-12) -> float:
    """Relative Frobenius error for tensors; scalar relative error for scalars."""

    ref = reference.detach().to(torch.float64)
    cand = candidate.detach().to(torch.float64)
    if ref.ndim == 0:
        denominator = max(float(ref.abs()), eps)
        return float((cand - ref).abs() / denominator)
    denominator = float(torch.linalg.norm(ref))
    if denominator <= eps:
        return float(torch.linalg.norm(cand - ref))
    return float(torch.linalg.norm(cand - ref) / denominator)


def grad_relative_error(reference_grad: torch.Tensor, candidate_grad: torch.Tensor) -> float:
    return relative_error(reference_grad, candidate_grad)


def zero_grad(embeddings: torch.Tensor) -> None:
    if embeddings.grad is not None:
        embeddings.grad.zero_()
