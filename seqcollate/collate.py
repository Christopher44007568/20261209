"""Vectorized variable-length sequence collation.

Turns a list of multi-field samples into padded batch tensors plus
``attention_mask``, ``position_ids`` and ``loss_mask``.

Invariants guaranteed by construction:

* Real (non-pad) positions depend only on real tokens. Pad positions are
  written once with the configured pad value and never touched by data,
  so padding content can never leak into results.
* Empty samples (length 0) produce all-pad rows with all-zero masks and
  do not affect any other row.
* Every row is a pure function of its own sample: mixing lengths inside a
  batch cannot change per-sample results.
"""

from __future__ import annotations

from itertools import chain
from typing import Any, Mapping, Sequence

import numpy as np
import torch

DEFAULT_PAD_VALUES: dict[str, int] = {
    "input_ids": 0,
    "token_type_ids": 0,
    "labels": -100,
}
DEFAULT_LABEL_FIELD = "labels"
DEFAULT_IGNORE_INDEX = -100


def _flat_values(samples: Sequence[Mapping[str, Any]], name: str, total: int) -> torch.Tensor:
    """Concatenate one field of every sample into a flat 1-D long tensor."""
    values = [sample[name] for sample in samples]
    if any(isinstance(v, torch.Tensor) for v in values):
        parts = []
        for v in values:
            t = torch.as_tensor(v, dtype=torch.long)
            if t.dim() != 1:
                raise ValueError("sequence fields must be 1-D")
            parts.append(t)
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    flat = np.fromiter(chain.from_iterable(values), dtype=np.int64, count=total)
    return torch.from_numpy(flat)


def _sample_length(sample: Mapping[str, Any], fields: Sequence[str]) -> int:
    length: int | None = None
    for name in fields:
        value = sample[name]
        n = int(value.numel()) if isinstance(value, torch.Tensor) else len(value)
        if length is None:
            length = n
        elif n != length:
            raise ValueError(
                f"field '{name}' has length {n}, expected {length}: "
                "all sequence fields of a sample must share one length"
            )
    return 0 if length is None else length


def collate_batch(
    samples: Sequence[Mapping[str, Any]],
    fields: Sequence[str] | None = None,
    pad_values: Mapping[str, int] | None = None,
    label_field: str | None = DEFAULT_LABEL_FIELD,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    padding_side: str = "right",
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Collate ``samples`` into padded batch tensors.

    Args:
        samples: list of dicts; every dict holds the same sequence fields
            (1-D lists or tensors of equal length, possibly 0).
        fields: sequence fields to collate. Defaults to the keys of the
            first sample, preserving insertion order.
        pad_values: per-field pad value; falls back to
            ``DEFAULT_PAD_VALUES`` then to 0.
        label_field: field used to derive ``loss_mask``; ``None`` disables
            label-based masking (``loss_mask`` then equals
            ``attention_mask``).
        ignore_index: label value excluded from ``loss_mask``.
        padding_side: ``"right"`` or ``"left"``.
        device: target device for the output tensors.

    Returns:
        Dict with one ``(B, Lmax)`` int64 tensor per field plus
        ``attention_mask``, ``position_ids`` (both int64) and
        ``loss_mask`` (int64, 1 where a position contributes to the loss).
    """
    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")

    batch_size = len(samples)
    if batch_size == 0:
        raise ValueError("samples must be a non-empty sequence")

    if fields is None:
        fields = list(samples[0].keys())
    else:
        fields = list(fields)
    if not fields:
        raise ValueError("at least one field is required")

    pad_of = {name: (pad_values or {}).get(name, DEFAULT_PAD_VALUES.get(name, 0)) for name in fields}

    lengths_list = [_sample_length(sample, fields) for sample in samples]
    lengths_np = np.array(lengths_list, dtype=np.int64)
    max_length = int(lengths_np.max())

    # Destination indices for one flat scatter, shared by every field and
    # by the mask tensors. ``positions_np`` holds the per-token position
    # id (0..len-1); padding only shifts where tokens land, never values.
    total = int(lengths_np.sum())
    if total:
        rows_np = np.repeat(np.arange(batch_size, dtype=np.int64), lengths_np)
        starts_np = np.cumsum(lengths_np) - lengths_np
        positions_np = np.arange(total, dtype=np.int64) - np.repeat(starts_np, lengths_np)
        cols_np = positions_np
        if padding_side == "left":
            cols_np = positions_np + (max_length - lengths_np)[rows_np]
        flat_index = torch.from_numpy(rows_np * max_length + cols_np)

    # All outputs live in one fused storage: a single allocation plus one
    # whole-buffer zeroing avoids the per-call overhead of many small
    # factory tensors. On CPU the buffer is backed by ``np.zeros`` so the
    # kernel hands us lazily-zeroed pages and we only ever touch memory
    # that real tokens are scattered into. Rows are contiguous (B, Lmax)
    # views; field rows never overlap mask rows, so aliasing cannot
    # corrupt results.
    n_fields = len(fields)
    on_cpu = device is None or torch.device(device).type == "cpu"
    if on_cpu:
        storage = torch.from_numpy(
            np.zeros((n_fields + 3, batch_size, max_length), dtype=np.int64)
        )
    else:
        storage = torch.zeros(
            (n_fields + 3, batch_size, max_length), dtype=torch.long, device=device
        )

    out: dict[str, torch.Tensor] = {}
    flat_cache: dict[str, torch.Tensor] = {}
    for i, name in enumerate(fields):
        row = storage[i]
        pad = pad_of[name]
        if pad != 0:
            row.fill_(pad)
        if total:
            flat_values = _flat_values(samples, name, total)
            flat_cache[name] = flat_values
            row.view(-1)[flat_index] = flat_values.to(device)
        out[name] = row

    # Mask rows are already zero from the fused allocation; scatter the
    # per-token values in one sparse write each. Pad positions are
    # guaranteed to stay exactly 0.
    attention_mask = storage[n_fields]
    position_ids = storage[n_fields + 1]
    loss_mask = storage[n_fields + 2]
    if total:
        attention_mask.view(-1)[flat_index] = 1
        position_ids.view(-1)[flat_index] = torch.from_numpy(positions_np).to(device)
        if label_field is not None and label_field in out:
            flat_labels = flat_cache.get(label_field)
            if flat_labels is None:
                flat_labels = _flat_values(samples, label_field, total)
            loss_mask.view(-1)[flat_index] = (flat_labels != ignore_index).to(torch.long).to(device)
        else:
            loss_mask.view(-1)[flat_index] = 1
    out["attention_mask"] = attention_mask
    out["position_ids"] = position_ids
    out["loss_mask"] = loss_mask
    return out
