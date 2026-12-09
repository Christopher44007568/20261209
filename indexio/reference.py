"""Pure-Python reference implementation defining the ground-truth semantics.

The Rust backend is required to produce results identical to these
routines. They deliberately use only the Python standard library so the
reference can run in any environment, including ones without NumPy.

Semantics:

* Negative indices count from the end, exactly like Python/NumPy.
* All indices are validated first; one out-of-bounds index rejects the
  whole batch and leaves the target array untouched.
* Scatter merges duplicate indices with last-write-wins in batch order,
  which is equivalent to applying the writes one at a time.
* Empty batches are valid no-ops.
"""

from __future__ import annotations

from collections.abc import Sequence


def _resolve(index: int, length: int) -> int:
    resolved = index + length if index < 0 else index
    if resolved < 0 or resolved >= length:
        raise IndexError(
            f"index {index} is out of bounds for array with length {length}"
        )
    return resolved


def reference_gather(source: Sequence, indices: Sequence[int]) -> list:
    """Return ``[source[i] for i in indices]`` with batch-wise validation."""
    length = len(source)
    resolved = [_resolve(int(index), length) for index in indices]
    return [source[position] for position in resolved]


def reference_scatter(target: list, indices: Sequence[int], values: Sequence) -> list:
    """Apply ordered writes to a copy of ``target`` and return it.

    The input ``target`` is never mutated, which mirrors the atomic
    rejection guarantee: either every write lands or none does.
    """
    if len(indices) != len(values):
        raise ValueError("values and indices must have the same length")
    length = len(target)
    resolved = [_resolve(int(index), length) for index in indices]
    result = list(target)
    for position, value in zip(resolved, values):
        result[position] = value
    return result
