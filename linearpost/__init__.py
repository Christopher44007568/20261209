"""linearpost — C++ fused bias + activation post-processing for linear layers.

Public surface
--------------
* :func:`postprocess` — fused ``activation(x + bias)`` batch call (NumPy or
  stdlib ``array`` buffers).
* :func:`postprocess_inplace` — memory-optimal in-place variant.
* :func:`postprocess_batch` — back-to-back micro-batch calls.
* :func:`apply_flat` — explicit flat ``array`` buffer entry point.
* :mod:`linearpost.reference` — pure-Python ground truth / Python baseline.
* :mod:`linearpost.numpy_ref` — optional NumPy vectorized reference.

The native engine is a stateless AVX2 kernel with a scalar tail and runtime
dispatch, so empty tensors, partial tail blocks and adjacent batches always
match the reference without cross-batch residue.
"""

from __future__ import annotations

from ._native import ACTIVATION_IDS, activation_id
from .core import (
    ACTIVATIONS,
    apply_flat,
    kernel_scratch_bytes,
    library_version,
    linear_postprocess,
    postprocess,
    postprocess_batch,
    postprocess_inplace,
)
from .reference import (
    ACTIVATIONS as REFERENCE_ACTIVATIONS,
    reference_flat,
    reference_postprocess,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ACTIVATIONS",
    "ACTIVATION_IDS",
    "postprocess",
    "postprocess_inplace",
    "postprocess_batch",
    "apply_flat",
    "linear_postprocess",
    "library_version",
    "kernel_scratch_bytes",
    "activation_id",
    "reference_flat",
    "reference_postprocess",
]
