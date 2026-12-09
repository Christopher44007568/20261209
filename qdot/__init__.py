"""Batched quantized dot products: Python front-end over a Rust kernel."""

from .core import DEFAULT_CHUNK, DEFAULT_WORKERS, batch_dot, scratch_bytes
from .reference import (
    SplitMix64,
    python_quantized_batch,
    quantize_vector_f64,
    reference_batch,
)

__all__ = [
    "DEFAULT_CHUNK",
    "DEFAULT_WORKERS",
    "SplitMix64",
    "batch_dot",
    "python_quantized_batch",
    "quantize_vector_f64",
    "reference_batch",
    "scratch_bytes",
]
