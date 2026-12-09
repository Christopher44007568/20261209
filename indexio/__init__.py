"""Rust-accelerated batched index gather/scatter for Python.

Public surface:

* :func:`gather` — batch read by index,
* :func:`scatter` — batch write by index with stable duplicate merging,
* :func:`merge_duplicates` — inspect the merged write mapping,
* :class:`IndexError` — raised when an index is out of bounds,
* :mod:`indexio.reference` — pure-Python ground-truth implementation.
"""

from __future__ import annotations

from .core import F64, I64, gather, merge_duplicates, scatter
from .reference import reference_gather, reference_scatter

__all__ = [
    "F64",
    "I64",
    "gather",
    "scatter",
    "merge_duplicates",
    "reference_gather",
    "reference_scatter",
]

__version__ = "0.1.0"
