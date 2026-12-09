"""Variable-length sequence collation for multi-field samples."""

from seqcollate.collate import (
    DEFAULT_IGNORE_INDEX,
    DEFAULT_LABEL_FIELD,
    DEFAULT_PAD_VALUES,
    collate_batch,
)

__all__ = [
    "DEFAULT_IGNORE_INDEX",
    "DEFAULT_LABEL_FIELD",
    "DEFAULT_PAD_VALUES",
    "collate_batch",
]

__version__ = "0.1.0"
