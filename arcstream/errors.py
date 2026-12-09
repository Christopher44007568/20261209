"""Exception hierarchy for the arcstream package."""

from __future__ import annotations


class ArcStreamError(Exception):
    """Base class for every error raised by arcstream."""


class ArcFormatError(ArcStreamError):
    """Raised when an archive cannot be encoded or decoded structurally."""


class ArcStateError(ArcStreamError):
    """Raised when the reader/writer state machine is used incorrectly."""


class ArcNameError(ArcFormatError):
    """Raised when an entry name is missing, duplicated, or not valid UTF-8."""
