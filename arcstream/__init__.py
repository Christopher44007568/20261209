"""arcstream: resynchronising, bounded-memory archive stream toolkit."""

from __future__ import annotations

from .errors import ArcFormatError, ArcNameError, ArcStateError, ArcStreamError
from .reader import (
    ArcReader,
    EntryData,
    EntryEnd,
    EntryStart,
    OrphanEntry,
    VerificationReport,
)
from .scanner import Corruption, Packet, PacketScanner
from .writer import ArchiveWriter

__all__ = [
    "ArcFormatError",
    "ArcNameError",
    "ArcReader",
    "ArcStateError",
    "ArcStreamError",
    "ArchiveWriter",
    "Corruption",
    "EntryData",
    "EntryEnd",
    "EntryStart",
    "OrphanEntry",
    "Packet",
    "PacketScanner",
    "VerificationReport",
]

__version__ = "0.1.0"
