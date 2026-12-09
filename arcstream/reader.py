"""Streaming, resynchronising archive reader.

Data packets precede manifest packets in the physical stream, so a file's
bytes arrive before its name.  The reader therefore spools each entry into
a temporary file until the matching manifest record resolves its metadata,
then replays the bounded-size chunks as :class:`EntryData` events.  At most
one spool file per in-flight entry exists and RAM stays bounded by a single
packet plus one chunk, regardless of archive size.
"""

from __future__ import annotations

import os
import tempfile
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from . import format as fmt
from .errors import ArcFormatError, ArcStateError
from .manifest import ManifestStreamer
from .scanner import Corruption, PacketScanner


@dataclass(slots=True)
class EntryStart:
    entry_id: int
    name: str
    size: int
    crc: int
    flags: int


@dataclass(slots=True)
class EntryData:
    entry_id: int
    name: str
    data: bytes
    sequence: int


@dataclass(slots=True)
class EntryEnd:
    entry_id: int
    name: str
    size: int
    expected_crc: int
    actual_crc: int
    ok: bool


@dataclass(slots=True)
class OrphanEntry:
    """A fully received entry whose manifest record was lost or truncated."""

    entry_id: int
    size: int
    actual_crc: int


@dataclass(slots=True)
class VerificationReport:
    ok: bool
    entries: list[dict] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    size_mismatches: list[int] = field(default_factory=list)
    crc_mismatches: list[int] = field(default_factory=list)
    corrupt_packets: list[Corruption] = field(default_factory=list)
    skipped_zero_bytes: int = 0
    packet_count: int = 0
    header_found: bool = False
    truncated: bool = False


class _Spool:
    """Temporary file backing for one entry whose manifest is pending."""

    __slots__ = ("path", "handle", "size", "crc")

    def __init__(self, tmp_dir: str) -> None:
        self.handle = tempfile.NamedTemporaryFile(
            dir=tmp_dir, delete=False, prefix="arcstream-", buffering=0
        )
        self.path = self.handle.name
        self.size = 0
        self.crc = 0

    def write(self, chunk: bytes) -> None:
        self.handle.write(chunk)
        self.size += len(chunk)
        self.crc = zlib.crc32(chunk, self.crc)

    def replay(self, chunk_size: int) -> Iterator[bytes]:
        """Yield the spooled payload again in bounded chunks."""
        self.handle.flush()
        with open(self.path, "rb") as source:
            while True:
                chunk = source.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.close()

    def cleanup(self) -> None:
        self.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class ArcReader:
    """Read an arcstream archive from chunks or a binary file object."""

    def __init__(self, *, spool_dir: str | os.PathLike[str] | None = None) -> None:
        self._spool_dir = spool_dir
        self._spools: dict[int, _Spool] = {}
        self._finished: dict[int, dict] = {}
        self._next_sequence: dict[int, int] = {}
        self._streamer: ManifestStreamer | None = None
        self._header: dict | None = None
        self._corruptions: list[Corruption] = []
        self._packets_seen = 0
        self._finalized = False

    # ---------------------------------------------------------------- public

    def read(self, source, *, chunk_size: int = 64 * 1024) -> Iterator[object]:
        """Lazily yield entry start/data/end events."""
        if hasattr(source, "read"):
            chunks = iter(lambda: source.read(chunk_size), b"")
        else:
            chunks = iter(source)
        yield from self.iter_chunks(chunks)

    def iter_chunks(self, chunks: Iterable[bytes]) -> Iterator[object]:
        if self._finalized:
            raise ArcStateError("reader has already been finalized")
        scanner = PacketScanner(chunks)
        for packet in scanner:
            self._packets_seen += 1
            yield from self._handle_packet(packet)
        self._corruptions.extend(scanner.corruptions)

    def finish(self) -> VerificationReport:
        """Cross-check observed data against the manifest and report results."""
        if self._finalized:
            raise ArcStateError("reader has already been finalized")
        self._finalized = True
        orphans: list[OrphanEntry] = []
        for entry_id, spool in list(self._spools.items()):
            orphans.append(OrphanEntry(entry_id, spool.size, spool.crc))
            spool.cleanup()
            if entry_id not in self._finished:
                self._finished[entry_id] = {
                    "id": entry_id,
                    "name": None,
                    "size": spool.size,
                    "crc": spool.crc,
                }
        self._spools.clear()
        self._pending_orphans = orphans

        report = VerificationReport(
            ok=False,
            entries=list(self._streamer.entries) if self._streamer else [],
            corrupt_packets=list(self._corruptions),
            skipped_zero_bytes=sum(
                item.length for item in self._corruptions if item.zero_bytes
            ),
            packet_count=self._packets_seen,
            header_found=self._header is not None,
            truncated=self._header is None,
        )
        if self._header is None:
            return report
        try:
            self._streamer.finish()
        except ArcFormatError:
            report.truncated = True
        report.entries = list(self._streamer.entries)

        for entry in report.entries:
            state = self._finished.get(entry["id"])
            if state is None:
                report.missing.append(entry["id"])
                continue
            if state["size"] != entry["size"]:
                report.size_mismatches.append(entry["id"])
            if state["crc"] != entry["crc"]:
                report.crc_mismatches.append(entry["id"])

        if self._header["packet_count"] != self._packets_seen:
            report.truncated = True
        hard_corruption = any(not item.zero_bytes for item in report.corrupt_packets)
        report.ok = (
            not report.truncated
            and not hard_corruption
            and not report.missing
            and not report.size_mismatches
            and not report.crc_mismatches
            and self._header["manifest_size"] == self._streamer.bytes_consumed
        )
        return report

    def orphans(self) -> list[OrphanEntry]:
        """Entries whose data is complete but whose manifest never arrived."""
        if not self._finalized:
            raise ArcStateError("call finish() before reading orphans")
        return list(getattr(self, "_pending_orphans", ()))

    def entry_state(self, entry_id: int) -> dict | None:
        """Observed size/CRC for one entry, or ``None`` if never seen."""
        state = self._finished.get(entry_id)
        return dict(state) if state is not None else None

    def extract(self, source, destination, *, chunk_size: int = 64 * 1024) -> VerificationReport:
        """Extract every recoverable entry under ``destination``."""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        handles: dict[int, tuple[object, Path]] = {}
        flags: dict[int, int] = {}
        try:
            for event in self.read(source, chunk_size=chunk_size):
                if isinstance(event, EntryStart):
                    try:
                        path = _safe_join(destination, event.name)
                    except ArcFormatError:
                        for spool in self._spools.values():
                            spool.cleanup()
                        raise
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handles[event.entry_id] = (open(path, "wb"), path)
                    flags[event.entry_id] = event.flags
                elif isinstance(event, EntryData):
                    handles[event.entry_id][0].write(event.data)
                elif isinstance(event, EntryEnd):
                    handle, path = handles.pop(event.entry_id)
                    handle.close()
                    if flags.pop(event.entry_id, 0) & fmt.FLAG_EXECUTABLE:
                        os.chmod(path, 0o755)
        finally:
            for handle, _ in handles.values():
                handle.close()
        return self.finish()

    # --------------------------------------------------------------- internal

    def _handle_packet(self, packet) -> Iterator[object]:
        if packet.packet_type == fmt.TYPE_DATA:
            yield from self._handle_data(packet)
        elif packet.packet_type == fmt.TYPE_MANIFEST:
            if self._streamer is None:
                raise ArcFormatError("manifest packet before terminal header")
            for entry in self._streamer.feed(packet.payload):
                yield from self._resolve_entry(entry)
        else:
            yield from self._handle_header(packet)

    def _handle_data(self, packet) -> Iterator[object]:
        entry_id, sequence, _last, chunk = fmt.parse_data_fragment(packet.payload)
        expected = self._next_sequence.get(entry_id, 0)
        if sequence != expected:
            self._corruptions.append(
                Corruption(packet.offset, len(packet.payload), "fragment gap", False)
            )
            return
        self._next_sequence[entry_id] = sequence + 1

        spool = self._spools.get(entry_id)
        if spool is None:
            spool = _Spool(self._spool_dir or tempfile.gettempdir())
            self._spools[entry_id] = spool
        spool.write(bytes(chunk))

        if _last:
            yield from self._finalise_spool(entry_id, spool)

    def _handle_header(self, packet) -> Iterator[object]:
        if self._header is not None:
            self._corruptions.append(
                Corruption(packet.offset, len(packet.payload), "duplicate header", False)
            )
            return
        (
            version,
            flags,
            packet_count,
            entry_count,
            manifest_size,
            zero_fragment_count,
            manifest_tail,
        ) = fmt.parse_header_fixed(packet.payload)
        if version != fmt.FORMAT_VERSION:
            raise ArcFormatError(f"unsupported format version {version}")
        self._header = {
            "flags": flags,
            "packet_count": packet_count,
            "entry_count": entry_count,
            "manifest_size": manifest_size,
            "zero_fragment_count": zero_fragment_count,
        }
        self._streamer = ManifestStreamer(entry_count)
        if manifest_tail:
            for entry in self._streamer.feed(bytes(manifest_tail)):
                yield from self._resolve_entry(entry)

    def _resolve_entry(self, entry: dict) -> Iterator[object]:
        spool = self._spools.get(entry["id"])
        if spool is None:
            return
        yield EntryStart(
            entry["id"], entry["name"], entry["size"], entry["crc"], entry["flags"]
        )
        replay_chunk_size = max(1024, fmt.PACKET_SIZE // 4)
        for sequence, chunk in enumerate(spool.replay(replay_chunk_size)):
            yield EntryData(entry["id"], entry["name"], chunk, sequence)
        ok = spool.crc == entry["crc"] and spool.size == entry["size"]
        yield EntryEnd(
            entry["id"],
            entry["name"],
            spool.size,
            entry["crc"],
            spool.crc,
            ok,
        )
        self._finished[entry["id"]] = {
            "id": entry["id"],
            "name": entry["name"],
            "size": spool.size,
            "crc": spool.crc,
        }
        spool.cleanup()
        del self._spools[entry["id"]]

    def _finalise_spool(self, entry_id: int, spool: _Spool) -> Iterator[object]:
        if self._streamer is not None:
            known = next(
                (item for item in self._streamer.entries if item["id"] == entry_id),
                None,
            )
            if known is not None:
                yield from self._resolve_entry(known)
                return
        self._finished[entry_id] = {
            "id": entry_id,
            "name": None,
            "size": spool.size,
            "crc": spool.crc,
        }


def _safe_join(root: Path, name: str) -> Path:
    candidate = (root / name).resolve()
    root_resolved = root.resolve()
    if root_resolved not in candidate.parents and candidate != root_resolved:
        raise ArcFormatError(f"entry escapes extraction root: {name}")
    return candidate
