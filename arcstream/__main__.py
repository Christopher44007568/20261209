"""Command line interface: ``python -m arcstream pack|unpack|verify``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import format as fmt
from .reader import ArcReader, EntryData
from .writer import ArchiveWriter


def _pack(args: argparse.Namespace) -> int:
    with open(args.archive, "wb", buffering=0) as archive:
        with ArchiveWriter(archive, chunk_size=args.chunk_size) as writer:
            for raw in args.files:
                source_path = Path(raw)
                name = source_path.name if args.flat else str(source_path)
                flags = fmt.FLAG_EXECUTABLE if source_path.stat().st_mode & 0o111 else 0
                with open(source_path, "rb", buffering=0) as handle:
                    writer.add_file(name, handle, flags=flags)
    print(f"packed {len(args.files)} file(s) -> {args.archive}")
    return 0


def _unpack(args: argparse.Namespace) -> int:
    with open(args.archive, "rb", buffering=0) as source:
        report = ArcReader().extract(source, args.directory, chunk_size=args.chunk_size)
    _print_report(report)
    return 0 if report.ok else 1


def _verify(args: argparse.Namespace) -> int:
    reader = ArcReader()
    with open(args.archive, "rb", buffering=0) as source:
        for event in reader.read(source, chunk_size=args.chunk_size):
            if isinstance(event, EntryData):
                continue
    report = reader.finish()
    _print_report(report)
    return 0 if report.ok else 1


def _print_report(report) -> None:
    print(f"header_found={report.header_found} packets={report.packet_count}")
    print(f"entries={len(report.entries)} truncated={report.truncated} ok={report.ok}")
    for label, values in (
        ("missing", report.missing),
        ("size_mismatches", report.size_mismatches),
        ("crc_mismatches", report.crc_mismatches),
    ):
        if values:
            print(f"{label}: {values}")
    for item in report.corrupt_packets:
        print(f"corruption@{item.offset}+{item.length}: {item.reason}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arcstream")
    sub = parser.add_subparsers(dest="command", required=True)

    pack = sub.add_parser("pack", help="create an archive")
    pack.add_argument("archive")
    pack.add_argument("files", nargs="+")
    pack.add_argument("--flat", action="store_true", help="store basenames only")
    pack.add_argument("--chunk-size", type=int, default=32 * 1024)
    pack.set_defaults(func=_pack)

    unpack = sub.add_parser("unpack", help="extract an archive")
    unpack.add_argument("archive")
    unpack.add_argument("directory")
    unpack.add_argument("--chunk-size", type=int, default=64 * 1024)
    unpack.set_defaults(func=_unpack)

    verify = sub.add_parser("verify", help="stream and verify an archive")
    verify.add_argument("archive")
    verify.add_argument("--chunk-size", type=int, default=64 * 1024)
    verify.set_defaults(func=_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
