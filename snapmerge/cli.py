"""Command line interface for the snapshot synchronizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import SnapMergeError
from .merger import SnapshotSynchronizer
from .model import TensorRole, TensorSpec
from .npy import read_npy
from .recovery import recover
from .snapshot import discover_snapshots


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snapmerge",
        description="Merge member training snapshots into one weighted state.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    merge_cmd = sub.add_parser("merge", help="merge snapshots into an empty dir")
    merge_cmd.add_argument("output", help="empty output directory")
    merge_cmd.add_argument(
        "inputs", nargs="+", help="snapshot dirs or parent dirs containing them"
    )
    merge_cmd.add_argument(
        "--min-version", type=int, default=0, help="reject snapshots below version"
    )
    merge_cmd.add_argument(
        "--members",
        default="",
        help="comma-separated allow-list of member ids (default: any member)",
    )
    merge_cmd.add_argument(
        "--deadline", type=float, default=10.0, help="recovery budget in seconds"
    )

    verify = sub.add_parser("verify", help="validate snapshots and print a summary")
    verify.add_argument("inputs", nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "merge":
            return _run_merge(args)
        if args.command == "verify":
            return _run_verify(args)
    except SnapMergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except TimeoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    parser.error(f"unknown command {args.command!r}")
    return 1


def _run_merge(args: argparse.Namespace) -> int:
    known = [m.strip() for m in args.members.split(",") if m.strip()] or None
    _, report = recover(
        args.output,
        args.inputs,
        min_version=args.min_version,
        known_members=known,
        deadline_seconds=args.deadline,
    )
    print(json.dumps(report.to_dict(), sort_keys=True, indent=2))
    if report.rejected:
        print(
            f"warning: {len(report.rejected)} snapshot(s) rejected",
            file=sys.stderr,
        )
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    directories = discover_snapshots(args.inputs)
    synchronizer = SnapshotSynchronizer()
    for directory in directories:
        synchronizer.ingest_directory(directory)
    summary = {
        "discovered": len(directories),
        "winning_members": list(synchronizer.winning_members),
        "rejected": [
            {
                "path": item.path,
                "member_id": item.member_id,
                "version": item.version,
                "reason": item.reason.value,
            }
            for item in synchronizer.rejected
        ],
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


def load_merged_tensors(output_dir: str | Path) -> dict:
    """Helper used by tests/operators to read a recovered state back."""
    manifest_path = Path(output_dir) / "manifest.json"
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {
        name: read_npy(Path(output_dir) / entry["file"])
        for name, entry in manifest["tensors"].items()
    }


def make_specs(spec_mapping: dict[str, str]) -> list[TensorSpec]:
    """Build ``TensorSpec`` objects from ``{name: role_value}`` mappings."""
    return [
        TensorSpec(name=name, role=TensorRole(role))
        for name, role in sorted(spec_mapping.items())
    ]
