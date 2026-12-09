"""Command-line entry point for parsing a multipart response from a file/stdin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import parse_multipart
from .errors import IncrementalError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="graphql-incremental",
        description="Parse a GraphQL multipart incremental response.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="multipart response file; omit to read stdin",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--content-type", help="response Content-Type header")
    source.add_argument("--boundary", help="multipart boundary without leading --")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16 * 1024,
        help="read size used to exercise incremental parsing",
    )
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    try:
        if args.path:
            stream = Path(args.path).open("rb")
        else:
            stream = sys.stdin.buffer
        with stream:
            def read_chunks():
                while True:
                    chunk = stream.read(args.chunk_size)
                    if not chunk:
                        return
                    yield chunk

            result = parse_multipart(
                read_chunks(),
                content_type=args.content_type,
                boundary=args.boundary,
            )
    except (OSError, IncrementalError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json.dump(
        {
            "data": result.data,
            "errors": result.errors,
            "extensions": result.extensions,
            "labels": {key: list(value) for key, value in result.labels.items()},
            "complete": result.complete,
            "patchCount": result.patch_count,
        },
        sys.stdout,
        ensure_ascii=False,
        indent=2,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
