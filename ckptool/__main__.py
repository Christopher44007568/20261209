"""Command line interface: python -m ckptool <info|verify|merge|convert> ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .errors import CheckpointError
from .load import load_full
from .manifest import read_manifest
from .merge import merge


def _cmd_info(args) -> int:
    manifest = read_manifest(Path(args.dir))
    total = sum(s.nbytes for s in manifest.shards)
    print(f"format:      {manifest.format}")
    print(f"step:        {manifest.step}")
    print(f"shards:      {manifest.num_shards} ({total / 2**20:.1f} MiB)")
    print(f"tensors:     {len(manifest.tensors)}")
    print(f"block_size:  {manifest.block_size}")
    print(f"digest:      {manifest.digest()}")
    return 0


def _cmd_verify(args) -> int:
    state = load_full(args.dir, verify=True)
    n_bytes = sum(a.nbytes for a in state.values())
    print(f"OK: {len(state)} tensors, {n_bytes / 2**20:.1f} MiB verified")
    return 0


def _cmd_merge(args) -> int:
    merged = merge(args.src, args.dst)
    print(f"merged into {args.dst} ({merged.num_shards} shard)")
    return 0


def _cmd_convert(args) -> int:
    import torch

    from .save import save_sharded
    from .torch_adapter import flatten_state_dict

    obj = torch.load(args.input, map_location="cpu", weights_only=False)
    state_dict = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    flat, types, containers = flatten_state_dict(state_dict, "model")
    metadata = {"torch_state": {"types": types, "containers": containers}}
    save_sharded(flat, args.dir, num_shards=args.shards, metadata=metadata)
    print(f"converted {args.input} -> {args.dir} ({len(flat)} tensors)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ckptool")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_info = sub.add_parser("info", help="show checkpoint metadata")
    p_info.add_argument("dir")
    p_info.set_defaults(func=_cmd_info)
    p_verify = sub.add_parser("verify", help="fully read and verify a checkpoint")
    p_verify.add_argument("dir")
    p_verify.set_defaults(func=_cmd_verify)
    p_merge = sub.add_parser("merge", help="merge shards into a single-shard checkpoint")
    p_merge.add_argument("src")
    p_merge.add_argument("dst")
    p_merge.set_defaults(func=_cmd_merge)
    p_conv = sub.add_parser("convert", help="convert a torch .pt file to sharded format")
    p_conv.add_argument("input")
    p_conv.add_argument("dir")
    p_conv.add_argument("--shards", type=int, default=None)
    p_conv.set_defaults(func=_cmd_convert)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
