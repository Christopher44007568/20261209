"""PyTorch integration: save/restore model + optimizer state consistently.

State dicts are flattened into tensor entries with reversible JSON-path
names; leaf type tags and container kinds are kept in the checkpoint
metadata so ``load_torch`` rebuilds the exact original structure.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .load import gather, load_sharded
from .save import save_sharded

_META_KEY = "torch_state"


def _flatten(node, path: list, flat: dict, types: dict, containers: dict) -> None:
    import torch

    if isinstance(node, dict):
        containers[json.dumps(path)] = "dict"
        for key, value in node.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise TypeError(f"unsupported dict key at {path!r}: {key!r}")
            _flatten(value, path + [["k", key]], flat, types, containers)
    elif isinstance(node, (list, tuple)):
        containers[json.dumps(path)] = "tuple" if isinstance(node, tuple) else "list"
        for idx, value in enumerate(node):
            _flatten(value, path + [["i", idx]], flat, types, containers)
    elif isinstance(node, torch.Tensor):
        flat[json.dumps(path)] = node.detach().cpu().numpy()
        types[json.dumps(path)] = "tensor"
    elif isinstance(node, (bool, int, float)):
        flat[json.dumps(path)] = np.asarray(node)
        types[json.dumps(path)] = type(node).__name__
    elif node is None:
        containers[json.dumps(path)] = "none"
    else:
        raise TypeError(f"unsupported state_dict leaf at {path!r}: {type(node)}")


def flatten_state_dict(state_dict: dict, prefix: str):
    """-> (flat name -> ndarray, leaf type tags, container kinds)."""
    flat: dict[str, np.ndarray] = {}
    types: dict[str, str] = {}
    containers: dict[str, str] = {}
    _flatten(state_dict, [["k", prefix]], flat, types, containers)
    return flat, types, containers


def unflatten_state_dict(flat: dict, types: dict, containers: dict):
    """Inverse of :func:`flatten_state_dict` (returns ``{prefix: node}``)."""
    import torch

    children: dict[str, set] = defaultdict(set)
    for path_json in list(containers) + list(flat):
        path = json.loads(path_json)
        children[json.dumps(path[:-1])].add(tuple(path[-1]))

    def assemble(path: list):
        here = json.dumps(path)
        kind = containers.get(here, "dict" if not path else None)
        if kind is None:  # leaf
            arr = flat[here]
            tag = types[here]
            if tag == "tensor":
                return torch.from_numpy(np.ascontiguousarray(arr).copy())
            return {"int": int, "float": float, "bool": bool}[tag](arr.item())
        if kind == "none":
            return None
        kids = children[here]
        if kind == "dict":
            return {key: assemble(path + [["k", key]]) for tag, key in kids}
        items = [assemble(path + [["i", idx]]) for idx in range(len(kids))]
        return tuple(items) if kind == "tuple" else items

    return assemble([])


def save_torch(
    model,
    optimizer,
    directory: str | Path,
    *,
    step: int | None = None,
    **kwargs,
):
    """Save model + optimizer state as one sharded checkpoint."""
    flat: dict[str, np.ndarray] = {}
    types: dict[str, str] = {}
    containers: dict[str, str] = {}
    for prefix, state_dict in (
        ("model", model.state_dict()),
        ("optim", optimizer.state_dict()),
    ):
        f, t, c = flatten_state_dict(state_dict, prefix)
        flat.update(f)
        types.update(t)
        containers.update(c)
    metadata = {_META_KEY: {"types": types, "containers": containers}}
    return save_sharded(flat, directory, step=step, metadata=metadata, **kwargs)


def load_torch(
    directory: str | Path,
    model,
    optimizer,
    *,
    num_workers: int = 1,
    thread_count: int = 8,
) -> None:
    """Restore model + optimizer state in place from a sharded checkpoint.

    Works with any worker count regardless of how the checkpoint was
    saved; all bytes are integrity-verified before being applied.
    """
    states = [
        load_sharded(
            directory,
            num_workers=num_workers,
            worker_rank=rank,
            thread_count=thread_count,
        )
        for rank in range(num_workers)
    ]
    flat = gather(states)
    meta = states[0].metadata[_META_KEY]
    root = unflatten_state_dict(flat, meta["types"], meta["containers"])
    model.load_state_dict(root["model"])
    optimizer.load_state_dict(root["optim"])


def states_equal(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    """Bitwise comparison of two flat states (model + optimizer)."""
    if set(a) != set(b):
        return False
    for name in a:
        xa, xb = a[name], b[name]
        if xa.shape != xb.shape or xa.dtype != xb.dtype:
            return False
        if not np.array_equal(xa, xb):
            return False
    return True
