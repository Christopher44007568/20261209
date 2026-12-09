"""Independent reference helpers for test-side verification.

These helpers deliberately re-implement the expected math and lifecycle
rules without importing :mod:`snapmerge.merger`, so a bug shared between
implementation and tests cannot hide.
"""

from __future__ import annotations

import array
import random


def reference_weighted_mean(snapshots):
    """Golden weighted mean over the *winning* snapshot of each member.

    ``snapshots`` is a list of dicts with member_id, version, sample_count
    and tensors.  The reference independently applies the once-only ledger,
    highest-version-wins rule and float64 sample weighting.
    """
    seen = set()
    winners = {}
    for snap in snapshots:
        key = (snap["member_id"], snap["version"])
        if key in seen:
            continue
        seen.add(key)
        current = winners.get(snap["member_id"])
        if current is None or snap["version"] > current["version"]:
            winners[snap["member_id"]] = snap

    ordered = [winners[name] for name in sorted(winners)]
    total = sum(snap["sample_count"] for snap in ordered)
    names = sorted(ordered[0]["tensors"])
    out = {}
    for name in names:
        length = len(ordered[0]["tensors"][name])
        acc = array.array("d", [0.0]) * length
        for snap in ordered:
            scale = snap["sample_count"] / total
            values = snap["tensors"][name]
            for i in range(length):
                acc[i] = acc[i] + values[i] * scale
        out[name] = acc
    return out, total, ordered


def make_tensors(rng, names, length, scale=10.0):
    """Deterministic random flat float64 tensors for a snapshot."""
    return {
        name: array.array(
            "d", [rng.uniform(-scale, scale) for _ in range(length)]
        )
        for name in names
    }


def lifecycle_events(rng, members, versions, *, duplicate_prob=0.3):
    """Generate out-of-order submit events with offline/reconnect/duplicates.

    Each member emits a prefix of versions (reconnect adds newer ones);
    some emits are repeated to model duplicate submission.  The returned
    list is shuffled to remove any arrival-order assumptions.
    """
    events = []
    for member in members:
        upto = rng.randint(1, len(versions))
        for version in versions[:upto]:
            events.append((member, version))
            if rng.random() < duplicate_prob:
                events.append((member, version))
    rng.shuffle(events)
    return events


def new_rng(seed):
    return random.Random(seed)
