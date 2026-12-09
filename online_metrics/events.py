"""Event model for the online classification metrics component.

A `LabelEvent` is the single unit of truth. Three arrival anomalies are
first-class citizens:

* late labels      -- an event whose business time is old but that arrives
                      after newer events; nothing special is required because
                      application is commutative.
* duplicate submit -- the same event (same ``seq``) delivered more than once;
                      exactly-once is enforced by the dedup index.
* correction       -- a new event carrying ``replaces=(old_true, old_pred)``
                      that supersedes a previous submission. Corrections are
                      applied as commutative deltas (-old, +new), so the
                      tracker never needs per-sample memory and the final
                      matrix is independent of arrival order.

A correction with ``y_true=None``/``y_pred=None`` is a retraction (the
previous label is withdrawn entirely).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class LabelEvent:
    """One label submission.

    ``seq`` is a unique, non-negative, producer-assigned sequence number.
    It is the dedup key: re-deliveries must reuse the same ``seq``.
    """

    seq: int
    sample_id: str
    y_true: Optional[str]
    y_pred: Optional[str]
    replaces: Optional[Tuple[str, str]] = None

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError("seq must be non-negative")
        if self.replaces is None and (self.y_true is None or self.y_pred is None):
            raise ValueError("a new label needs both y_true and y_pred")
        if (self.y_true is None) != (self.y_pred is None):
            raise ValueError("y_true and y_pred must both be set or both be None")

    @property
    def is_retraction(self) -> bool:
        return self.replaces is not None and self.y_true is None

    @property
    def is_correction(self) -> bool:
        return self.replaces is not None and self.y_true is not None

    def canonical(self) -> dict:
        return {
            "seq": self.seq,
            "sample": self.sample_id,
            "true": self.y_true,
            "pred": self.y_pred,
            "repl": list(self.replaces) if self.replaces is not None else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> "LabelEvent":
        obj = json.loads(payload)
        repl = obj.get("repl")
        return cls(
            seq=int(obj["seq"]),
            sample_id=str(obj["sample"]),
            y_true=obj.get("true"),
            y_pred=obj.get("pred"),
            replaces=tuple(repl) if repl is not None else None,
        )

    def digest_bytes(self) -> bytes:
        return hashlib.sha256(self.to_json().encode("utf-8")).digest()


class DigestChain:
    """Order-independent running digest over applied events.

    The digest is the XOR of the per-event SHA-256 hashes. XOR is
    commutative, so out-of-order arrival and journal replay in any order
    produce the same digest, which keeps snapshots traceable to exactly
    the set of events that built them.
    """

    __slots__ = ("_acc",)

    def __init__(self, acc: Optional[bytes] = None) -> None:
        self._acc = acc if acc is not None else bytes(32)

    def add(self, event: LabelEvent) -> None:
        h = event.digest_bytes()
        self._acc = bytes(a ^ b for a, b in zip(self._acc, h))

    def hexdigest(self) -> str:
        return self._acc.hex()

    def state(self) -> str:
        return self._acc.hex()

    @classmethod
    def from_state(cls, hex_acc: str) -> "DigestChain":
        return cls(bytes.fromhex(hex_acc))
