"""End-to-end demonstration of the snapshot synchronizer.

Builds a small federation of training members that finish at different
times, including an offline member, a reconnecting member that submits a
newer version, an exact duplicate and an empty placeholder.  It then runs an
independent recovery into an empty directory and prints the acceptance
evidence: weighting, once-only versions, rejection reasons, timing and error.
"""

from __future__ import annotations

import array
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapmerge import (
    RejectReason,
    SnapshotSynchronizer,
    TensorRole,
    TensorSpec,
    max_abs_diff,
    recover,
    write_snapshot,
)
from snapmerge.cli import load_merged_tensors

SPECS = [
    TensorSpec("w", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("ema", TensorRole.EMA),
]


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="snapmerge-demo-"))
    incoming = work / "snapshots"
    incoming.mkdir()

    def submit(member, version, count, value):
        write_snapshot(
            incoming / f"{member}-v{version}",
            member_id=member,
            version=version,
            sample_count=count,
            tensors={
                "w": array.array("d", [value, value, value, value]),
                "momentum": array.array("d", [value / 2] * 4),
                "ema": array.array("d", [value / 4] * 4),
            },
        )

    # alpha: 30 samples at value 10; beta: 70 samples at value 0.
    submit("alpha", 1, 30, 10.0)
    submit("beta", 1, 70, 0.0)
    # gamma reconnects: v1 is superseded by a later v2.
    submit("gamma", 1, 20, 5.0)
    submit("gamma", 2, 20, 8.0)

    # Exact duplicate submission (same member + version).
    import shutil

    shutil.copytree(incoming / "alpha-v1", incoming / "alpha-v1-copy")

    # Empty placeholder snapshot that must never contribute weight.
    ghost = incoming / "ghost"
    ghost.mkdir()
    (ghost / "manifest.json").write_text(
        json.dumps(
            {
                "format": "snapmerge/1",
                "member_id": "ghost",
                "version": 1,
                "sample_count": 1,
                "tensors": {},
            }
        ),
        encoding="utf-8",
    )

    sync = SnapshotSynchronizer(SPECS, min_version=1)
    for child in sorted(incoming.iterdir()):
        sync.ingest_directory(child)

    output = work / "recovered"
    result, report = recover(output, [incoming], specs=SPECS, min_version=1)
    merged = load_merged_tensors(output)

    # Independent expectation over the winning snapshots only.
    # alpha(30 @10), beta(70 @0), gamma v2(20 @8) -> 120 samples.
    expected_w = (30 * 10.0 + 70 * 0.0 + 20 * 8.0) / 120.0
    error = max_abs_diff(
        merged["w"], array.array("d", [expected_w] * 4)
    )

    summary = {
        "output_dir": str(output),
        "winning_members": list(sync.winning_members),
        "total_sample_count": result.total_sample_count,
        "merged_w": list(merged["w"]),
        "expected_w": expected_w,
        "max_abs_error": error,
        "recovery_seconds": report.elapsed_seconds,
        "rejections": [
            {"reason": item.reason.value, "detail": item.detail}
            for item in report.rejected
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    assert error < 1e-7
    assert {item.reason for item in report.rejected} >= {
        RejectReason.PLACEHOLDER,
        RejectReason.DUPLICATE,
    }
    assert report.elapsed_seconds < 10.0
    print("\nAll acceptance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
