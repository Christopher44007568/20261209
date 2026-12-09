#!/usr/bin/env python3
"""Small deterministic end-to-end example for StableClusterer."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_clusters import StableClusterer


def main() -> None:
    rng = random.Random(20261209)
    clusterer = StableClusterer(radius=1.6)

    for cluster_index, center_x in enumerate((0.0, 8.0)):
        for sample_index in range(12):
            vector = (
                center_x + rng.gauss(0.0, 0.12),
                rng.gauss(0.0, 0.12),
            )
            clusterer.add(vector, sample_id=f"blob-{cluster_index}-{sample_index}")

    print("initial clusters:", [info.cluster_id for info in clusterer.clusters()])
    first, second = [info.cluster_id for info in clusterer.clusters()]
    merged = clusterer.merge_clusters([first, second])
    print("merged into:", merged.survivor_id, "from", merged.merged_ids)

    split = clusterer.split_cluster(merged.survivor_id, k=2)
    print("split retained:", split.retained_id, "children:", split.child_ids)
    print("labels:", clusterer.labels())
    print("stats:", clusterer.stats())


if __name__ == "__main__":
    main()
