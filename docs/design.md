# Stable Cluster Identity Design

## Problem

A stream of vectors must be clustered online while cluster identity remains
meaningful across permuted arrival order and structural changes. A naive
incremental labeler assigns sequential names such as `cluster-0` and may
renumber or globally reassign points when centroids move, clusters merge, or a
cluster splits. That makes downstream features, alerts, or stored sample
records refer to drifting identities.

## Identity layers

The implementation separates three concepts:

1. **Sample identity** (`sample_id`): supplied by the caller or generated as
   `sample-000001`. It is immutable and uniquely identifies one observation.
2. **Current cluster identity**: the active `cluster-000001` ID returned by
   `labels()` and `Assignment.cluster_id`.
3. **Historical identity and lineage**: `SampleRecord.original_cluster_id`,
   merge aliases, `ClusterInfo.parent_id` / `children`, and ordered
   `LineageEvent` records.

Cluster IDs are monotonic, opaque, and never reused. A merge does not create a
new ID: the oldest live cluster by `(born_sequence, cluster_id)` survives.
Every other merged ID is removed from the active cluster table and placed in
`_aliases` pointing to the survivor. `resolve_cluster_id()` follows the alias
chain and rejects cycles or unknown IDs.

A split preserves the original ID for the group containing the cluster's
birth anchor. Other groups receive fresh cluster IDs with `parent_id` set to
the original cluster. This gives a stable continuation for the anchor core
while making every moved subgroup's transition explicit.

## Online assignment

For each prepared vector, the engine computes the distance key to every active
cluster:

- Euclidean: squared distance to the incremental centroid.
- Cosine: distance from a unit-normalized vector to the average of normalized
  member vectors.

Candidates inside `radius` are selected by deterministic
`(distance_key, born_sequence)`. If no candidate qualifies and no optional hard
cap is reached, a new cluster is born from the sample. Existing samples are
never revisited during ordinary `add()`.

Cluster statistics are incremental:

- `count`
- component-wise `sum_values`
- component-wise `sum_squares`
- cached `centroid = sum / count`

The sum of squared errors is derived as
`sum_squares - sum^2 / count`, clamped at zero for floating-point roundoff.

## Ordering robustness

Within one process, ordinary arrivals cannot move old samples because
assignment is append-only. Across two runs with permuted order and the same
stable sample IDs, exact partition equality is not a mathematical property of
threshold leader clustering for arbitrary overlapping geometry. The acceptance
workload therefore uses well-separated deterministic Gaussian blobs and a
scale-appropriate radius; all 16 randomized permutations in unit tests and 8
permutations in the benchmark produce the same member-set partition.

`partition_signature(labels)` ignores runtime cluster names and returns sorted
member sets, which is the correct comparator for order-independent partitions.
For ambiguous overlapping data, callers can supply a larger radius or invoke
deterministic merge/split maintenance at batch boundaries.

## Merge and split determinism

Merge survivor choice uses only immutable birth order and ID, not input call
order beyond the already assigned birth sequences. Member statistics and
compact vectors are moved into the survivor; source vector maps are cleared
and the source leaves the active table while remaining in history and alias
state.

Split uses fixed-seed Lloyd clustering:

1. Default seeds start with the birth anchor and greedily add the member
   farthest from the nearest existing seed. Ties follow stored member order.
2. Assignment ties choose the lower group index.
3. Centroids are recomputed until assignments stabilize or
   `max_iterations` is reached.
4. The group containing the birth anchor rebuilds the original
   `ClusterState`; every other group creates one new cluster.

Callers can override seeds with sample IDs or vectors, making split behavior
fully reproducible.

## Resident cluster budget

`resident_cluster_count` is exactly `len(_clusters)` after merged sources are
deleted from the active table. `historical_peak_clusters` is the maximum active
count observed after mutations. `peak_cluster_limit()` returns the integer
bound `floor(peak * (1 + cluster_overhead) + epsilon)`; the default overhead is
0.2. `within_peak_budget()` checks the current active count against that bound.

The benchmark also exercises the economically meaningful rebound case:
20 peak clusters are compacted to 4 merged clusters, then each is split into 6
groups, yielding 24 active clusters. This is exactly
`ceil(20 * 1.2) = 24`.

An optional `max_clusters` hard cap prevents unbounded creation for
deployments that know an absolute slot limit. When the cap is reached, an
out-of-radius vector is assigned to the nearest active cluster instead of
raising or creating another resident cluster.

## Latency and memory

Ordinary update complexity is `O(Kd)`. The implementation uses scalar Python
loops and no third-party dependency; the acceptance machine measures p99
below 1 ms for `d=128`, `K=32`, and 2000 updates, far inside the 50 ms budget.
The unit performance test uses a smaller workload and asserts both p99 and
maximum latency below 50 ms to avoid flaky percentile-only checks.

Raw vectors are retained per active cluster to support deterministic splits.
Merge transfers vectors without duplicating them, and split partitions the
existing vector maps, so active raw-vector storage is bounded by arrived
sample count times dimension. Cluster summaries are fixed-size per cluster.

## Validation matrix

- `python3 -m unittest discover -s tests -v`: 14 correctness, metric, budget,
  lineage, fuzz-invariant, concurrency, and latency tests.
- `python3 bench/validate_clustering.py`: writes
  `artifacts/stable_cluster_validation.json` and exits nonzero if any
  acceptance check fails.
- `python3 examples/quickstart.py`: deterministic merge/split walkthrough.
