# Vocab-Parallel Cross-Entropy

Exact cross-entropy loss for vocabularies sharded across multiple workers
(`torch.distributed` process group). Loss, gradients and per-class token
counts align item-by-item (≤ 1e-5) with the single-machine full-vocabulary
baseline, while each worker only ever stores its own shard.

## Layout

- `vocab_parallel_ce/partition.py` — `VocabPartition`: contiguous block
  sharding; uneven ("long/short") shards and zero-width empty shards are
  first-class citizens.
- `vocab_parallel_ce/loss.py` — `VocabParallelCrossEntropyLoss`: the
  distributed loss module (autograd function + `nn.Module` wrapper).
- `tests/` — distributed correctness and memory-accounting tests.
- `benchmarks/throughput.py` — samples-per-minute comparison against the
  single-device baseline.

## Usage

```python
import torch.distributed as dist
from vocab_parallel_ce import VocabParallelCrossEntropyLoss, VocabPartition

dist.init_process_group("gloo", ...)
partition = VocabPartition(vocab_size=131, shard_sizes=(0, 1, 60, 70))
loss_fn = VocabParallelCrossEntropyLoss(partition, ignore_index=-100)

# local_logits: [batch, shard_width]  (this rank's slice of the LM head)
# targets:      [batch] global class ids, identical on every rank
loss, counts = loss_fn(local_logits, targets, return_counts=True)
loss.backward()   # gradient lands on local_logits, exact per class
```

`reduction="mean" | "sum" | "none"` is supported. Scalar reductions are
returned as float64 scalars so the distributed result matches the exact
single-machine value to well under 1e-5; `"none"` returns per-row losses in
the input dtype. Without an initialised process group the module degrades to
plain single-process cross-entropy.

## How it works

Forward uses three blocking all-reduces over per-row scalars only:

1. `MAX` of the local row maxima → global row max `m` (empty shards
   contribute `-inf`).
2. `SUM` of the local `sum(exp(logit - m))` → global softmax denominator
   (empty shards contribute `0`).
3. `SUM` of the gathered target-class logits (each non-ignored target is
   owned by exactly one shard).

The per-row loss is then `(m + log(sum_exp)) - target_logit`, i.e. the exact
`logsumexp - logit[target]`; nothing is clipped, smoothed or approximated.
Backward rebuilds each shard's softmax from the retained shard-sized exp
buffer and subtracts the one-hot target entries at their exact global class
positions — a single misaligned class would show up as a gradient mismatch
against the baseline, which the tests check element-wise.

## Constraint compliance

- **Exactness**: no probability clipping, no label truncation (out-of-range
  targets raise), and the mean-loss denominator is the exact count of
  non-ignored tokens, replicated from `targets` — an empty shard cannot
  perturb the normalisation state.
- **Empty / uneven shards**: zero-width shards contribute `-inf`/`0` to the
  reductions and empty gradients; shard sizes may differ arbitrarily.
- **Ignored labels / duplicate tokens**: ignored rows contribute exactly
  zero to loss, gradient and class counts; duplicate tokens are counted with
  multiplicity.
- **Memory**: the only full-width tensor retained for backward is the
  shard-sized exp buffer (same size as the shard logits it replaces); all
  other saved state is `O(batch)` scalars. Measured extra state per rank is
  far below 30% of the full logits (`tests/test_memory.py`).
- **Slow shards**: all collectives are blocking, so a straggler shard is
  waited on and never dropped.
- **Throughput**: `python benchmarks/throughput.py` must show ≥ 1.5x the
  single-device samples-per-minute (exits non-zero otherwise).

## Tests & benchmark

```bash
pip install -r requirements.txt
python -m pytest                 # correctness + memory accounting
python benchmarks/throughput.py  # throughput vs single-device baseline
```
