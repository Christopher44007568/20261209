# Expert-Parallel MoE Training Pipeline

Deterministic expert-parallel (EP) training for a mixture-of-experts
block, built for bit-exact reproducibility across worker counts and
shard orders.  CPU + gloo backend, float64 everywhere.

## Guarantees

- **Parity**: with 2/4/8 workers, kept-token logits, loss and parameter
  gradients match the single-worker reference with max relative error
  `<= 1e-6` (in practice exactly `0.0` — results are bit-identical).
- **Exact routing stats**: dropped token ids, dropped counts and
  per-expert load statistics are integers computed from a deterministic
  global assignment; they are identical on every rank and every run.
- **Reproducibility**: same input produces the same routing and the
  same final parameters for any worker count (1/2/4/8) and any
  token->shard order (`contiguous` / `strided` / `reversed`).
- **Performance**: throughput >= 1.6x the single-worker baseline
  (measured ~1.9x at 8 workers on a shared 20-core box) with peak RSS
  growth <= 35% (measured +0%).
- **Conservation**: kept + dropped == total tokens per microbatch and
  per step; loss is normalised by the exact kept-token count.  The
  pipeline never trades extra drops or skipped samples for speed.

## How determinism is achieved

- Data is a pure function of the global token id; sharding only decides
  which rank *owns* a token for the router/dispatch stage.
- Router logits are all-gathered and re-scattered into canonical
  (token-id) order; top-k + capacity assignment is a pure function of
  the global microbatch with `(expert, -prob, token, slot)` tie-breaks.
- Capacity is derived from the *global* token count only.
- Each expert's token set and its canonical order are
  sharding-independent, so per-expert GEMMs (and their gradients) are
  bit-identical for any worker count.  Empty expert batches are skipped
  and contribute exact zero gradients.
- All cross-token reductions run as single GEMMs over the canonical
  full microbatch, identically on every rank; collectives move bits
  only and never reduce numbers.  Extra communication is deliberately
  traded for numerical stability.
- Gradient accumulation sums unnormalised gradients over micro-batches
  in a fixed order and scales once by `1/kept_total` per step.

## Layout

- `moe_ep/config.py` — configuration (model, data, parallelism)
- `moe_ep/data.py` — deterministic data source + shard mapping
- `moe_ep/model.py` — parameters and float64 math primitives
- `moe_ep/router.py` — top-k selection, capacity assignment, load stats
- `moe_ep/comm.py` — `LocalComm` / `GlooComm` (variable-length all-gather)
- `moe_ep/engine.py` — forward/backward, gradient accumulation, training
- `moe_ep/parallel.py` — worker spawning, result merging, timing/memory
- `moe_ep/compare.py` — relative-error comparison reports
- `train.py` — CLI entry point
- `verify.py` — end-to-end acceptance check (writes
  `artifacts/acceptance.json`)
- `tests/` — unit, parity, reproducibility and perf tests

## Running

```bash
# environment: torch+cpu and numpy are expected on PYTHONPATH
export PYTHONPATH=/home/hj/.local/lib/python3.14/site-packages

python train.py --workers 1                 # single-machine reference
python train.py --workers 8 --shard-order strided
python verify.py                            # full acceptance check
python -m pytest -q                         # all tests
python -m pytest -q -m "not perf"           # correctness only
```
