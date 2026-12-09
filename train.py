"""CLI entry for the expert-parallel MoE training pipeline."""

from __future__ import annotations

import argparse
import json

from moe_ep.config import Config
from moe_ep.parallel import run_distributed, run_local


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8))
    ap.add_argument("--shard-order", default="contiguous",
                    choices=("contiguous", "strided", "reversed"))
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--microbatches", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=128,
                    help="tokens per microbatch")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--d-hidden", type=int, default=48)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--capacity-factor", type=float, default=1.0)
    ap.add_argument("--vocab", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--collect-logits", action="store_true")
    ap.add_argument("--out", default=None, help="metrics JSON output path")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        d_model=args.d_model, n_experts=args.experts, d_hidden=args.d_hidden,
        vocab=args.vocab, top_k=args.top_k,
        capacity_factor=args.capacity_factor,
        tokens_per_microbatch=args.tokens, microbatches=args.microbatches,
        steps=args.steps, lr=args.lr, seed=args.seed,
        workers=args.workers, shard_order=args.shard_order,
    )
    if cfg.workers == 1:
        result = run_local(cfg, collect_logits=args.collect_logits)
    else:
        result = run_distributed(cfg, collect_logits=args.collect_logits)
    summary = {
        "workers": result["workers"],
        "shard_order": result["shard_order"],
        "tokens_per_sec": result["tokens_per_sec"],
        "peak_rss_kb": result["peak_rss_kb"],
        "history": result["history"],
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
