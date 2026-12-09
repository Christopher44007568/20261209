"""Training engine: deterministic forward/backward for one MoE block.

Structure per microbatch (identical math on every rank):
  1. data: canonical (token-id ordered) microbatch, pure function of id
  2. router logits computed on the owning shard, all-gathered, then
     re-scattered into canonical order
  3. deterministic top-k + capacity assignment (router.assign)
  4. expert forward on the owner rank only (empty experts skipped)
  5. combine: contributions all-gathered, summed in canonical
     (token, slot) order
  6. residual + head + CE; loss accumulated as (sum, count) so token
     counts are conserved exactly across gradient accumulation

Backward is manual; every cross-token reduction runs as a single GEMM
over the canonical (full) microbatch or over a per-expert token set
whose membership/order is sharding-independent, so gradients are
bit-identical for any worker count and any shard order.
"""

from __future__ import annotations

import os
import time

import numpy as np
from numpy.typing import NDArray

from . import data as data_mod
from . import router as router_mod
from .model import Params, gelu, gelu_grad, softmax


class Engine:
    def __init__(self, cfg, comm):
        self.cfg = cfg
        self.comm = comm
        self.params = Params(cfg, comm.rank, comm.world)
        epw = cfg.experts_per_worker if comm.world > 1 else cfg.n_experts
        self._epw = epw
        self._profile = os.environ.get("MOE_EP_PROFILE") == "1"
        self.phase_times: dict[str, float] = {}

    def _tick(self, phase: str, t0: float) -> float:
        if self._profile:
            now = time.perf_counter()
            self.phase_times[phase] = (self.phase_times.get(phase, 0.0)
                                       + now - t0)
            return now
        return t0

    # ---------------- expert ownership ----------------
    def owner_of(self, expert: int) -> int:
        return expert // self._epw

    # ---------------- forward ----------------
    def forward_microbatch(self, step: int, mb: int) -> dict:
        cfg, comm = self.cfg, self.comm
        n = cfg.tokens_per_microbatch
        t0 = time.perf_counter()
        ids = data_mod.microbatch_ids(step, mb, n)
        x, targets = data_mod.generate(step, mb, n, cfg.d_model,
                                       cfg.vocab, cfg.seed)
        p = self.params
        t0 = self._tick("data", t0)

        # -- router logits: computed on owning shard, gathered, scattered
        shard = data_mod.shard_of(ids, comm.world, cfg.shard_order, n)
        counts = np.bincount(shard, minlength=comm.world).tolist()
        local_pos = np.nonzero(shard == comm.rank)[0]
        local_logits = x[local_pos] @ p.Wr + p.br
        # Pack [pos | logits] into one buffer: a single collective.
        send = np.empty((len(local_pos), 1 + cfg.n_experts),
                        dtype=np.float64)
        send[:, 0] = local_pos
        send[:, 1:] = local_logits
        buf = self.comm.gather_rows(send, counts)
        meta = buf[:, 0].astype(np.int64)
        logits = np.empty((n, cfg.n_experts), dtype=np.float64)
        logits[meta] = buf[:, 1:]
        t0 = self._tick("router_gather", t0)

        # -- deterministic routing / capacity
        probs = softmax(logits, axis=1)
        asg = router_mod.assign(probs, cfg.top_k, cfg.capacity())
        top_e, _ = router_mod.topk_experts(probs, cfg.top_k)
        t0 = self._tick("assign", t0)

        # -- expert forward (owner ranks only; empty experts skipped)
        send_meta = []   # (token_pos, slot)
        send_gate = []
        send_out = []
        cache_e = {}
        for e in p.local_experts:
            t = asg.expert_tokens[e]
            if len(t) == 0:
                continue  # empty expert batch: no work, grads stay zero
            xe = x[t]
            z = xe @ p.experts[e]["W1"] + p.experts[e]["b1"]
            h = gelu(z)
            o = h @ p.experts[e]["W2"] + p.experts[e]["b2"]
            cache_e[e] = (t, z, h)
            send_meta.append(np.stack([t, asg.expert_slots[e]], axis=1))
            send_gate.append(asg.expert_gates[e])
            send_out.append(o)
        t0 = self._tick("expert_fwd", t0)
        meta_l = (np.concatenate(send_meta) if send_meta
                  else np.zeros((0, 2), np.int64))
        gate_l = (np.concatenate(send_gate) if send_gate
                  else np.zeros(0, np.float64))
        out_l = (np.concatenate(send_out) if send_out
                 else np.zeros((0, cfg.d_model), np.float64))

        # -- combine: gather all contributions, canonical (pos, slot).
        # Pack [pos | slot | gate | out] into one collective.
        ecounts = [0] * comm.world
        for e in range(cfg.n_experts):
            ecounts[self.owner_of(e)] += len(asg.expert_tokens[e])
        d = cfg.d_model
        packed = np.empty((meta_l.shape[0], 3 + d), dtype=np.float64)
        if meta_l.shape[0]:
            packed[:, 0] = meta_l[:, 0]
            packed[:, 1] = meta_l[:, 1]
            packed[:, 2] = gate_l
            packed[:, 3:] = out_l
        g_all = self.comm.gather_rows(packed, ecounts)
        g_meta = g_all[:, :2].astype(np.int64)
        g_gate = g_all[:, 2]
        g_out = g_all[:, 3:]
        t0 = self._tick("combine_gather", t0)
        order = np.lexsort((g_meta[:, 1], g_meta[:, 0]))
        g_meta, g_gate, g_out = g_meta[order], g_gate[order], g_out[order]

        moe_out = np.zeros((n, cfg.d_model), dtype=np.float64)
        np.add.at(moe_out, g_meta[:, 0], g_out * g_gate[:, None])
        t0 = self._tick("combine_sum", t0)

        # -- residual + head + loss (sum/count; conservation exact)
        y = x + moe_out
        head_logits = y @ p.Wh + p.bh
        hp = softmax(head_logits, axis=1)
        ce = -np.log(hp[np.arange(n), targets])
        kept = asg.kept_mask
        ce_sum = float(ce[kept].sum())
        t0 = self._tick("head_fwd", t0)

        return {
            "ids": ids, "x": x, "targets": targets, "probs": probs,
            "asg": asg, "top_e": top_e, "cache_e": cache_e,
            "g_meta": g_meta, "g_gate": g_gate, "g_out": g_out,
            "y": y, "head_logits": head_logits, "ce": ce,
            "ce_sum": ce_sum, "kept_count": asg.kept_count,
            "kept": kept,
        }

    # ---------------- backward ----------------
    def backward_microbatch(self, fwd: dict, grads: dict) -> None:
        """Accumulate *unnormalised* gradient sums (scaling happens once
        per optimiser step so accumulation order stays canonical)."""
        cfg, p = self.cfg, self.params
        t0 = time.perf_counter()
        x = fwd["x"]
        targets = fwd["targets"]
        kept = fwd["kept"]
        n = x.shape[0]

        # head
        hp = softmax(fwd["head_logits"], axis=1)
        dl = hp
        dl[np.arange(n), targets] -= 1.0
        dl[~kept] = 0.0
        y = fwd["y"]
        grads["Wh"] += y.T @ dl
        grads["bh"] += dl.sum(axis=0)
        dy = dl @ p.Wh.T  # (n, d) gradient at the residual/moe output
        t0 = self._tick("head_bwd", t0)

        # router gates -> probs -> logits (per-token, canonical order)
        asg = fwd["asg"]
        g_meta, g_gate, g_out = fwd["g_meta"], fwd["g_gate"], fwd["g_out"]
        pos = g_meta[:, 0]
        dgate = (dy[pos] * g_out).sum(axis=1)
        denom = np.zeros(n, dtype=np.float64)
        for e in range(cfg.n_experts):
            np.add.at(denom, asg.expert_tokens[e], asg.expert_probs[e])
        s_corr = np.zeros(n, dtype=np.float64)
        np.add.at(s_corr, pos, dgate * g_gate)
        dp_slot = (dgate - s_corr[pos]) / denom[pos]
        dp_full = np.zeros((n, cfg.n_experts), dtype=np.float64)
        dp_full[pos, fwd["top_e"][pos, g_meta[:, 1]]] = dp_slot
        probs = fwd["probs"]
        dl_router = probs * (dp_full - (probs * dp_full).sum(axis=1,
                                                            keepdims=True))
        grads["Wr"] += x.T @ dl_router
        grads["br"] += dl_router.sum(axis=0)
        t0 = self._tick("router_bwd", t0)

        # experts (owner only); empty experts keep zero grads
        for e in p.local_experts:
            entry = fwd["cache_e"].get(e)
            if entry is None:
                continue
            t, z, h = entry
            exp = p.experts[e]
            ge = grads["experts"][e]
            # rows of t in canonical order align with g_meta entries that
            # belong to expert e; recover gates via the assignment.
            gates = asg.expert_gates[e]
            do = dy[t] * gates[:, None]
            ge["W2"] += h.T @ do
            ge["b2"] += do.sum(axis=0)
            dh = do @ exp["W2"].T
            dz = dh * gelu_grad(z)
            ge["W1"] += x[t].T @ dz
            ge["b1"] += dz.sum(axis=0)
        t0 = self._tick("expert_bwd", t0)

    # ---------------- full training ----------------
    def train(self, collect_logits: bool = False) -> dict:
        cfg = self.cfg
        history = []
        kept_logits = [] if collect_logits else None
        for step in range(cfg.steps):
            grads = self.params.zero_grads()
            ce_sum = 0.0
            kept_total = 0
            dropped_ids: list[int] = []
            loads = []
            for mb in range(cfg.microbatches):
                fwd = self.forward_microbatch(step, mb)
                self.backward_microbatch(fwd, grads)
                ce_sum += fwd["ce_sum"]
                kept_total += fwd["kept_count"]
                asg = fwd["asg"]
                dropped_ids.extend(
                    int(fwd["ids"][i]) for i in asg.dropped_positions)
                loads.append(asg.load_stats())
                if collect_logits:
                    kept_logits.append({
                        "step": step, "mb": mb,
                        "pos": fwd["ids"][fwd["kept"]],
                        "logits": fwd["head_logits"][fwd["kept"]].copy(),
                    })
            assert kept_total + len(dropped_ids) == cfg.tokens_per_step, (
                "token conservation violated: "
                f"{kept_total} + {len(dropped_ids)} != {cfg.tokens_per_step}")
            scale = 1.0 / kept_total
            for k in ("Wr", "br", "Wh", "bh"):
                grads[k] *= scale
            for e in grads["experts"]:
                for k in grads["experts"][e]:
                    grads["experts"][e][k] *= scale
            self.params.apply_grads(grads, cfg.lr)
            history.append({
                "step": step,
                "loss": ce_sum / kept_total,
                "kept": kept_total,
                "dropped": len(dropped_ids),
                "dropped_ids": sorted(dropped_ids),
                "loads": loads,
            })
            last_grads = grads
        return {
            "history": history,
            "kept_logits": kept_logits,
            "last_grads": last_grads,
            "final_shared": {k: v.copy()
                             for k, v in self.params.shared_state().items()},
            "final_experts": {e: {k: v.copy() for k, v in
                                  self.params.experts[e].items()}
                              for e in self.params.local_experts},
        }
