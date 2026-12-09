"""End-to-end deterministic stress runner for the scale-control module.

The runner replays a :class:`~scale_control.scenario.Scenario` script through
a :class:`~scale_control.collectives.DeterministicMesh` for a chosen node
count.  Each round is a transaction:

1. membership barrier (the one allowed extra synchronization); a missing
   node aborts the round with ``skip_dropout`` and no state mutation;
2. canonical global gradient is reconstructed through the all-reduce;
3. every node-local controller replica observes the *same* global statistic
   and transitions in lockstep;
4. commit rounds run the low-precision kernel and the FP64 optimizer;
   overflow rounds skip the optimizer and only the controller backoff moves.

The produced decision trace and optimizer snapshots are therefore identical
for world sizes 2, 4 and 8 when the same script is replayed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .collectives import DeterministicMesh, Membership
from .controller import (
    ACTION_COMMIT,
    ACTION_SKIP_DROPOUT,
    ACTION_SKIP_OVERFLOW,
    ControllerConfig,
    ScaleController,
    build_controller,
)
from .lowprec import ScaledLowPrecisionKernel, all_finite, vector_max_abs
from .optimizer import SGD
from .scenario import (
    EVENT_DROPOUT,
    RoundSpec,
    ScriptedGradientSource,
    GradientSource,
    make_direction,
)


@dataclass(frozen=True)
class RoundRecord:
    round: int
    event: str
    action: str
    used_exp: Optional[int]
    next_exp: Optional[int]
    scale: Optional[float]
    gmax: Optional[float]
    zero: bool
    tiny: bool
    reason: str
    membership_ok: bool
    missing_ranks: tuple[int, ...]
    barrier_count: int

    def decision_tuple(self) -> tuple[Any, ...]:
        """Topology-invariant decision signature (identity of absent ranks
        is intentionally excluded: it depends on ``round % world_size``)."""
        return (
            self.round, self.event, self.action, self.used_exp, self.next_exp,
            self.scale, self.gmax, self.zero, self.tiny,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "event": self.event,
            "action": self.action,
            "used_exp": self.used_exp,
            "next_exp": self.next_exp,
            "scale": self.scale,
            "gmax": self.gmax,
            "zero": self.zero,
            "tiny": self.tiny,
            "reason": self.reason,
            "membership_ok": self.membership_ok,
            "missing_ranks": list(self.missing_ranks),
            "barrier_count": self.barrier_count,
        }


@dataclass
class RunResult:
    world_size: int
    dimension: int
    policy: str
    trace: list[RoundRecord]
    snapshots: list[dict[str, Any]]
    final_params: list[float]
    metrics: dict[str, Any]
    controller: ScaleController
    optimizer: SGD
    kernel: ScaledLowPrecisionKernel
    mesh: DeterministicMesh
    lockstep_violations: list[int] = field(default_factory=list)

    def decision_signature(self) -> list[tuple[Any, ...]]:
        return [record.decision_tuple() for record in self.trace]

    def snapshot_signature(self) -> list[dict[str, Any]]:
        """Canonical snapshot projection excluding topology-dependent fields."""
        return [
            {
                "round": snap["round"],
                "action": snap["action"],
                "controller": snap["controller"],
                "optimizer": snap["optimizer"],
                "kernel": snap["kernel"],
            }
            for snap in self.snapshots
        ]

    def skip_positions(self) -> list[int]:
        return [r.round for r in self.trace if r.action != ACTION_COMMIT]

    def action_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.trace:
            counts[record.action] = counts.get(record.action, 0) + 1
        return counts

    def event_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.trace:
            counts[record.event] = counts.get(record.event, 0) + 1
        return counts


class DistributedStressRunner:
    def __init__(
        self,
        schedule: Sequence[RoundSpec],
        dimension: int,
        world_size: int = 4,
        policy: str = "adaptive",
        lr: float = 0.01,
        momentum: float = 0.9,
        kernel_mode: str = "exact",
        compensate: bool = False,
        controller_config: ControllerConfig | None = None,
        record_snapshots: bool = True,
        gradient_source: GradientSource | None = None,
        direction: Sequence[float] | None = None,
        stop_after_commits: int | None = None,
    ) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.schedule = list(schedule)
        self.dimension = int(dimension)
        self.world_size = int(world_size)
        self.policy = policy
        self.record_snapshots = record_snapshots
        self.stop_after_commits = stop_after_commits
        self.direction = list(direction) if direction is not None else make_direction(self.dimension)
        self.source = gradient_source or ScriptedGradientSource(
            self.schedule, self.dimension, self.direction,
        )
        dropout_rounds = [spec.index for spec in self.schedule if spec.event == EVENT_DROPOUT]
        self.mesh = DeterministicMesh(self.world_size, drop_rounds=dropout_rounds)
        config = controller_config or ControllerConfig()
        # One controller replica per node; all are driven by the same reduced
        # statistic and must stay in lockstep.
        self.controllers: list[ScaleController] = [
            build_controller(policy, config) for _ in range(self.world_size)
        ]
        self.controller = self.controllers[0]
        self.optimizer = SGD([0.0] * self.dimension, lr=lr, momentum=momentum)
        self.kernel = ScaledLowPrecisionKernel(mode=kernel_mode, compensate=compensate)
        self.kernel.reset(self.dimension)
        self.trace: list[RoundRecord] = []
        self.snapshots: list[dict[str, Any]] = []
        self.lockstep_violations: list[int] = []

    def _shard_payloads(self, global_gradient: Sequence[float]) -> list[list[float]]:
        """Split the canonical tensor into N disjoint coordinate shards.

        Each rank contributes a full-length vector holding only its block;
        the all-reduce sum reconstructs the global vector exactly.  This is
        the reference-mesh analogue of a sharded/reduce-scatter gradient
        layout and keeps the reduction bit-identical across world sizes.
        """
        n = self.world_size
        d = self.dimension
        block = (d + n - 1) // n
        payloads: list[list[float]] = []
        for rank in range(n):
            payload = [0.0] * d
            start = rank * block
            end = min(d, start + block)
            if start < d:
                payload[start:end] = list(global_gradient[start:end])
            payloads.append(payload)
        return payloads

    def _take_snapshot(self, round_index: int, action: str) -> dict[str, Any]:
        return {
            "version": 1,
            "round": round_index,
            "action": action,
            "world_size": self.world_size,
            "policy": self.policy,
            "dimension": self.dimension,
            "controller": self.controller.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "kernel": self.kernel.state_dict(),
            "barrier_count": self.mesh.barrier_count,
            "reduce_count": self.mesh.reduce_count,
        }

    def _check_lockstep(self, verdicts: Sequence[Any], round_index: int) -> None:
        reference = self.controllers[0].state_dict()
        for rank, controller in enumerate(self.controllers[1:], start=1):
            if controller.state_dict() != reference or verdicts[rank] != verdicts[0]:
                self.lockstep_violations.append(round_index)

    def run(self, rounds: int | None = None) -> RunResult:
        total = len(self.schedule) if rounds is None else min(rounds, len(self.schedule))
        commits = 0
        for t in range(total):
            spec = self.schedule[t]
            membership = self.mesh.barrier(t)
            if not membership.ok:
                record = RoundRecord(
                    round=t, event=spec.event, action=ACTION_SKIP_DROPOUT,
                    used_exp=self.controller.exp, next_exp=self.controller.exp,
                    scale=self.controller.scale, gmax=None, zero=False, tiny=False,
                    reason=(f"membership barrier failed; missing ranks "
                            f"{membership.missing_ranks}"),
                    membership_ok=False, missing_ranks=membership.missing_ranks,
                    barrier_count=membership.barrier_count,
                )
                self.trace.append(record)
                if self.record_snapshots:
                    self.snapshots.append(self._take_snapshot(t, ACTION_SKIP_DROPOUT))
                continue

            gradient = self.source(t)
            if gradient is None:
                # Defensive: source reported no gradient despite barrier OK.
                record = RoundRecord(
                    round=t, event=spec.event, action=ACTION_SKIP_DROPOUT,
                    used_exp=self.controller.exp, next_exp=self.controller.exp,
                    scale=self.controller.scale, gmax=None, zero=False, tiny=False,
                    reason="gradient source unavailable",
                    membership_ok=membership.ok, missing_ranks=membership.missing_ranks,
                    barrier_count=membership.barrier_count,
                )
                self.trace.append(record)
                if self.record_snapshots:
                    self.snapshots.append(self._take_snapshot(t, ACTION_SKIP_DROPOUT))
                continue

            rank_payloads = self._shard_payloads(gradient)
            global_gradient = self.mesh.allreduce_sum_vector(rank_payloads)
            finite = all_finite(global_gradient)
            gmax = vector_max_abs(global_gradient)

            verdicts = [
                controller.observe(gmax, finite=finite, round_index=t)
                for controller in self.controllers
            ]
            self._check_lockstep(verdicts, t)
            verdict = verdicts[0]

            if verdict.action == ACTION_SKIP_OVERFLOW:
                if self.kernel.mode == "fp16":
                    # The scaled low-precision kernel ran this round too; its
                    # non-finite result is discarded with the skipped update.
                    self.kernel.cast_round(global_gradient, verdict.used_exp)
                record = RoundRecord(
                    round=t, event=spec.event, action=ACTION_SKIP_OVERFLOW,
                    used_exp=verdict.used_exp, next_exp=verdict.next_exp,
                    scale=verdict.scale, gmax=verdict.gmax, zero=verdict.zero,
                    tiny=verdict.tiny, reason=verdict.reason,
                    membership_ok=True, missing_ranks=(),
                    barrier_count=membership.barrier_count,
                )
                self.trace.append(record)
                if self.record_snapshots:
                    self.snapshots.append(self._take_snapshot(t, ACTION_SKIP_OVERFLOW))
                continue

            applied = self.kernel.apply(global_gradient, verdict.used_exp)
            self.optimizer.step(applied)
            commits += 1
            record = RoundRecord(
                round=t, event=spec.event, action=ACTION_COMMIT,
                used_exp=verdict.used_exp, next_exp=verdict.next_exp,
                scale=verdict.scale, gmax=verdict.gmax, zero=verdict.zero,
                tiny=verdict.tiny, reason=verdict.reason,
                membership_ok=True, missing_ranks=(),
                barrier_count=membership.barrier_count,
            )
            self.trace.append(record)
            if self.record_snapshots:
                self.snapshots.append(self._take_snapshot(t, ACTION_COMMIT))

            if self.stop_after_commits is not None and commits >= self.stop_after_commits:
                break

        metrics = {
            "rounds": len(self.trace),
            "commits": sum(1 for r in self.trace if r.action == ACTION_COMMIT),
            "overflow_skips": sum(1 for r in self.trace if r.action == ACTION_SKIP_OVERFLOW),
            "dropout_skips": sum(1 for r in self.trace if r.action == ACTION_SKIP_DROPOUT),
            "sync_barriers": self.mesh.barrier_count,
            "collective_reductions": self.mesh.reduce_count,
            "lockstep_violations": len(self.lockstep_violations),
            "final_exp": self.controller.exp,
            "final_scale": self.controller.scale,
            "param_max_abs": max(abs(p) for p in self.optimizer.params) if self.optimizer.params else 0.0,
            "kernel_casts": self.kernel.cast_count,
        }
        return RunResult(
            world_size=self.world_size,
            dimension=self.dimension,
            policy=self.policy,
            trace=self.trace,
            snapshots=self.snapshots,
            final_params=list(self.optimizer.params),
            metrics=metrics,
            controller=self.controller,
            optimizer=self.optimizer,
            kernel=self.kernel,
            mesh=self.mesh,
            lockstep_violations=list(self.lockstep_violations),
        )


def run_topologies(
    schedule: Sequence[RoundSpec],
    dimension: int,
    world_sizes: Sequence[int] = (2, 4, 8),
    **runner_kwargs: Any,
) -> dict[int, RunResult]:
    """Replay the same script under several node counts."""
    results: dict[int, RunResult] = {}
    for world_size in world_sizes:
        runner = DistributedStressRunner(
            schedule, dimension, world_size=world_size, **runner_kwargs,
        )
        results[world_size] = runner.run()
    return results


def compare_topologies(results: Mapping[int, RunResult]) -> dict[str, Any]:
    """Compare decision traces and optimizer snapshots across topologies."""
    sizes = sorted(results)
    reference_size = sizes[0]
    reference = results[reference_size]
    trace_ref = reference.decision_signature()
    snapshot_ref = reference.snapshot_signature()
    per_size: dict[str, Any] = {}
    traces_equal = True
    snapshots_equal = True
    mismatches: list[dict[str, Any]] = []
    for size in sizes[1:]:
        result = results[size]
        trace_sig = result.decision_signature()
        snap_sig = result.snapshot_signature()
        trace_match = trace_sig == trace_ref
        snap_match = snap_sig == snapshot_ref
        traces_equal &= trace_match
        snapshots_equal &= snap_match
        if not trace_match:
            for index, (left, right) in enumerate(zip(trace_ref, trace_sig)):
                if left != right:
                    mismatches.append({"kind": "trace", "nodes": [reference_size, size],
                                       "round_index": index, "left": list(left), "right": list(right)})
                    break
        if not snap_match:
            for index, (left, right) in enumerate(zip(snapshot_ref, snap_sig)):
                if left != right:
                    mismatches.append({"kind": "snapshot", "nodes": [reference_size, size],
                                        "snapshot_index": index,
                                        "left": _diff_summary(left, right)})
                    break
        per_size[str(size)] = {
            "trace_records": len(trace_sig),
            "snapshots": len(snap_sig),
            "trace_matches_reference": trace_match,
            "snapshot_matches_reference": snap_match,
            "metrics": result.metrics,
        }
    return {
        "reference_world_size": reference_size,
        "world_sizes": sizes,
        "traces_identical": traces_equal,
        "snapshots_identical": snapshots_equal,
        "all_identical": traces_equal and snapshots_equal and not mismatches,
        "mismatches": mismatches,
        "per_world_size": per_size,
        "reference_metrics": reference.metrics,
    }


def _diff_summary(left: Any, right: Any, depth: int = 0) -> dict[str, Any]:
    if depth > 4:
        return {"type": type(left).__name__}
    if isinstance(left, dict) and isinstance(right, dict):
        keys = sorted(set(left) | set(right))
        diffs = {}
        for key in keys:
            if key not in left or key not in right:
                diffs[key] = "missing"
            elif left[key] != right[key]:
                diffs[key] = _diff_summary(left[key], right[key], depth + 1)
        return diffs or {"equal": True}
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return {"length_left": len(left), "length_right": len(right)}
        for index, (a, b) in enumerate(zip(left, right)):
            if a != b:
                return {"first_diff_index": index,
                        "left": a if not isinstance(a, (list, dict)) else f"<{type(a).__name__}>",
                        "right": b if not isinstance(b, (list, dict)) else f"<{type(b).__name__}>"}
        return {"equal": True}
    return {"left": left, "right": right}
