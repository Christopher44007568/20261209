"""High-level trainer for exact baseline and activation-recomputed steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import replace
from typing import Any, Callable, Optional

from .config import ModelConfig, TrainConfig
from .counters import RecomputeCounters, as_cancel_callable
from .data import batch_for_step
from .errors import CancellationRequested
from .memory import MemoryLedger
from .model import DeterministicMLP
from .optimizer import Adam
from .planning import SAVE_ALL, RecomputePlan, build_plan
from .memory import tensor_nbytes


@dataclass
class StepResult:
    step: int
    mode: str
    loss: float
    grad_norm: float
    counters: dict[str, Any]
    memory: dict[str, Any]
    plan: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode,
            "loss": self.loss,
            "grad_norm": self.grad_norm,
            "counters": self.counters,
            "memory": self.memory,
            "plan": self.plan,
        }


class RecomputeTrainer:
    """Runs deterministic MLP training with optional segment recomputation."""

    def __init__(
        self,
        config: Optional[TrainConfig] = None,
        *,
        model: Optional[DeterministicMLP] = None,
        optimizer: Optional[Adam] = None,
    ) -> None:
        if config is None:
            config = TrainConfig(model=ModelConfig())
        config.validate()
        self.config = config
        self.model = model or DeterministicMLP(config.model)
        if model is not None and model.config.as_dict() != config.model.as_dict():
            raise ValueError("provided model configuration does not match trainer config")
        self.grads = self.model.zero_gradients()
        self.optimizer = optimizer or Adam(config, self.model)
        self.step = 0
        self.history: list[dict[str, Any]] = []
        self.last_result: Optional[StepResult] = None
        self.active_counters: Optional[RecomputeCounters] = None
        self.totals = {
            "segment_replays_started": 0,
            "segment_replays_completed": 0,
            "layer_replays_completed": 0,
            "cancellation_requests": 0,
        }
        self.fixed_bytes = self._compute_fixed_bytes()

    def _compute_fixed_bytes(self) -> int:
        dtype = self.config.model.dtype_bytes
        shapes = self.model.parameter_shapes()
        total = sum(tensor_nbytes(shape, dtype) for shape in shapes)
        total += sum(tensor_nbytes(shape, dtype) for shape in shapes)
        total += sum(tensor_nbytes(shape, dtype) for shape in self.optimizer.state_shapes())
        return total

    def set_window(self, window: int) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self.config = replace(self.config, window=window)

    def set_mode(self, mode: str) -> None:
        self.config = replace(self.config, mode=mode)

    def plan_for(
        self,
        mode: Optional[str] = None,
        window: Optional[int] = None,
        save_budget: Optional[int] = None,
    ) -> RecomputePlan:
        return build_plan(
            mode or self.config.mode,
            self.model.layers_count,
            self.config.window if window is None else window,
            self.config.save_budget if save_budget is None else save_budget,
        )

    def zero_gradients(self) -> None:
        self.grads = self.model.zero_gradients()

    @staticmethod
    def _check_cancel(
        cancel: Optional[Callable[[], bool]],
        counters: RecomputeCounters,
        segment_index: Optional[int] = None,
        layer_index: Optional[int] = None,
    ) -> None:
        if cancel is not None and cancel():
            counters.mark_canceled(segment_index, layer_index)
            raise CancellationRequested(
                f"cancelled at segment={segment_index} layer={layer_index}",
                counters,
            )

    def train_step(
        self,
        cancel: Any = None,
        *,
        mode: Optional[str] = None,
        window: Optional[int] = None,
        save_budget: Optional[int] = None,
    ) -> StepResult:
        cancel_fn = as_cancel_callable(cancel)
        step_index = self.step
        plan = self.plan_for(mode, window, save_budget)
        counters = RecomputeCounters(step=step_index)
        counters.record_plan(plan, step_index)
        self.active_counters = counters
        ledger = MemoryLedger(self.config.model.dtype_bytes)
        ledger.add_fixed_bytes(self.fixed_bytes, "parameters-gradients-adam")
        ledger.begin_step()

        try:
            if plan.mode == SAVE_ALL:
                loss = self._run_baseline(plan, counters, ledger, cancel_fn, step_index)
            else:
                loss = self._run_recompute(plan, counters, ledger, cancel_fn, step_index)

            grad_norm = self.model.gradient_norm(self.grads)
            snapshot = ledger.end_step()
            self.optimizer.step(self.grads)
            self.zero_gradients()

            self.step = step_index + 1
            self.totals["segment_replays_started"] += counters.segment_replays_started
            self.totals["segment_replays_completed"] += counters.segment_replays_completed
            self.totals["layer_replays_completed"] += counters.layer_replays_completed
            self.totals["cancellation_requests"] += counters.cancellation_requests

            result = StepResult(
                step=step_index,
                mode=plan.mode,
                loss=loss,
                grad_norm=grad_norm,
                counters=counters.summary(),
                memory=snapshot.as_dict(),
                plan=plan.as_dict(),
            )
            self.last_result = result
            self.history.append(result.as_dict())
            return result
        except CancellationRequested as exc:
            if exc.counters is None:
                exc.counters = counters.summary()
            self.totals["cancellation_requests"] += counters.cancellation_requests
            raise
        finally:
            self.active_counters = None

    def _batch(self, step_index: int):
        return batch_for_step(self.config.model, step_index)

    def _run_baseline(
        self,
        plan: RecomputePlan,
        counters: RecomputeCounters,
        ledger: MemoryLedger,
        cancel: Optional[Callable[[], bool]],
        step_index: int,
    ) -> float:
        x, target = self._batch(step_index)
        input_alloc = ledger.allocate(self.config.model.batch_size, self.config.model.width, role="batch-input")
        target_alloc = ledger.allocate(self.config.model.batch_size, self.config.model.width, role="batch-target")
        self._check_cancel(cancel, counters)

        with ledger.phase_context("forward"):
            prediction, caches = self.model.forward_full(x, ledger)
        loss, grad_pred, grad_alloc = self.model.loss_and_output_gradient(prediction, target, ledger)
        target_alloc.release()
        self._check_cancel(cancel, counters)

        with ledger.phase_context("backward"):
            self.model.backward_caches(
                caches,
                grad_pred,
                grad_alloc,
                self.grads,
                ledger,
                cancel=cancel,
                segment_index=None,
                cancel_callback=lambda segment, layer: counters.mark_canceled(segment, layer),
            )
        input_alloc.release()
        return loss

    def _run_recompute(
        self,
        plan: RecomputePlan,
        counters: RecomputeCounters,
        ledger: MemoryLedger,
        cancel: Optional[Callable[[], bool]],
        step_index: int,
    ) -> float:
        batch_size = self.config.model.batch_size
        width = self.config.model.width
        x, target = self._batch(step_index)
        input_alloc = ledger.allocate(batch_size, width, role="batch-input")
        target_alloc = ledger.allocate(batch_size, width, role="batch-target")
        boundary_values: dict[int, Any] = {0: x}
        boundary_allocs: dict[int, Allocation] = {0: input_alloc}
        boundary_set = set(plan.boundaries)

        self._check_cancel(cancel, counters)
        with ledger.phase_context("forward"):
            current = x
            for layer_index in range(self.model.layers_count):
                cache, current = self.model.forward_layer(layer_index, current, ledger)
                boundary_index = layer_index + 1
                if boundary_index in boundary_set:
                    if cache.activation is not None:
                        boundary_values[boundary_index] = cache.activation
                        boundary_allocs[boundary_index] = cache.activation_alloc
                        cache.pre_activation_alloc.release()
                    else:
                        boundary_values[boundary_index] = cache.pre_activation
                        boundary_allocs[boundary_index] = cache.pre_activation_alloc
                else:
                    cache.release()

        loss, grad_pred, grad_alloc = self.model.loss_and_output_gradient(current, target, ledger)
        target_alloc.release()
        final_alloc = boundary_allocs.pop(plan.layers)
        boundary_values.pop(plan.layers, None)
        final_alloc.release()
        self._check_cancel(cancel, counters)

        gradient_output = grad_pred
        output_alloc: Optional[Allocation] = grad_alloc
        for ordinal in range(len(plan.segments) - 1, -1, -1):
            start, end = plan.segments[ordinal]
            self._check_cancel(cancel, counters, ordinal, None)
            boundary = boundary_values[start]
            segment_caches = []
            counters.start_segment(ordinal, start, end)
            try:
                with ledger.phase_context("recompute_forward"):
                    current = boundary
                    for layer_index in range(start, end):
                        self._check_cancel(cancel, counters, ordinal, layer_index)
                        cache, current = self.model.forward_layer(layer_index, current, ledger)
                        segment_caches.append(cache)
                        counters.complete_layer(layer_index)
                        self._check_cancel(cancel, counters, ordinal, layer_index)

                with ledger.phase_context("backward"):
                    gradient_input, input_alloc = self.model.backward_caches(
                        segment_caches,
                        gradient_output,
                        output_alloc,
                        self.grads,
                        ledger,
                        cancel=cancel,
                        segment_index=ordinal,
                        cancel_callback=lambda segment, layer: counters.mark_canceled(segment, layer),
                    )
                counters.complete_segment(ordinal, start, end)
                gradient_output = gradient_input
                output_alloc = input_alloc
            finally:
                for cache in segment_caches:
                    cache.release()
            self._check_cancel(cancel, counters, ordinal, None)

        for alloc in boundary_allocs.values():
            alloc.release()
        return loss

    def run(self, steps: int, cancel: Any = None) -> list[StepResult]:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        return [self.train_step(cancel=cancel) for _ in range(steps)]
