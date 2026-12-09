"""Core mixed-precision trainer.

Design invariants
-----------------
* Model parameters, gradients and optimizer state are always FP32
  (autocast only casts activations inside the forward pass).
* Losses are accumulated as *sums* together with an item count; the
  gradient is normalised by the window's total count at step time, so a
  full batch and N micro-batches (including a truncated final window and
  wildly variable sample lengths) produce the same update.
* Nothing is ever skipped silently: empty micro-batches/windows are
  logged and counted, non-finite losses or gradients raise in strict
  mode (default) and are always recorded in ``stats``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from .errors import EmptyWindowError, NonFiniteLossError

logger = logging.getLogger("mptrainer")

CountLike = Union[int, torch.Tensor]


def _make_scaler(
    device_type: str,
    enabled: bool,
    init_scale: float,
    growth_factor: float,
    backoff_factor: float,
    growth_interval: int,
):
    kwargs = dict(
        init_scale=init_scale,
        growth_factor=growth_factor,
        backoff_factor=backoff_factor,
        growth_interval=growth_interval,
        enabled=enabled,
    )
    try:
        return torch.amp.GradScaler(device_type, **kwargs)
    except (AttributeError, TypeError):  # very old torch
        if device_type == "cuda":
            return torch.cuda.amp.GradScaler(**kwargs)
        kwargs["enabled"] = False
        return torch.cuda.amp.GradScaler(**kwargs)


class MixedPrecisionTrainer:
    """Mixed-precision training with gradient accumulation and resume.

    Args:
        model: the ``nn.Module`` (parameters stay in FP32).
        optimizer: optimizer over ``model``'s parameters.
        accum_steps: micro-batches per optimizer step.
        device_type: ``"cuda"`` / ``"cpu"``; inferred from the model.
        autocast_dtype: autocast compute dtype (fp16 on CUDA, bf16 on CPU).
        autocast_enabled: disable to run a pure-FP32 pipeline (debugging).
        scaler_enabled: gradient scaling; defaults to on for fp16 autocast.
        init_scale: initial loss scale. 256 keeps fp16 gradients of
            softmax-cross-entropy in range for both huge logits
            (|grad| <= scale per logit) and tiny gradients.
        max_grad_norm: optional gradient clipping (applied to the
            normalised FP32 gradients, after unscale).
        strict: raise :class:`NonFiniteLossError` on NaN/Inf instead of
            merely logging and skipping the update.
        check_loss_finite: verify every micro-batch loss is finite before
            backward (one device sync per micro-batch).  Disable only for
            latency-critical steady-state throughput on trusted data.
        allow_empty_window: if False, a window in which *every*
            micro-batch was empty raises :class:`EmptyWindowError`;
            otherwise it is logged, counted and stepped over without an
            update (deterministic no-op).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        accum_steps: int = 1,
        device_type: Optional[str] = None,
        autocast_dtype: Optional[torch.dtype] = None,
        autocast_enabled: bool = True,
        scaler_enabled: Optional[bool] = None,
        init_scale: float = 256.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        max_grad_norm: Optional[float] = None,
        strict: bool = True,
        allow_empty_window: bool = True,
        check_loss_finite: bool = True,
    ) -> None:
        if accum_steps < 1:
            raise ValueError("accum_steps must be >= 1")
        self.model = model
        self.optimizer = optimizer
        self.accum_steps = int(accum_steps)
        self.strict = bool(strict)
        self.allow_empty_window = bool(allow_empty_window)
        self.max_grad_norm = max_grad_norm
        self.check_loss_finite = bool(check_loss_finite)

        if device_type is None:
            try:
                device_type = next(model.parameters()).device.type
            except StopIteration:
                device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_type = device_type

        if autocast_dtype is None:
            autocast_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16
        self.autocast_dtype = autocast_dtype
        self.autocast_enabled = bool(autocast_enabled)

        if scaler_enabled is None:
            scaler_enabled = (
                self.autocast_enabled and autocast_dtype == torch.float16
            )
        self._scaler = _make_scaler(
            device_type, bool(scaler_enabled), init_scale,
            growth_factor, backoff_factor, growth_interval,
        )

        # Flat, de-duplicated parameter list (covers all optimizer groups).
        self._params: List[torch.nn.Parameter] = []
        seen = set()
        for group in optimizer.param_groups:
            for p in group["params"]:
                if id(p) not in seen:
                    seen.add(id(p))
                    self._params.append(p)

        self._reset_window()

        # Counters (checkpointed).
        self.total_optimizer_steps = 0
        self.total_micro_batches = 0
        self.empty_micro_batches = 0
        self.empty_windows = 0
        self.skipped_steps = 0

        self._last_step_loss: Optional[float] = None
        self._last_grad_norm: Optional[float] = None

    # ------------------------------------------------------------------
    # context / forward helpers
    # ------------------------------------------------------------------
    def autocast(self):
        """Context manager for the autocast forward pass."""
        return torch.autocast(
            device_type=self.device_type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_enabled,
        )

    def micro_batch(self, forward_loss_fn: Callable[[], Tuple[torch.Tensor, CountLike]]) -> bool:
        """Run ``forward_loss_fn`` under autocast and accumulate the result.

        ``forward_loss_fn`` must return ``(loss_sum, count)`` (see
        :mod:`mptrainer.losses`).  Returns True if this micro-batch
        completed a window and an optimizer step was performed.
        """
        with self.autocast():
            loss_sum, count = forward_loss_fn()
        return self.accumulate(loss_sum, count)

    # ------------------------------------------------------------------
    # accumulation
    # ------------------------------------------------------------------
    def _reset_window(self) -> None:
        self._micro_in_window = 0
        self._window_count = 0
        self._window_loss_sum: Optional[torch.Tensor] = None

    def accumulate(self, loss_sum: torch.Tensor, num_items: CountLike) -> bool:
        """Accumulate one micro-batch; auto-step when the window is full.

        Args:
            loss_sum: scalar sum-reduced loss (FP32 recommended).
            num_items: number of samples/tokens contributing to
                ``loss_sum``; ``0`` marks an empty micro-batch.

        Returns:
            True if an optimizer step was performed.
        """
        count = int(num_items) if not isinstance(num_items, torch.Tensor) else int(num_items.item())
        if count < 0:
            raise ValueError("num_items must be >= 0")

        if count == 0:
            self.empty_micro_batches += 1
            logger.warning(
                "empty micro-batch (#%d in window): contributes zero loss "
                "and zero gradient", self._micro_in_window + 1,
            )
        else:
            detached = loss_sum.detach()
            if self.check_loss_finite and not torch.isfinite(detached).all().item():
                self.total_micro_batches += 1
                self._handle_nonfinite(
                    f"non-finite loss ({detached.item()}) in micro-batch "
                    f"{self.total_micro_batches}"
                )
                return False  # window aborted by _handle_nonfinite
            self._scaler.scale(loss_sum).backward()
            self._window_count += count
            term = detached.to(torch.float64)
            if self._window_loss_sum is None:
                self._window_loss_sum = term
            else:
                self._window_loss_sum = self._window_loss_sum.to(term.device) + term

        self._micro_in_window += 1
        self.total_micro_batches += 1
        if self._micro_in_window == self.accum_steps:
            self.optimizer_step()
            return True
        return False

    # ------------------------------------------------------------------
    # optimizer step
    # ------------------------------------------------------------------
    def _handle_nonfinite(self, message: str) -> None:
        self.skipped_steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        self._reset_window()
        if self.strict:
            raise NonFiniteLossError(message)
        logger.error("%s -- update skipped (strict=False)", message)

    def _grads_finite(self) -> bool:
        for p in self._params:
            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                return False
        return True

    @torch.no_grad()
    def optimizer_step(self) -> bool:
        """Normalise accumulated gradients and update the parameters."""
        if self._micro_in_window == 0:
            raise EmptyWindowError(
                "optimizer_step() called with no accumulated micro-batches"
            )

        if self._window_count == 0:
            message = (
                f"accumulation window of {self._micro_in_window} "
                "micro-batch(es) contained no items"
            )
            self._reset_window()
            self.optimizer.zero_grad(set_to_none=True)
            if not self.allow_empty_window:
                raise EmptyWindowError(message)
            self.empty_windows += 1
            logger.warning("%s: stepping over without an update", message)
            return False

        scale_before = self._scaler.get_scale()
        self._scaler.unscale_(self.optimizer)

        inv_count = 1.0 / self._window_count
        for p in self._params:
            if p.grad is not None:
                p.grad.mul_(inv_count)

        self._last_grad_norm = None
        if self.max_grad_norm is not None:
            norm = torch.nn.utils.clip_grad_norm_(self._params, self.max_grad_norm)
            self._last_grad_norm = float(norm)

        if not self._scaler.is_enabled() and not self._grads_finite():
            self._handle_nonfinite("non-finite gradient detected")
            return False

        self._scaler.step(self.optimizer)
        self._scaler.update()
        scale_after = self._scaler.get_scale()

        if scale_after < scale_before:
            # GradScaler found Inf/NaN and skipped the update.
            self._handle_nonfinite(
                "GradScaler detected Inf/NaN gradients "
                f"(scale {scale_before} -> {scale_after})"
            )
            return False

        self.optimizer.zero_grad(set_to_none=True)
        self.total_optimizer_steps += 1
        if self._window_loss_sum is not None:
            self._last_step_loss = float(self._window_loss_sum) / self._window_count
        self._reset_window()
        return True

    def flush(self) -> bool:
        """Step on a partially filled window (truncated end of epoch)."""
        if self._micro_in_window > 0:
            return self.optimizer_step()
        return False

    # ------------------------------------------------------------------
    # metrics
    # ------------------------------------------------------------------
    @property
    def metrics(self) -> Dict[str, Any]:
        return {
            "optimizer_steps": self.total_optimizer_steps,
            "micro_batches": self.total_micro_batches,
            "empty_micro_batches": self.empty_micro_batches,
            "empty_windows": self.empty_windows,
            "skipped_steps": self.skipped_steps,
            "loss_scale": self._scaler.get_scale(),
            "last_step_loss": self._last_step_loss,
            "last_grad_norm": self._last_grad_norm,
        }

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        partial_grads = None
        if self._micro_in_window > 0:
            partial_grads = [
                p.grad.detach().clone() if p.grad is not None else None
                for p in self._params
            ]
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self._scaler.state_dict(),
            "accum_steps": self.accum_steps,
            "micro_in_window": self._micro_in_window,
            "window_count": self._window_count,
            "window_loss_sum": (
                self._window_loss_sum.detach().cpu()
                if self._window_loss_sum is not None
                else None
            ),
            "partial_grads": partial_grads,
            "total_optimizer_steps": self.total_optimizer_steps,
            "total_micro_batches": self.total_micro_batches,
            "empty_micro_batches": self.empty_micro_batches,
            "empty_windows": self.empty_windows,
            "skipped_steps": self.skipped_steps,
            "last_step_loss": self._last_step_loss,
            "last_grad_norm": self._last_grad_norm,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._scaler.load_state_dict(state["scaler"])
        if state["accum_steps"] != self.accum_steps:
            logger.warning(
                "checkpoint accum_steps=%d differs from trainer accum_steps=%d",
                state["accum_steps"], self.accum_steps,
            )
        self._micro_in_window = state["micro_in_window"]
        self._window_count = state["window_count"]
        saved_loss_sum = state.get("window_loss_sum")
        self._window_loss_sum = (
            saved_loss_sum.to(torch.float64) if saved_loss_sum is not None else None
        )
        partial_grads = state.get("partial_grads")
        if partial_grads is not None:
            for p, g in zip(self._params, partial_grads):
                if g is not None:
                    p.grad = g.detach().clone().to(p.device)
        self.total_optimizer_steps = state["total_optimizer_steps"]
        self.total_micro_batches = state["total_micro_batches"]
        self.empty_micro_batches = state["empty_micro_batches"]
        self.empty_windows = state["empty_windows"]
        self.skipped_steps = state["skipped_steps"]
        self._last_step_loss = state["last_step_loss"]
        self._last_grad_norm = state["last_grad_norm"]
