"""Extreme-value robustness: huge logits, tiny gradients, non-finite input."""

from __future__ import annotations

import pytest
import torch

from common import (
    assert_state_close, gen_micro_batch, make_model, make_optimizer,
    make_trainer, run_training, sum_cross_entropy,
)
from mptrainer import NonFiniteLossError


def build_windows(gen, spec, **kw):
    return [
        [gen_micro_batch(gen, lengths, **kw) for lengths in window]
        for window in spec
    ]


def test_huge_logits_stay_finite():
    """Logits of magnitude ~1e4 overflow a naive fp16 softmax; the FP32
    loss must keep loss and gradients finite and the step must happen."""
    gen = torch.Generator().manual_seed(11)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4]
    windows = build_windows(gen, spec, x_scale=1e2)  # logits ~ 1e3-1e4
    t_single, losses_single = run_training("single", windows)
    t_accum, losses_accum = run_training("accum", windows)
    assert all(ls is not None and ls == ls and abs(ls) < float("inf")
               for ls in losses_accum)
    assert t_accum.skipped_steps == 0
    assert t_accum.total_optimizer_steps == 2
    for p in t_accum.model.parameters():
        assert torch.isfinite(p).all()
    assert_state_close(t_single, t_accum)


def test_sum_cross_entropy_extreme_logits():
    torch.manual_seed(12)
    logits = (torch.randn(4, 10, 64) * 1e4).half().requires_grad_()
    targets = torch.randint(0, 64, (4, 10))
    loss_sum, count = sum_cross_entropy(logits, targets)
    assert count == 40
    assert torch.isfinite(loss_sum)
    loss_sum.backward()
    assert torch.isfinite(logits.grad).all()


def test_tiny_gradients():
    """Near-perfect predictions -> tiny loss/grads; no NaN, no skip, and
    single-step vs accumulated updates stay consistent."""
    gen = torch.Generator().manual_seed(13)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4]
    windows = build_windows(gen, spec)
    # Replace targets with the model's own argmax -> almost-zero loss.
    probe = make_model(seed=0)
    with torch.no_grad():
        for window in windows:
            for i, (x, y) in enumerate(window):
                am = probe(x).argmax(-1)
                y = torch.where(y != -100, am, y)
                window[i] = (x, y)
    t_single, losses_single = run_training("single", windows)
    t_accum, losses_accum = run_training("accum", windows)
    assert all(ls is not None and torch.isfinite(torch.tensor(ls))
               for ls in losses_accum)
    assert t_accum.skipped_steps == 0
    assert_state_close(t_single, t_accum)


def test_nonfinite_loss_raises_in_strict_mode():
    model = make_model(seed=0)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=1)
    bad = torch.tensor(float("nan"), requires_grad=True)
    with pytest.raises(NonFiniteLossError):
        trainer.accumulate(bad, 4)
    assert trainer.skipped_steps == 1


def test_nonfinite_loss_logged_and_counted_when_relaxed():
    model = make_model(seed=0)
    trainer = make_trainer(
        model, make_optimizer(model), accum_steps=1, strict=False,
    )
    before = [p.clone() for p in model.parameters()]
    bad = torch.tensor(float("inf"), requires_grad=True)
    trainer.accumulate(bad, 4)  # must not raise, must not update
    assert trainer.skipped_steps == 1
    for p, ref in zip(model.parameters(), before):
        assert torch.equal(p, ref)


def test_empty_loss_helper_contract():
    logits = torch.zeros(0, 5, 64)
    targets = torch.zeros(0, 5, dtype=torch.long)
    loss_sum, count = sum_cross_entropy(logits, targets)
    assert count == 0 and float(loss_sum) == 0.0
    masked = torch.full((3, 7), -100, dtype=torch.long)
    loss_sum, count = sum_cross_entropy(torch.randn(3, 7, 64), masked)
    assert count == 0 and float(loss_sum) == 0.0
