"""API contract: explicit errors, counters, helper losses."""

from __future__ import annotations

import pytest
import torch

from common import make_model, make_optimizer, make_trainer
from mptrainer import EmptyWindowError, mse_sum


def test_step_without_micro_batches_raises():
    model = make_model(seed=0)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=4)
    with pytest.raises(EmptyWindowError):
        trainer.optimizer_step()
    assert trainer.flush() is False  # nothing pending: not an error


def test_empty_window_raises_when_disallowed():
    model = make_model(seed=0)
    trainer = make_trainer(
        model, make_optimizer(model), accum_steps=1,
        allow_empty_window=False,
    )
    zero = torch.zeros((), requires_grad=True)
    with pytest.raises(EmptyWindowError):
        trainer.accumulate(zero, 0)


def test_accumulate_auto_step_flags():
    model = make_model(seed=0)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=2)
    x = torch.randn(4, 32)
    y = torch.randint(0, 64, (4,))
    from mptrainer import sum_cross_entropy
    assert trainer.micro_batch(lambda: sum_cross_entropy(model(x), y)) is False
    assert trainer.micro_batch(lambda: sum_cross_entropy(model(x), y)) is True
    assert trainer.total_optimizer_steps == 1


def test_negative_count_rejected():
    model = make_model(seed=0)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=1)
    with pytest.raises(ValueError):
        trainer.accumulate(torch.zeros((), requires_grad=True), -1)


def test_mse_sum_helper():
    preds = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    targets = torch.zeros(2, 2)
    loss_sum, count = mse_sum(preds, targets)
    assert count == 4
    assert float(loss_sum) == pytest.approx(0.5 * (1 + 4 + 9 + 16))
    mask = torch.tensor([[1.0], [0.0]])
    loss_sum, count = mse_sum(preds, targets, mask=mask)
    assert count == 1
    assert float(loss_sum) == pytest.approx(0.5 * (1 + 4))
    loss_sum, count = mse_sum(preds[:0], targets[:0])
    assert count == 0 and float(loss_sum) == 0.0


def test_metrics_schema():
    model = make_model(seed=0)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=1)
    metrics = trainer.metrics
    for key in ("optimizer_steps", "micro_batches", "empty_micro_batches",
                "empty_windows", "skipped_steps", "loss_scale",
                "last_step_loss", "last_grad_norm"):
        assert key in metrics
