"""Interrupt / resume: checkpoints mid-window and at step boundaries."""

from __future__ import annotations

import torch

from common import (
    gen_micro_batch, make_model, make_optimizer, make_trainer, sum_cross_entropy,
)
from mptrainer import load_checkpoint, save_checkpoint


def build_windows(seed=21):
    gen = torch.Generator().manual_seed(seed)
    spec = [[[16] * 6, [9, 30, 2], [12] * 8, [24] * 4],
            [[16] * 6, [7, 18], [12] * 8, [24] * 4],
            [[16] * 6, [9, 30, 2], [12] * 8]]
    return [
        [gen_micro_batch(gen, lengths) for lengths in window]
        for window in spec
    ]


def flat_micro_batches(windows):
    return [mb for window in windows for mb in window]


def train_some(trainer, batches):
    for x, y in batches:
        trainer.micro_batch(lambda: sum_cross_entropy(trainer.model(x), y))


def run_uninterrupted(batches, dropout=0.0):
    torch.manual_seed(999)  # global RNG stream (dropout etc.)
    model = make_model(seed=0, dropout=dropout)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=4)
    train_some(trainer, batches)
    trainer.flush()
    return trainer


def run_interrupted(batches, split, tmp_path, dropout=0.0):
    torch.manual_seed(999)
    model = make_model(seed=0, dropout=dropout)
    trainer = make_trainer(model, make_optimizer(model), accum_steps=4)
    train_some(trainer, batches[:split])
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(trainer, ckpt, extra={"done": split})

    # Fresh process-like state: new model/optimizer/trainer, scrambled RNG.
    torch.manual_seed(31337)
    model2 = make_model(seed=1, dropout=dropout)
    trainer2 = make_trainer(model2, make_optimizer(model2), accum_steps=4)
    extra = load_checkpoint(trainer2, ckpt)
    assert extra["done"] == split
    train_some(trainer2, batches[split:])
    trainer2.flush()
    return trainer2


def assert_identical(t_ref, t_new):
    for (n1, p1), (n2, p2) in zip(t_ref.model.named_parameters(),
                                  t_new.model.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2, p1, rtol=0, atol=0)
    st_ref = t_ref.optimizer.state_dict()["state"]
    st_new = t_new.optimizer.state_dict()["state"]
    for key in st_ref:
        for field, ref_val in st_ref[key].items():
            new_val = st_new[key][field]
            if isinstance(ref_val, torch.Tensor):
                torch.testing.assert_close(new_val, ref_val, rtol=0, atol=0)
            else:
                assert new_val == ref_val
    assert t_ref.metrics == t_new.metrics


def test_resume_at_step_boundary(tmp_path):
    batches = flat_micro_batches(build_windows())
    split = 8  # two full windows of 4
    t_ref = run_uninterrupted(batches)
    t_new = run_interrupted(batches, split, tmp_path)
    assert_identical(t_ref, t_new)


def test_resume_mid_window(tmp_path):
    """Interrupt with 3 micro-batches accumulated but not yet stepped."""
    batches = flat_micro_batches(build_windows())
    split = 4 + 3
    t_ref = run_uninterrupted(batches)
    t_new = run_interrupted(batches, split, tmp_path)
    assert_identical(t_ref, t_new)


def test_resume_restores_rng_for_dropout(tmp_path):
    """Dropout draws after resume must continue the original RNG stream."""
    batches = flat_micro_batches(build_windows())
    split = 6
    t_ref = run_uninterrupted(batches, dropout=0.5)
    t_new = run_interrupted(batches, split, tmp_path, dropout=0.5)
    assert_identical(t_ref, t_new)


def test_checkpoint_counters(tmp_path):
    batches = flat_micro_batches(build_windows())
    t_ref = run_uninterrupted(batches)
    t_new = run_interrupted(batches, 5, tmp_path)
    assert t_new.total_optimizer_steps == t_ref.total_optimizer_steps
    assert t_new.total_micro_batches == t_ref.total_micro_batches
    assert t_new.empty_micro_batches == 0
