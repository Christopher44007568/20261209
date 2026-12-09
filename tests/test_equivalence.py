"""Single-step vs 4-way accumulation equivalence (the core acceptance)."""

from __future__ import annotations

import torch

import pytest

from common import (
    assert_state_close, gen_micro_batch, run_training,
)


def build_windows(gen, spec, **batch_kwargs):
    """spec: list of windows; each window a list of length-lists."""
    return [
        [gen_micro_batch(gen, lengths, **batch_kwargs) for lengths in window]
        for window in spec
    ]


def check_equivalence(windows, losses_rtol=1e-5, **trainer_kwargs):
    t_single, losses_single = run_training("single", windows, **trainer_kwargs)
    t_accum, losses_accum = run_training("accum", windows, **trainer_kwargs)

    assert len(losses_single) == len(losses_accum)
    for ls, la in zip(losses_single, losses_accum):
        if ls is None or la is None:
            assert ls is None and la is None  # both saw an empty window
            continue
        assert abs(ls - la) <= losses_rtol * max(abs(ls), 1e-12)

    assert_state_close(t_single, t_accum)
    assert t_single.total_optimizer_steps == t_accum.total_optimizer_steps
    return t_single, t_accum


def test_uniform_batches():
    gen = torch.Generator().manual_seed(1)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4, [[16] * 8] * 4]
    check_equivalence(build_windows(gen, spec))


def test_truncated_window():
    """Windows of 4, 4 and a truncated final window of 2 micro-batches."""
    gen = torch.Generator().manual_seed(2)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4, [[16] * 8] * 2]
    check_equivalence(build_windows(gen, spec))


def test_variable_lengths():
    """Sample lengths from 1 to 64: mean-of-means would diverge."""
    gen = torch.Generator().manual_seed(3)
    spec = [
        [[1, 47, 3, 32], [9], [25, 2, 18, 40, 7, 13], [31, 5]],
        [[64] * 3, [2, 2, 2, 2, 2], [17, 33], [8, 8, 8, 8, 8, 8]],
        [[11, 22], [44, 1, 5, 30], [28], [6, 19, 52, 3]],
    ]
    check_equivalence(build_windows(gen, spec))


def test_empty_micro_batches():
    """Empty micro-batches must contribute exactly nothing, never NaN."""
    gen = torch.Generator().manual_seed(4)
    spec = [
        [[16] * 6, [], [12] * 4, [20] * 3],
        [[8] * 8, [8] * 8, [], [8] * 4],
        [[10] * 5, [14] * 5],
    ]
    t_single, t_accum = check_equivalence(build_windows(gen, spec))
    assert t_accum.empty_micro_batches == 2
    assert t_accum.skipped_steps == 0
    for p in t_accum.model.parameters():
        assert torch.isfinite(p).all()


def test_empty_window_is_deterministic_noop():
    """A fully empty window: logged, counted, no update, no NaN."""
    gen = torch.Generator().manual_seed(5)
    spec = [
        [[16] * 8] * 4,
        [[], [], [], []],
        [[16] * 8] * 4,
    ]
    t_single, t_accum = check_equivalence(build_windows(gen, spec))
    assert t_accum.empty_windows == 1
    assert t_accum.skipped_steps == 0
    for p in t_accum.model.parameters():
        assert torch.isfinite(p).all()


def test_with_grad_clipping():
    gen = torch.Generator().manual_seed(6)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4, [[16] * 8] * 3]
    check_equivalence(build_windows(gen, spec), max_grad_norm=1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA autocast")
def test_equivalence_under_autocast_fp16():
    """Same equivalence through the fp16 autocast + GradScaler path."""
    gen = torch.Generator().manual_seed(7)
    spec = [[[16] * 8] * 4, [[16] * 8] * 4, [[16] * 8] * 2]
    windows = build_windows(gen, spec, device="cuda")
    t_single, _ = run_training("single", windows, autocast=True,
                               autocast_dtype=torch.float16, device="cuda")
    t_accum, _ = run_training("accum", windows, autocast=True,
                              autocast_dtype=torch.float16, device="cuda")
    assert_state_close(t_single, t_accum, rtol=1e-5)
    for p in t_accum.model.parameters():
        assert torch.isfinite(p).all()
