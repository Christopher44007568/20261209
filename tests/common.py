"""Shared helpers for the mptrainer test-suite."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch

from mptrainer import MixedPrecisionTrainer, sum_cross_entropy

IGNORE = -100


def make_model(seed: int = 0, d_in: int = 32, d_hidden: int = 64,
               vocab: int = 64, dropout: float = 0.0,
               device: str = "cpu") -> torch.nn.Module:
    torch.manual_seed(seed)
    layers: List[torch.nn.Module] = [
        torch.nn.Linear(d_in, d_hidden), torch.nn.GELU(),
        torch.nn.Linear(d_hidden, d_hidden), torch.nn.GELU(),
    ]
    if dropout > 0:
        layers.append(torch.nn.Dropout(dropout))
    layers.append(torch.nn.Linear(d_hidden, vocab))
    model = torch.nn.Sequential(*layers)
    return model.to(device).train()


def make_optimizer(model: torch.nn.Module, lr: float = 1e-3) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.99),
    )


def gen_micro_batch(
    gen: torch.Generator,
    lengths: Sequence[int],
    d_in: int = 32,
    vocab: int = 64,
    x_scale: float = 1.0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """A micro-batch of padded token-classification samples."""
    if len(lengths) == 0:
        return (
            torch.zeros(0, 1, d_in, device=device),
            torch.zeros(0, 1, dtype=torch.long, device=device),
        )
    max_len = max(max(lengths), 1)
    x = torch.randn(len(lengths), max_len, d_in, generator=gen) * x_scale
    y = torch.randint(0, vocab, (len(lengths), max_len), generator=gen)
    for i, length in enumerate(lengths):
        if length < max_len:
            y[i, length:] = IGNORE
    return x.to(device), y.to(device)


def concat_window(
    micro_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge a window of micro-batches into one padded batch."""
    non_empty = [(x, y) for x, y in micro_batches if x.shape[0] > 0]
    if not non_empty:
        x0, y0 = micro_batches[0]
        return x0[:0], y0[:0]
    d_in = non_empty[0][0].shape[2]
    max_len = max(x.shape[1] for x, _ in non_empty)
    total = sum(x.shape[0] for x, _ in non_empty)
    device = non_empty[0][0].device
    x = torch.zeros(total, max_len, d_in, device=device)
    y = torch.full((total, max_len), IGNORE, dtype=torch.long, device=device)
    row = 0
    for xb, yb in non_empty:
        b, l = xb.shape[0], xb.shape[1]
        x[row:row + b, :l] = xb
        y[row:row + b, :l] = yb
        row += b
    return x, y


def make_trainer(model, optimizer, *, accum_steps, autocast=False,
                 autocast_dtype=torch.bfloat16, device_type="cpu", **kwargs):
    return MixedPrecisionTrainer(
        model, optimizer,
        accum_steps=accum_steps,
        device_type=device_type,
        autocast_enabled=autocast,
        autocast_dtype=autocast_dtype,
        **kwargs,
    )


def run_training(
    mode: str,
    windows: Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]],
    *,
    accum_steps: int = 4,
    seed: int = 0,
    dropout: float = 0.0,
    device: str = "cpu",
    **trainer_kwargs,
) -> Tuple[MixedPrecisionTrainer, List[Optional[float]]]:
    """Train over ``windows`` either one concatenated batch per window
    (``mode="single"``) or micro-batch by micro-batch (``mode="accum"``).

    Returns the trainer and the per-optimizer-step loss list.
    """
    assert mode in ("single", "accum")
    model = make_model(seed=seed, dropout=dropout, device=device)
    optimizer = make_optimizer(model)
    trainer = make_trainer(
        model, optimizer,
        accum_steps=accum_steps if mode == "accum" else 1,
        device_type=device,
        **trainer_kwargs,
    )
    losses: List[Optional[float]] = []
    for window in windows:
        batches = [concat_window(window)] if mode == "single" else list(window)
        for x, y in batches:
            trainer.micro_batch(lambda: sum_cross_entropy(model(x), y))
        if mode == "accum":
            trainer.flush()
        losses.append(trainer.metrics["last_step_loss"])
    return trainer, losses


def max_rel_diff(a: torch.Tensor, b: torch.Tensor, floor: float = 1e-12) -> float:
    return float((a - b).abs().div(b.abs().clamp_min(floor)).max())


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 deviation of ``a`` from reference ``b``."""
    a, b = a.detach(), b.detach()
    denom = b.norm().clamp_min(1e-20)
    return float((a - b).norm() / denom)


def assert_state_close(t_ref: MixedPrecisionTrainer,
                       t_new: MixedPrecisionTrainer,
                       rtol: float = 1e-5) -> None:
    """Params and optimizer moments must agree within rel (L2) ``rtol``."""
    p_ref = dict(t_ref.model.named_parameters())
    p_new = dict(t_new.model.named_parameters())
    assert p_ref.keys() == p_new.keys()
    for name in p_ref:
        err = _rel_err(p_new[name], p_ref[name])
        assert err <= rtol, f"param {name}: rel err {err:.3e} > {rtol}"

    st_ref = t_ref.optimizer.state_dict()["state"]
    st_new = t_new.optimizer.state_dict()["state"]
    assert st_ref.keys() == st_new.keys()
    for key in st_ref:
        for field, ref_val in st_ref[key].items():
            new_val = st_new[key][field]
            if isinstance(ref_val, torch.Tensor):
                err = _rel_err(new_val, ref_val)
                assert err <= rtol, f"opt state {field}: rel err {err:.3e} > {rtol}"
            else:
                assert new_val == ref_val, field
