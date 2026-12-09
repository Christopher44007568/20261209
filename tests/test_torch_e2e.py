"""End-to-end: torch model + Adam state survives cross-worker restore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ckptool.torch_adapter import (
    flatten_state_dict,
    load_torch,
    save_torch,
    states_equal,
)


def build_and_train(seed: int = 0, steps: int = 5):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 8),
    )
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = torch.as_tensor(rng.standard_normal((4, 16)), dtype=torch.float32)
        loss = model(x).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model, optim


def flat_state(model, optim) -> dict[str, np.ndarray]:
    flat, _, _ = flatten_state_dict(model.state_dict(), "model")
    optim_flat, _, _ = flatten_state_dict(optim.state_dict(), "optim")
    flat.update(optim_flat)
    return flat


def train_more(model, optim, seed: int = 100, steps: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = torch.as_tensor(rng.standard_normal((4, 16)), dtype=torch.float32)
        loss = model(x).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_model_and_optimizer_state_consistent(tmp_path: Path, workers: int) -> None:
    model, optim = build_and_train()
    expected = flat_state(model, optim)
    save_torch(model, optim, tmp_path / "ckpt", num_shards=3, step=5)

    fresh_model, fresh_optim = build_and_train(seed=999, steps=0)
    load_torch(tmp_path / "ckpt", fresh_model, fresh_optim, num_workers=workers)

    # model + optimizer state identical after cross-worker restore
    # (torch's load_state_dict normalizes 0-d scalar shapes, so compare
    # raveled values + dtypes)
    got = flat_state(fresh_model, fresh_optim)
    assert set(got) == set(expected)
    for name in expected:
        assert got[name].dtype == expected[name].dtype, name
        np.testing.assert_array_equal(got[name].ravel(), expected[name].ravel())

    # deterministic continuation: both train to identical parameters
    torch.manual_seed(7)
    after_a = train_more(model, optim)
    torch.manual_seed(7)
    after_b = train_more(fresh_model, fresh_optim)
    for name in after_a:
        np.testing.assert_array_equal(after_a[name], after_b[name])
