import random

import pytest
import torch
from torch import nn

from resumable_training import (
    CheckpointManager,
    ReplayBudgetExceeded,
    ResumableSampler,
    StatefulTransform,
)
from resumable_training.augmentation import additive_noise


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward(self, x):
        return self.linear(x)


class DatasetStub:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def build_components(tmp_path, n=100, cadence=5, budget=0.10):
    dataset = DatasetStub(n)
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sampler = ResumableSampler(dataset, seed=0)
    transform = StatefulTransform([additive_noise(0.1)], seed=1)
    manager = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        checkpoint_every_steps=cadence,
        max_replay_fraction=budget,
    )
    return model, optimizer, sampler, transform, manager


def test_save_and_load_restores_all_four_components(tmp_path):
    model, optimizer, sampler, transform, manager = build_components(tmp_path)
    iterator = iter(sampler)
    for _ in range(7):
        next(iterator)
    transform(torch.zeros(4))
    x = torch.randn(3, 4)
    loss = model(x).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    manager.save(global_step=5)

    model_b, opt_b, sampler_b, transform_b, manager_b = build_components(tmp_path)
    info = manager_b.load()

    assert info["global_step"] == 5
    for p_before, p_after in zip(model.parameters(), model_b.parameters()):
        assert torch.equal(p_before, p_after)
    assert optimizer.state_dict()["state"].keys() == opt_b.state_dict()["state"].keys()
    assert sampler_b.progress() == sampler.progress()
    assert sampler_b.state_dict() == sampler.state_dict()
    assert transform_b.state_dict()["generator"].equal(
        transform.state_dict()["generator"]
    )


def test_optimizer_momentum_buffers_are_restored(tmp_path):
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    dataset = DatasetStub(40)
    sampler = ResumableSampler(dataset, seed=0)
    transform = StatefulTransform(seed=0)
    manager = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        checkpoint_every_steps=2,
    )
    for _ in range(3):
        loss = model(torch.randn(5, 4)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    manager.save(global_step=3)

    model_b = ToyModel()
    optimizer_b = torch.optim.SGD(model_b.parameters(), lr=0.1, momentum=0.9)
    manager_b = CheckpointManager(
        tmp_path,
        model=model_b,
        optimizer=optimizer_b,
        sampler=ResumableSampler(dataset, seed=0),
        transform=StatefulTransform(seed=0),
    )
    manager_b.load()

    assert set(optimizer_b.state_dict()["state"]) == set(
        optimizer.state_dict()["state"]
    )
    for param_index, state in optimizer.state_dict()["state"].items():
        restored = optimizer_b.state_dict()["state"][param_index]
        assert torch.equal(state["momentum_buffer"], restored["momentum_buffer"])


def test_load_restores_python_and_torch_rng(tmp_path):
    _, _, _, _, manager = build_components(tmp_path)
    random.seed(123)
    torch.manual_seed(456)
    manager.save(global_step=5)

    random.seed(999)
    torch.manual_seed(999)
    manager.load()

    expected_python = random.Random(123)
    current_python = random.getstate()
    probe = random.Random()
    probe.setstate(current_python)
    assert probe.random() == expected_python.random()
    probe_torch = torch.Generator().set_state(torch.random.get_rng_state())
    expected_torch = torch.Generator().manual_seed(456)
    assert torch.equal(torch.rand(5, generator=probe_torch),
                       torch.rand(5, generator=expected_torch))


def test_write_is_atomic_no_tmp_files_left(tmp_path):
    _, _, _, _, manager = build_components(tmp_path)
    manager.save(global_step=5)
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".ckpt-")]
    assert leftovers == []
    assert (tmp_path / "ckpt.pt").is_file()


def test_cadence_over_budget_is_rejected(tmp_path):
    with pytest.raises(ReplayBudgetExceeded):
        build_components(tmp_path, n=100, cadence=20, budget=0.10)


def test_worst_case_replay_fraction(tmp_path):
    _, _, _, _, manager = build_components(tmp_path, n=100, cadence=5)
    assert manager.worst_case_replay_fraction() == pytest.approx(0.05)


def test_load_rejects_checkpoint_with_excessive_cadence(tmp_path):
    _, _, _, _, manager = build_components(tmp_path, n=100, cadence=5)
    manager.save(global_step=5)
    dataset = DatasetStub(100)
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sampler = ResumableSampler(dataset, seed=0)
    transform = StatefulTransform(seed=0)
    strict_manager = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        max_replay_fraction=0.03,
    )
    with pytest.raises(ReplayBudgetExceeded):
        strict_manager.load()


def test_maybe_save_respects_cadence(tmp_path):
    _, _, _, _, manager = build_components(tmp_path, cadence=4)
    assert manager.maybe_save(1) is None
    assert manager.maybe_save(4) is not None
    assert manager.exists()


def test_extra_stateful_components_are_persisted(tmp_path):
    class Counter:
        def __init__(self):
            self.value = 0

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state):
            self.value = state["value"]

    dataset = DatasetStub(40)
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sampler = ResumableSampler(dataset, seed=0)
    transform = StatefulTransform(seed=0)
    counter = Counter()
    counter.value = 17
    manager = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        extra={"counter": counter},
        checkpoint_every_steps=2,
    )
    manager.save(2)

    restored_counter = Counter()
    manager_b = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        extra={"counter": restored_counter},
        checkpoint_every_steps=2,
    )
    manager_b.load()
    assert restored_counter.value == 17
