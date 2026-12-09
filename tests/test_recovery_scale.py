"""Scale checks: recovery timing stays well under the five-second budget."""

import time

import torch
from torch import nn

from resumable_training import (
    CheckpointManager,
    ResumableSampler,
    StatefulTransform,
)


class DatasetStub:
    def __len__(self):
        return 1024


class BigMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1),
        )

    def forward(self, x):
        return self.net(x)


def build_manager(tmp_path):
    model = BigMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    sampler = ResumableSampler(DatasetStub(), seed=0)
    transform = StatefulTransform(seed=0)
    manager = CheckpointManager(
        tmp_path,
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        transform=transform,
        checkpoint_every_steps=3,
        batch_size=32,
    )
    return manager, model, optimizer


def test_large_checkpoint_recovers_within_five_seconds(tmp_path):
    manager, model, optimizer = build_manager(tmp_path)
    for step in range(1, 7):
        loss = model(torch.randn(32, 512)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        manager.maybe_save(step)
    assert manager.exists()

    manager_b, model_b, optimizer_b = build_manager(tmp_path)
    start = time.perf_counter()
    info = manager_b.load()
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0
    assert info["load_seconds"] < 5.0
    assert info["replay_fraction"] == 3 / 32
    for before, after in zip(model.parameters(), model_b.parameters()):
        assert torch.equal(before, after)

    adam_state = optimizer_b.state_dict()["state"]
    assert adam_state and all("exp_avg" in s for s in adam_state.values())


def test_large_checkpoint_file_size_is_reasonable(tmp_path):
    manager, _, _ = build_manager(tmp_path)
    manager.save(global_step=6)
    size_mb = manager.path.stat().st_size / (1024 * 1024)
    assert 20.0 < size_mb < 400.0
