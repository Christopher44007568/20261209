"""End-to-end recovery: a crashed/resumed run must match an uninterrupted one."""

import time

import torch

from resumable_training import TrainConfig, Trainer


def _reference_run(checkpoint_dir, max_steps):
    config = TrainConfig(max_steps=max_steps)
    trainer = Trainer(config, str(checkpoint_dir / "reference"))
    trainer.seed_all(config.seed)
    losses = trainer.train()
    return trainer, losses


def _crashed_then_resumed_run(checkpoint_dir, crash_step, max_steps):
    config = TrainConfig(max_steps=max_steps)
    crashed = Trainer(config, str(checkpoint_dir / "resume"))
    crashed.seed_all(config.seed)
    crashed.train(stop_after_step=crash_step)

    resumed = Trainer(config, str(checkpoint_dir / "resume"))
    info = resumed.resume()
    assert info is not None
    resumed_losses = resumed.train()
    return resumed, info, resumed_losses


def test_resumed_trajectory_matches_uninterrupted_run(tmp_path):
    config = TrainConfig(max_steps=20, checkpoint_every_steps=1)
    reference, reference_losses = _reference_run(tmp_path, config.max_steps)
    resumed, info, resumed_losses = _crashed_then_resumed_run(
        tmp_path, crash_step=7, max_steps=config.max_steps
    )

    assert info["global_step"] == 7
    assert resumed.global_step == config.max_steps

    ref_weights = list(reference.model.parameters())
    new_weights = list(resumed.model.parameters())
    assert len(ref_weights) == len(new_weights)
    for ref, got in zip(ref_weights, new_weights):
        assert torch.allclose(ref, got, atol=1e-6)

    assert len(resumed_losses) == config.max_steps - info["global_step"]
    for ref_loss, got_loss in zip(
        reference_losses[info["global_step"]:], resumed_losses
    ):
        assert abs(ref_loss - got_loss) < 1e-6


def test_random_sequences_are_identical_after_resume(tmp_path):
    config = TrainConfig(max_steps=12, checkpoint_every_steps=1)
    reference, _ = _reference_run(tmp_path, config.max_steps)
    resumed, _, _ = _crashed_then_resumed_run(
        tmp_path, crash_step=5, max_steps=config.max_steps
    )

    ref_rng = reference.current_rng_state()
    got_rng = resumed.current_rng_state()
    assert ref_rng["python"] == got_rng["python"]
    assert torch.equal(ref_rng["torch_cpu"], got_rng["torch_cpu"])

    for _ in range(5):
        probe = torch.randn(2, config.in_features)
        assert torch.equal(
            reference.model(probe),
            resumed.model(probe),
        )


def test_sampler_and_augmentation_states_align(tmp_path):
    config = TrainConfig(max_steps=16, batch_size=8, checkpoint_every_steps=1)
    reference, _ = _reference_run(tmp_path, config.max_steps)
    resumed, _, _ = _crashed_then_resumed_run(
        tmp_path, crash_step=9, max_steps=config.max_steps
    )

    assert reference.sampler.state_dict() == resumed.sampler.state_dict()
    assert torch.equal(
        reference.transform.state_dict()["generator"],
        resumed.transform.state_dict()["generator"],
    )


def test_recovery_time_under_five_seconds(tmp_path):
    config = TrainConfig(max_steps=8, checkpoint_every_steps=1)
    trainer = Trainer(config, str(tmp_path / "timing"))
    trainer.seed_all(config.seed)
    trainer.train(stop_after_step=6)

    fresh = Trainer(config, str(tmp_path / "timing"))
    start = time.perf_counter()
    info = fresh.resume()
    elapsed = time.perf_counter() - start
    assert info is not None
    assert elapsed < 5.0
    assert info["load_seconds"] < 5.0


def test_replay_budget_never_exceeds_ten_percent_of_epoch(tmp_path):
    config = TrainConfig(
        num_samples=256,
        batch_size=16,
        max_steps=16,
        checkpoint_every_steps=1,
    )
    epoch_steps = config.num_samples // config.batch_size
    trainer = Trainer(config, str(tmp_path / "budget"))
    trainer.seed_all(config.seed)
    info_none = trainer.resume()
    assert info_none is None
    trainer.train(stop_after_step=3)

    resumed = Trainer(config, str(tmp_path / "budget"))
    info = resumed.resume()
    worst_case = resumed.manager.worst_case_replay_fraction()
    assert worst_case == 1 / epoch_steps
    assert worst_case <= 0.10
    assert info["replay_fraction"] <= 0.10


def test_exact_resume_redraws_no_samples_when_no_crash_gap(tmp_path):
    config = TrainConfig(max_steps=12, checkpoint_every_steps=1)
    trainer = Trainer(config, str(tmp_path / "exact"))
    trainer.seed_all(config.seed)
    trainer.train(stop_after_step=4)

    resumed = Trainer(config, str(tmp_path / "exact"))
    info = resumed.resume()
    assert info["global_step"] == 4
    assert resumed.sampler.progress() == (
        info["global_step"] * config.batch_size,
        config.num_samples,
    )
    assert resumed.global_step == 4
