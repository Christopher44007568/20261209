from distributed_bn.runner import run_distributed
from distributed_bn.sync_bn import SyncBatchNorm
from distributed_bn.worker import TrainConfig


def test_stats_buffers_do_not_scale_with_world_size():
    hidden = 32
    per_world = []
    for world in (2, 4):
        cfg = TrainConfig(features=16, hidden=hidden, steps=2, batch_size=8, seed=3)
        results, _ = run_distributed(world, cfg)
        per_world.append([r["buffer_bytes"] for r in results])
    flat = {b for world_bytes in per_world for b in world_bytes}
    assert flat == {2 * (2 * hidden + 1) * 8}


def test_module_state_is_channel_sized():
    bn = SyncBatchNorm(64)
    assert bn.stats_buffer_bytes() == (2 * 64 + 1) * 8
    for name in ("running_mean", "running_var", "running_m2"):
        assert getattr(bn, name).numel() == 64
    assert bn.num_samples_tracked.numel() == 1
