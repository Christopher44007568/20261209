import torch

from distributed_bn.runner import run_distributed
from distributed_bn.sync_bn import SyncBatchNorm
from distributed_bn.worker import (
    TrainConfig,
    build_model,
    generate_batch,
    run_single_machine_baseline,
)

TOL = 1e-7


def rel_err(actual, expected):
    a = torch.as_tensor(actual, dtype=torch.float64)
    e = torch.as_tensor(expected, dtype=torch.float64)
    return ((a - e).abs() / e.abs().clamp(min=1e-30)).max().item()


def uneven_schedule(steps, world):
    schedule = {}
    for step in range(steps):
        for rank in range(world):
            schedule[(step, rank)] = (step * 7 + rank * 13) % 24
    schedule[(1, 0)] = 0
    schedule[(3, world - 1)] = 0
    return schedule


def make_cfg(**kw):
    base = dict(
        features=24,
        hidden=32,
        steps=6,
        batch_size=16,
        seed=7,
        ref_batch_size=32,
        dtype="float64",
    )
    base.update(kw)
    return TrainConfig(**base)


def check_states_close(actual, expected, tol=TOL):
    for key, exp in expected.items():
        act = actual[key]
        assert rel_err(act["running_mean"], exp["running_mean"]) <= tol, key
        assert rel_err(act["running_var"], exp["running_var"]) <= tol, key
        assert act["num_samples_tracked"] == exp["num_samples_tracked"], key


def test_cross_worker_consistency_and_baseline_parity():
    world = 3
    cfg = make_cfg(batch_schedule=uneven_schedule(6, world))
    results, _ = run_distributed(world, cfg)
    for r in results[1:]:
        check_states_close(r["bn"], results[0]["bn"], tol=1e-12)
    expected = run_single_machine_baseline(cfg, world)
    got = {
        k: {
            "running_mean": torch.tensor(v["running_mean"]),
            "running_var": torch.tensor(v["running_var"]),
            "num_samples_tracked": v["num_samples_tracked"],
        }
        for k, v in results[0]["bn"].items()
    }
    check_states_close(got, expected)


def test_empty_batches_contribute_nothing():
    steps, world = 5, 2
    schedule = {(s, 1): 0 for s in range(steps)}
    cfg = make_cfg(steps=steps, batch_schedule=schedule)
    results, _ = run_distributed(world, cfg)
    solo_cfg = make_cfg(steps=steps)
    solo, _ = run_distributed(1, solo_cfg)
    check_states_close(results[0]["bn"], solo[0]["bn"], tol=1e-12)
    check_states_close(results[1]["bn"], solo[0]["bn"], tol=1e-12)


def test_cumulative_mode_partition_invariant():
    world = 3
    cfg = make_cfg(momentum=None, ref_batch_size=None,
                   batch_schedule=uneven_schedule(6, world))
    results, _ = run_distributed(world, cfg)
    probe = build_model(cfg)
    probe.train()
    captured = {}
    bns = [m for m in probe.modules() if isinstance(m, SyncBatchNorm)]
    for i, bn in enumerate(bns):
        captured[i] = []
        bn.register_forward_pre_hook(lambda m, args, i=i: captured[i].append(args[0].detach()))
    for step in range(cfg.steps):
        x = torch.cat(
            [generate_batch(cfg, step, r, cfg.batch_size_at(step, r)) for r in range(world)]
        )
        probe(x)
    for i in range(len(bns)):
        inputs = torch.cat(captured[i])
        key = f"bn{i}"
        assert results[0]["bn"][key]["num_samples_tracked"] == inputs.shape[0]
        assert rel_err(results[0]["bn"][key]["running_mean"], inputs.mean(dim=0)) <= TOL
        assert rel_err(results[0]["bn"][key]["running_var"], inputs.var(dim=0, unbiased=True)) <= TOL


def test_short_batch_moves_stats_proportionally():
    bn = SyncBatchNorm(8, momentum=0.1, ref_batch_size=32, sync=False)
    bn.train()
    x = torch.randn(16, 8)
    bn(x)
    m_eff = 1.0 - 0.9 ** 0.5
    assert rel_err(bn.running_mean, x.mean(dim=0, dtype=torch.float64) * m_eff) <= 1e-12
    before = bn.running_mean.clone()
    bn(torch.empty(0, 8))
    assert torch.equal(bn.running_mean, before)
