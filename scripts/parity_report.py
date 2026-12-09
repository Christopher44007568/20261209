from distributed_bn.runner import run_distributed
from distributed_bn.worker import run_single_machine_baseline
from tests.test_sync_bn import make_cfg, rel_err, uneven_schedule

if __name__ == "__main__":
    world = 3
    cfg = make_cfg(batch_schedule=uneven_schedule(6, world))
    results, _ = run_distributed(world, cfg)
    expected = run_single_machine_baseline(cfg, world)
    worst = 0.0
    for key, exp in expected.items():
        got = results[0]["bn"][key]
        worst = max(
            worst,
            rel_err(got["running_mean"], exp["running_mean"]),
            rel_err(got["running_var"], exp["running_var"]),
        )
    print(f"worst relative error vs single-machine baseline: {worst:.3e}")
