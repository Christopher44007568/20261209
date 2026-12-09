import os
import tempfile

import pytest

from distributed_bn.runner import run_distributed
from distributed_bn.worker import TrainConfig
from tests.test_sync_bn import check_states_close, uneven_schedule


@pytest.mark.parametrize("momentum,ref", [(0.1, 32), (None, None)])
def test_resume_after_interruption(momentum, ref):
    world, steps, ckpt_at = 3, 6, 3
    schedule = uneven_schedule(steps, world)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt.pt")
        full_cfg = TrainConfig(
            features=24, hidden=32, steps=steps, batch_size=16, seed=11,
            dtype="float64",
            momentum=momentum, ref_batch_size=ref, batch_schedule=schedule,
        )
        full, _ = run_distributed(world, full_cfg, result_dir=os.path.join(tmp, "full"))

        part1_cfg = TrainConfig(
            features=24, hidden=32, steps=ckpt_at, batch_size=16, seed=11,
            dtype="float64",
            momentum=momentum, ref_batch_size=ref, batch_schedule=schedule,
            ckpt_path=ckpt, ckpt_every=ckpt_at,
        )
        run_distributed(world, part1_cfg, result_dir=os.path.join(tmp, "part1"))
        assert os.path.exists(ckpt)

        part2_cfg = TrainConfig(
            features=24, hidden=32, steps=steps, batch_size=16, seed=11,
            dtype="float64",
            momentum=momentum, ref_batch_size=ref, batch_schedule=schedule,
            ckpt_path=ckpt, ckpt_every=0,
        )
        resumed, _ = run_distributed(world, part2_cfg, result_dir=os.path.join(tmp, "part2"))

        for r in resumed:
            check_states_close(r["bn"], full[0]["bn"], tol=1e-12)
        assert resumed[0]["bn"]["bn0"]["num_samples_tracked"] == (
            full[0]["bn"]["bn0"]["num_samples_tracked"]
        )
