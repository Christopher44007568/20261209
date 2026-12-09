from distributed_bn.runner import run_distributed
from distributed_bn.worker import TrainConfig

if __name__ == "__main__":
    cfg = TrainConfig(
        steps=3,
        batch_size=8,
        features=16,
        hidden=16,
        batch_schedule={(1, 1): 0, (2, 0): 4},
    )
    res, _ = run_distributed(2, cfg)
    for r in res:
        print(r["rank"], round(r["elapsed"], 3), r["samples"], r["buffer_bytes"])
        print("  mean[:3]", [round(v, 6) for v in r["bn"]["bn0"]["running_mean"][:3]])
