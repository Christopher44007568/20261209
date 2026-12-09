"""Run a small 2/4/8-worker equivalence demo without third-party packages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step_scheduler import (
    AccumulationRule,
    ScheduleConfig,
    ThreadWorkerPool,
    dynamic_sizes,
    initial_parameters,
    make_specs_from_sizes,
    run_windowed_training,
)


def main() -> None:
    sizes = dynamic_sizes(24, seed=20261209, min_size=1, max_size=6)
    specs = make_specs_from_sizes(sizes, dim=8, seed=20261209)
    config = ScheduleConfig(
        initial_lr=0.04,
        lr_milestones=(2, 5, 8),
        lr_decay_factor=0.1,
        initial_weight_decay=0.01,
        wd_milestones=(3, 7),
        wd_decay_factor=0.5,
    )
    rule = AccumulationRule.microbatches(3)
    initial = initial_parameters(8, seed=11)

    for worker_count in (1, 2, 4, 8):
        if worker_count == 1:
            from step_scheduler import InlineWorkerPool

            pool = InlineWorkerPool(1)
            run = run_windowed_training(specs, config, rule, initial, pool)
        else:
            with ThreadWorkerPool(worker_count) as pool:
                run = run_windowed_training(specs, config, rule, initial, pool)

        decay_points = [
            (event.kind, event.update_number, event.milestone)
            for event in run.events
            if hasattr(event, "kind") and hasattr(event, "milestone")
        ]
        print(
            f"workers={worker_count:<2} updates={run.scheduler.completed_updates:<2} "
            f"final_params={[round(value, 10) for value in run.final_parameters[:3]]}... "
            f"decay_points={decay_points}"
        )


if __name__ == "__main__":
    main()
