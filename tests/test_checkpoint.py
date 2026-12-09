from __future__ import annotations

import pathlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from deterministic_resampling import (
    CheckpointMismatchError,
    ResamplingError,
    _native,
    bootstrap_ci,
    bootstrap_ci_batch,
)


def sample_values(count: int = 173, shift: float = 0.0) -> list[float]:
    return [shift + float((index * 29) % 83) / 5.0 for index in range(count)]


def tree(root: str) -> dict[pathlib.Path, bytes]:
    return {
        path: path.read_bytes()
        for path in pathlib.Path(root).rglob("*")
        if path.is_file()
    }


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _native.library()

    def test_interrupted_resume_is_exact_and_history_is_immutable(self) -> None:
        sample = sample_values()
        options = dict(seed=8128, resamples=400, confidence=0.9)
        expected = bootstrap_ci(sample, chunk_size=7, workers=4, **options).interval
        with tempfile.TemporaryDirectory() as root:
            def interrupt_early(done: int, total: int) -> None:
                if done >= 50:
                    raise RuntimeError("stop early")

            with self.assertRaises(RuntimeError):
                bootstrap_ci(
                    sample,
                    chunk_size=17,
                    workers=1,
                    checkpoint_dir=root,
                    run_id="run-a",
                    progress_callback=interrupt_early,
                    **options,
                )

            def interrupt_late(done: int, total: int) -> None:
                if done >= 250:
                    raise RuntimeError("stop late")

            with self.assertRaises(RuntimeError):
                bootstrap_ci(
                    sample,
                    chunk_size=29,
                    workers=3,
                    checkpoint_dir=root,
                    run_id="run-a",
                    progress_callback=interrupt_late,
                    **options,
                )

            resumed = bootstrap_ci(
                sample,
                chunk_size=13,
                workers=5,
                checkpoint_dir=root,
                run_id="run-a",
                **options,
            )
            self.assertEqual(resumed.interval, expected)
            before = tree(root)
            repeated = bootstrap_ci(
                sample,
                chunk_size=3,
                workers=1,
                checkpoint_dir=root,
                run_id="run-a",
                **options,
            )
            self.assertEqual(repeated.interval, expected)
            self.assertEqual(tree(root), before)

    def test_changed_data_or_config_cannot_join_old_checkpoint(self) -> None:
        sample = sample_values()
        options = dict(seed=777, resamples=250, confidence=0.95)
        with tempfile.TemporaryDirectory() as root:
            first = bootstrap_ci(
                sample,
                chunk_size=11,
                workers=2,
                checkpoint_dir=root,
                run_id="strict",
                **options,
            )
            before = tree(root)
            changed = [sample[0] + 0.25] + sample[1:]
            with self.assertRaises(CheckpointMismatchError):
                bootstrap_ci(
                    changed,
                    chunk_size=11,
                    workers=2,
                    checkpoint_dir=root,
                    run_id="strict",
                    **options,
                )
            with self.assertRaises(CheckpointMismatchError):
                bootstrap_ci(
                    sample,
                    chunk_size=11,
                    workers=2,
                    checkpoint_dir=root,
                    run_id="strict",
                    seed=778,
                    resamples=250,
                    confidence=0.95,
                )
            self.assertEqual(tree(root), before)
            again = bootstrap_ci(
                sample,
                chunk_size=5,
                workers=4,
                checkpoint_dir=root,
                run_id="strict",
                **options,
            )
            self.assertEqual(again.interval, first.interval)

    def test_batch_checkpoints_are_isolated_by_sample_id_and_data(self) -> None:
        left = sample_values(shift=0.0)
        right = sample_values(shift=2.0)
        options = dict(seed=4242, resamples=300, confidence=0.88)
        with tempfile.TemporaryDirectory() as root:
            batch = bootstrap_ci_batch(
                [left, right],
                sample_ids=["left", "right"],
                chunk_size=17,
                workers=2,
                checkpoint_dir=root,
                run_id="batch",
                **options,
            )
            left_single = bootstrap_ci(
                left,
                sample_id="left",
                chunk_size=9,
                workers=1,
                checkpoint_dir=root,
                run_id="batch",
                **options,
            )
            self.assertEqual(left_single.interval, batch["left"].interval)
            before = tree(root)
            changed_right = [right[0] + 1.5] + right[1:]
            with self.assertRaises(CheckpointMismatchError):
                bootstrap_ci_batch(
                    [left, changed_right],
                    sample_ids=["left", "right"],
                    chunk_size=17,
                    workers=2,
                    checkpoint_dir=root,
                    run_id="batch",
                    **options,
                )
            self.assertEqual(tree(root), before)
            rerun = bootstrap_ci_batch(
                [left, right],
                sample_ids=["left", "right"],
                chunk_size=4,
                workers=1,
                checkpoint_dir=root,
                run_id="batch",
                **options,
            )
            self.assertEqual(rerun.intervals, batch.intervals)
            self.assertEqual(tree(root), before)

    def test_run_id_is_required_for_checkpointing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ResamplingError):
                bootstrap_ci(sample_values(), seed=1, checkpoint_dir=root)

    def test_concurrent_resumes_serialize_and_remain_exact(self) -> None:
        sample = sample_values()
        options = dict(seed=6060, resamples=240, confidence=0.93)
        expected = bootstrap_ci(sample, chunk_size=3, workers=1, **options).interval
        with tempfile.TemporaryDirectory() as root:
            def run(chunk_size: int, workers: int):
                return bootstrap_ci(
                    sample,
                    chunk_size=chunk_size,
                    workers=workers,
                    checkpoint_dir=root,
                    run_id="shared",
                    **options,
                ).interval

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(run, chunk_size, workers)
                    for chunk_size, workers in ((17, 1), (23, 2), (31, 3), (7, 1))
                ]
                intervals = [future.result() for future in futures]
            self.assertEqual(set(intervals), {expected})

    def test_disk_backed_checkpoint_for_many_resamples(self) -> None:
        sample = sample_values(11)
        options = dict(seed=515, resamples=47, confidence=0.9)
        expected = bootstrap_ci(sample, chunk_size=2, workers=1, **options).interval
        with tempfile.TemporaryDirectory() as root:
            def stop(done: int, total: int) -> None:
                if done >= 12:
                    raise RuntimeError("pause disk checkpoint")

            with self.assertRaises(RuntimeError):
                bootstrap_ci(
                    sample,
                    chunk_size=5,
                    workers=2,
                    checkpoint_dir=root,
                    run_id="disk-run",
                    progress_callback=stop,
                    **options,
                )
            completed = bootstrap_ci(
                sample,
                chunk_size=9,
                workers=3,
                checkpoint_dir=root,
                run_id="disk-run",
                **options,
            )
            self.assertEqual(completed.interval, expected)


if __name__ == "__main__":
    unittest.main()
