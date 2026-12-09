import json
import subprocess
import sys
import unittest


class EndToEndTests(unittest.TestCase):
    def test_multiprocess_acceptance(self) -> None:
        command = [
            sys.executable,
            "-m",
            "shardclip.benchmark",
            "--workers",
            "3",
            "--elements-per-worker",
            "2048",
            "--json",
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )
        result = json.loads(completed.stdout)
        report = result["report"]
        self.assertTrue(report["passed"])
        self.assertLessEqual(result["numerics"]["max_parameter_error"], 1e-6)
        self.assertEqual(
            result["transport"]["worker_bytes_total"],
            result["transport"]["server_bytes_total"],
        )
        self.assertGreaterEqual(
            report["communication"]["credited_reduction"], 0.30
        )
        self.assertLessEqual(report["memory"]["growth_ratio"], 0.20)


if __name__ == "__main__":
    unittest.main()
