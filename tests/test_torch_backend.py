import os
import tempfile
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - environment without PyTorch
    torch = None

if torch is None:

    @unittest.skip("PyTorch is not installed")
    class TorchBackendTests(unittest.TestCase):
        def test_placeholder(self):
            pass

else:
    from actrecompute.torch_backend import (
        TorchRecomputeMLP,
        compare_torch_modes,
        load_torch_checkpoint,
        save_torch_checkpoint,
    )
    from actrecompute.planning import uniform_plan

    class TorchBackendTests(unittest.TestCase):
        def test_loss_and_gradients_match_and_saved_memory_drops(self):
            report = compare_torch_modes(
                width=8, layers=8, batch_size=6, seed=321, window=2
            )
            self.assertTrue(report["loss_exact"], report)
            self.assertLessEqual(report["gradient_max_abs_diff"], 1.0e-12)
            self.assertLessEqual(report["parameter_max_abs_diff"], 0.0)
            self.assertGreaterEqual(
                report["saved_tensor_peak_bytes"]["reduction"], 0.30, report
            )

        def test_torch_checkpoint_round_trip(self):
            model = TorchRecomputeMLP(width=6, layers=4, seed=9)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            batch = torch.randn(2, 6)
            loss = model(batch).sum()
            loss.backward()
            optimizer.step()
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", None)) as tmp:
                path = os.path.join(tmp, "torch-checkpoint.pt")
                save_torch_checkpoint(
                    path, model, optimizer, step=7, config={"window": 2}
                )
                restored = TorchRecomputeMLP(width=6, layers=4, seed=9)
                restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
                payload = load_torch_checkpoint(path, restored, restored_optimizer)
                self.assertEqual(payload["step"], 7)
                for left, right in zip(model.parameters(), restored.parameters()):
                    self.assertTrue(torch.equal(left.detach(), right.detach()))
                self.assertEqual(
                    len(optimizer.state_dict()["state"]),
                    len(restored_optimizer.state_dict()["state"]),
                )
                self.assertEqual(
                    restored_optimizer.state_dict()["param_groups"][0]["lr"],
                    1.0e-3,
                )

        def test_checkpoint_plan_uses_pytorch_checkpoint(self):
            model = TorchRecomputeMLP(width=4, layers=4, seed=1)
            plan = uniform_plan(4, 2)
            x = torch.randn(2, 4)
            output = model(x, plan)
            self.assertEqual(tuple(output.shape), (2, 4))
            loss = output.sum()
            loss.backward()
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
