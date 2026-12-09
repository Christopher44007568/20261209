from __future__ import annotations

import importlib.util
import unittest

from sparse_embedding_bag import SparseEmbeddingBagLayer


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is optional")
class TorchReferenceParityTests(unittest.TestCase):
    def test_matches_torch_embedding_bag_autograd(self) -> None:
        import torch

        torch.manual_seed(1234)
        dim = 8
        ids = [3, 3, 7, -1, 3, 0, 7, 9, -1, 12, 3, 7]
        offsets = [0, 0, 5, 5, 10, 12]
        weights = None
        grad_output = torch.randn(len(offsets) - 1, dim, dtype=torch.float64)

        vocabulary = 32
        dense_weight = torch.randn(vocabulary, dim, dtype=torch.float64) * 0.1
        reference = torch.nn.EmbeddingBag(
            vocabulary, dim, mode="mean", include_last_offset=True
        )
        reference = reference.double()
        with torch.no_grad():
            reference.weight.copy_(dense_weight)

        # PyTorch's EmbeddingBag has no application-level missing sentinel.
        # Removing missing positions and rebuilding offsets gives the same
        # valid-only mean denominator used by SparseEmbeddingBagLayer.
        filtered_ids = [feature_id for feature_id in ids if feature_id != -1]
        filtered_offsets = [0, 0, 4, 4, 8, 10]
        tensor_ids = torch.tensor(filtered_ids, dtype=torch.long)
        tensor_offsets = torch.tensor(filtered_offsets, dtype=torch.long)
        reference_output = reference(tensor_ids, tensor_offsets)
        reference_output.backward(grad_output)

        layer = SparseEmbeddingBagLayer(dim, dtype="d", backend="inline")
        observed = sorted({int(value) for value in ids if value != -1})
        for feature_id in observed:
            row, _ = layer.table.insert(feature_id)
            layer.table.set_row_values(
                row, dense_weight[feature_id].detach().cpu().tolist()
            )

        result = layer.train_batch(
            ids,
            offsets,
            grad_output.detach().cpu().tolist(),
            lr=None,
            mode="mean",
            num_shards=2,
            return_gradients=True,
        )

        torch.testing.assert_close(
            torch.tensor(result.outputs, dtype=torch.float64).reshape(len(offsets) - 1, dim),
            reference_output.detach(),
            rtol=1e-12,
            atol=1e-12,
        )
        for feature_id in observed:
            torch.testing.assert_close(
                torch.tensor(result.gradient_for_id(feature_id), dtype=torch.float64),
                reference.weight.grad[feature_id],
                rtol=1e-12,
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
