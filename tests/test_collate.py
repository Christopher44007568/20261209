import random
import unittest

import torch

from seqcollate import collate_batch


def make_sample(rng, length, vocab=1000):
    input_ids = [rng.randrange(vocab) for _ in range(length)]
    labels = [tok if rng.random() > 0.2 else -100 for tok in input_ids]
    token_type_ids = [rng.randrange(2) for _ in range(length)]
    return {"input_ids": input_ids, "labels": labels, "token_type_ids": token_type_ids}


def reference_collate(samples, pad_values, padding_side="right", ignore_index=-100):
    fields = list(samples[0].keys())
    lengths = [len(s[fields[0]]) for s in samples]
    b, lmax = len(samples), max(lengths)
    out = {}
    for name in fields:
        buf = torch.full((b, lmax), pad_values.get(name, 0), dtype=torch.long)
        for i, sample in enumerate(samples):
            vals = sample[name]
            if padding_side == "right":
                buf[i, : lengths[i]] = torch.tensor(vals)
            else:
                buf[i, lmax - lengths[i]:] = torch.tensor(vals)
        out[name] = buf
    attention = torch.zeros(b, lmax, dtype=torch.long)
    position_ids = torch.zeros(b, lmax, dtype=torch.long)
    for i, n in enumerate(lengths):
        if padding_side == "right":
            attention[i, :n] = 1
            position_ids[i, :n] = torch.arange(n)
        else:
            attention[i, lmax - n:] = 1
            position_ids[i, lmax - n:] = torch.arange(n)
    out["attention_mask"] = attention
    out["position_ids"] = position_ids
    out["loss_mask"] = ((out["labels"] != ignore_index) & attention.bool()).long()
    return out


class TestCorrectness(unittest.TestCase):
    def test_matches_reference_mixed_lengths(self):
        rng = random.Random(0)
        samples = [make_sample(rng, n) for n in [0, 1, 5, 17, 3, 0, 64, 2]]
        got = collate_batch(samples)
        want = reference_collate(samples, {"input_ids": 0, "labels": -100, "token_type_ids": 0})
        for key in want:
            self.assertTrue(torch.equal(got[key], want[key]), key)

    def test_matches_reference_left_padding(self):
        rng = random.Random(1)
        samples = [make_sample(rng, n) for n in [4, 0, 9, 1]]
        got = collate_batch(samples, padding_side="left")
        want = reference_collate(
            samples, {"input_ids": 0, "labels": -100, "token_type_ids": 0}, padding_side="left"
        )
        for key in want:
            self.assertTrue(torch.equal(got[key], want[key]), key)

    def test_position_ids_reset_per_sample(self):
        samples = [
            {"input_ids": [10, 11, 12], "labels": [10, 11, 12]},
            {"input_ids": [20], "labels": [20]},
        ]
        out = collate_batch(samples)
        self.assertEqual(out["position_ids"].tolist(), [[0, 1, 2], [0, 0, 0]])
        self.assertEqual(out["attention_mask"].tolist(), [[1, 1, 1], [1, 0, 0]])

    def test_loss_mask_excludes_ignore_index_and_padding(self):
        samples = [{"input_ids": [5, 6, 7], "labels": [5, -100, 7]}]
        out = collate_batch(samples)
        self.assertEqual(out["loss_mask"].tolist(), [[1, 0, 1]])

    def test_tensor_inputs(self):
        samples = [
            {"input_ids": torch.tensor([1, 2]), "labels": torch.tensor([1, -100])},
            {"input_ids": torch.tensor([3]), "labels": torch.tensor([3])},
        ]
        out = collate_batch(samples)
        self.assertEqual(out["input_ids"].tolist(), [[1, 2], [3, 0]])
        self.assertEqual(out["loss_mask"].tolist(), [[1, 0], [1, 0]])


class TestInvariance(unittest.TestCase):
    def test_padding_content_does_not_change_real_positions(self):
        rng = random.Random(2)
        samples = [make_sample(rng, n) for n in [3, 0, 7, 1]]
        base = collate_batch(samples, pad_values={"input_ids": 0, "labels": -100})
        other = collate_batch(samples, pad_values={"input_ids": 999, "labels": 555})
        attention = base["attention_mask"].bool()
        self.assertTrue(torch.equal(base["attention_mask"], other["attention_mask"]))
        self.assertTrue(torch.equal(base["position_ids"], other["position_ids"]))
        self.assertTrue(torch.equal(base["loss_mask"], other["loss_mask"]))
        self.assertTrue(torch.equal(base["input_ids"][attention], other["input_ids"][attention]))
        real_labels = base["labels"][attention]
        keep = real_labels != -100
        self.assertTrue(torch.equal(real_labels[keep], other["labels"][attention][keep]))

    def test_batch_composition_does_not_change_rows(self):
        rng = random.Random(3)
        samples = [make_sample(rng, n) for n in [0, 6, 2, 9, 0, 4]]
        batched = collate_batch(samples)
        for i, sample in enumerate(samples):
            solo = collate_batch([sample])
            n = len(sample["input_ids"])
            for key in ("input_ids", "labels", "attention_mask", "position_ids", "loss_mask"):
                self.assertTrue(
                    torch.equal(batched[key][i, : max(n, 1) if n else 0], solo[key][0, :n])
                    if n
                    else batched[key][i].eq(0 if key != "labels" else -100).all(),
                    f"{key} row {i}",
                )

    def test_empty_samples_are_inert(self):
        rng = random.Random(4)
        full = [make_sample(rng, n) for n in [5, 0, 0, 3]]
        out = collate_batch(full)
        for row in (1, 2):
            self.assertTrue(out["attention_mask"][row].eq(0).all())
            self.assertTrue(out["position_ids"][row].eq(0).all())
            self.assertTrue(out["loss_mask"][row].eq(0).all())
            self.assertTrue(out["labels"][row].eq(-100).all())
        without_empty = collate_batch([full[0], full[3]])
        self.assertTrue(torch.equal(out["input_ids"][0], without_empty["input_ids"][0]))
        self.assertTrue(torch.equal(out["input_ids"][3], without_empty["input_ids"][1]))

    def test_all_empty_batch(self):
        samples = [{"input_ids": [], "labels": []} for _ in range(3)]
        out = collate_batch(samples)
        self.assertEqual(out["input_ids"].shape, (3, 0))
        self.assertEqual(out["attention_mask"].shape, (3, 0))
        self.assertEqual(out["loss_mask"].shape, (3, 0))


class TestValidation(unittest.TestCase):
    def test_mismatched_field_lengths_raise(self):
        with self.assertRaises(ValueError):
            collate_batch([{"input_ids": [1, 2], "labels": [1]}])

    def test_empty_batch_raises(self):
        with self.assertRaises(ValueError):
            collate_batch([])

    def test_bad_padding_side_raises(self):
        with self.assertRaises(ValueError):
            collate_batch([{"input_ids": [1]}], padding_side="middle")


if __name__ == "__main__":
    unittest.main()
