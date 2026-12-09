import torch

from resumable_training import StatefulTransform
from resumable_training.augmentation import additive_noise, random_flip


def test_transform_output_is_reproducible_after_state_restore():
    transform = StatefulTransform(
        [random_flip(0.5), additive_noise(0.1)], seed=99
    )
    inputs = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    state_at_start = transform.state_dict()
    first = [transform(inputs) for _ in range(4)]

    restored = StatefulTransform(
        [random_flip(0.5), additive_noise(0.1)], seed=123
    )
    restored.load_state_dict(state_at_start)

    second = [restored(inputs) for _ in range(4)]
    for before, after in zip(first, second):
        assert torch.equal(before, after)


def test_mid_stream_state_round_trip_continues_identically():
    transform = StatefulTransform([additive_noise(0.2)], seed=7)
    x = torch.zeros(6)
    transform(x)
    transform(x)
    checkpoint = transform.state_dict()
    reference = [transform(x) for _ in range(4)]

    restored = StatefulTransform([additive_noise(0.2)], seed=7)
    restored.load_state_dict(checkpoint)
    replayed = [restored(x) for _ in range(4)]
    for ref, got in zip(reference, replayed):
        assert torch.equal(ref, got)


def test_different_seeds_produce_different_streams():
    transform_a = StatefulTransform([additive_noise(1.0)], seed=1)
    transform_b = StatefulTransform([additive_noise(1.0)], seed=2)
    x = torch.zeros(16)
    assert not torch.allclose(transform_a(x), transform_b(x))


def test_transform_uses_private_generator_only():
    torch.manual_seed(0)
    global_before = torch.random.get_rng_state()
    transform = StatefulTransform([additive_noise(1.0)], seed=5)
    transform(torch.zeros(4))
    assert torch.equal(global_before, torch.random.get_rng_state())
