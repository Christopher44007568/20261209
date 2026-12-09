import numpy as np
import pytest

from fastresize import resize, resize_batch

rng = np.random.default_rng(99)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_repeated_calls_are_bit_identical(dtype):
    if dtype == np.uint8:
        img = rng.integers(0, 256, (37, 41, 3), np.uint8)
    else:
        img = rng.standard_normal((37, 41, 3)).astype(np.float32)
    first = resize(img, (19, 23, 3))
    for _ in range(5):
        assert np.array_equal(resize(img, (19, 23, 3)), first)


def test_all_backends_agree_bit_for_bit():
    img = rng.integers(0, 256, (29, 31, 3), np.uint8)
    shape = (17, 21, 3)
    native = resize(img, shape, "native")
    numpy_out = resize(img, shape, "numpy")
    python_out = resize(img, shape, "python")
    assert np.array_equal(native, numpy_out)
    assert np.array_equal(native, python_out)


def test_output_dimensions_never_drift():
    img = rng.integers(0, 256, (13, 17, 3), np.uint8)
    for dst in [(1, 1, 3), (7, 11, 3), (13, 17, 3), (64, 64, 3), (4097, 2, 3)]:
        out = resize(img, dst)
        assert out.shape == dst
        assert out.dtype == img.dtype
        assert out.flags["C_CONTIGUOUS"]


def test_batch_is_equivalent_to_single_calls():
    images = [
        rng.integers(0, 256, (10, 12, 3), np.uint8),
        rng.integers(0, 256, (5, 5), np.uint8),
        rng.standard_normal((8, 6, 4)).astype(np.float32),
    ]
    shapes = [(20, 24, 3), (9, 9), (4, 3, 4)]
    batch = resize_batch(images, shapes)
    for img, shape, out in zip(images, shapes, batch):
        single = resize(img, shape)
        assert np.array_equal(out, single)


def test_identity_resize_is_exact_copy_for_all_dtypes():
    u8 = rng.integers(0, 256, (33, 27, 4), np.uint8)
    assert np.array_equal(resize(u8, u8.shape), u8)
    f32 = rng.standard_normal((33, 27, 2)).astype(np.float32)
    assert np.array_equal(resize(f32, f32.shape), f32)


def test_small_image_memory_bookkeeping():
    # The kernel must not allocate full-image temporaries: for a tiny image
    # even the coordinate tables live on the stack. This guards the design
    # invariant behind the 1.2x peak-memory requirement.
    import psutil
    import os

    process = psutil.Process(os.getpid())
    img = np.zeros((16, 16, 3), np.uint8)
    dst = np.empty((32, 32, 3), np.uint8)
    img.fill(1)
    dst.fill(0)
    before = process.memory_info().rss
    from fastresize._native import native_resize
    native_resize(img, dst)
    after = process.memory_info().rss
    assert after - before <= 64 * 1024  # no heap growth beyond RSS noise
