import numpy as np
import pytest

from fastresize import resize, resize_batch, resize_py


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_single_pixel_is_constant(channels):
    if channels == 1:
        img = np.array([[123]], dtype=np.uint8)
        out_shape = (6, 8)
    else:
        img = np.zeros((1, 1, channels), dtype=np.uint8)
        img[0, 0] = np.arange(1, channels + 1, dtype=np.uint8)
        out_shape = (6, 8, channels)
    out = resize(img, out_shape)
    expected = resize_py(img, out_shape)
    assert np.array_equal(out, expected)
    if channels == 1:
        assert np.all(out == 123)
    else:
        for c in range(channels):
            assert np.all(out[..., c] == c + 1)


@pytest.mark.parametrize("src_shape", [(1, 1), (1, 9), (9, 1), (3, 3), (7, 5)])
@pytest.mark.parametrize("dst_shape", [(1, 1), (1, 5), (5, 1), (8, 8)])
def test_odd_and_skinny_sizes_are_deterministic(src_shape, dst_shape):
    img = np.random.default_rng(1).integers(0, 256, src_shape, np.uint8)
    a = resize(img, dst_shape)
    b = resize(img, dst_shape)
    ref = resize_py(img, dst_shape)
    assert a.shape == dst_shape
    assert np.array_equal(a, b)
    assert np.array_equal(a, ref)


def test_multichannel_edges_are_independent():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[0, 0] = [255, 0, 0]
    img[0, 1] = [0, 255, 0]
    img[1, 0] = [0, 0, 255]
    img[1, 1] = [10, 20, 30]
    out = resize(img, (4, 4, 3))
    assert tuple(out[0, 0]) == (255, 0, 0)
    assert tuple(out[0, -1]) == (0, 255, 0)
    assert tuple(out[-1, 0]) == (0, 0, 255)
    assert tuple(out[-1, -1]) == (10, 20, 30)
    assert np.array_equal(out, resize_py(img, (4, 4, 3)))


def test_boundary_rows_never_read_outside_image():
    # all-zero border with a bright interior verifies edge extension visually
    img = np.zeros((5, 5), dtype=np.uint8)
    img[1:4, 1:4] = 200
    out = resize(img, (9, 9))
    assert out[0, 0] == 0 and out[-1, -1] == 0
    assert np.array_equal(out, resize_py(img, (9, 9)))


def test_empty_source_rejected_without_crash():
    empties = [
        np.zeros((0, 5), np.uint8),
        np.zeros((5, 0), np.uint8),
        np.zeros((0, 0, 3), np.uint8),
    ]
    for img in empties:
        with pytest.raises(ValueError):
            resize(img, (4, 4))


def test_empty_output_rejected():
    img = np.zeros((4, 4), np.uint8)
    for bad in [(0, 4), (4, 0), (0, 0)]:
        with pytest.raises(ValueError):
            resize(img, bad)


def test_invalid_dtype_and_shape():
    with pytest.raises(TypeError):
        resize(np.zeros((4, 4), np.float64), (2, 2))
    with pytest.raises(ValueError):
        resize(np.zeros((4, 4, 4, 1), np.uint8), (2, 2))
    with pytest.raises(ValueError):
        resize(np.zeros((4, 4, 3), np.uint8), (2, 2, 4))


def test_batch_mixed_dimensions_and_dtypes():
    rng = np.random.default_rng(7)
    images = [
        rng.integers(0, 256, (3, 5, 3), np.uint8),
        rng.integers(0, 256, (8, 8), np.uint8),
        rng.standard_normal((4, 6, 4)).astype(np.float32),
        np.array([[9]], dtype=np.uint8),
    ]
    shapes = [(7, 9, 3), (2, 2), (10, 3, 4), (5, 5)]
    outs = resize_batch(images, shapes)
    for img, shape, out in zip(images, shapes, outs):
        ref = resize_py(img, shape if len(shape) == img.ndim else shape + (img.shape[2],))
        assert out.shape == ref.shape
        assert np.array_equal(out, ref)


def test_batch_length_mismatch():
    with pytest.raises(ValueError):
        resize_batch([np.zeros((2, 2), np.uint8)], [])


def test_non_contiguous_input_supported():
    base = np.arange(12 * 12, dtype=np.uint8).reshape(12, 12)
    sliced = base[::2, ::3]  # non-contiguous view
    assert not sliced.flags["C_CONTIGUOUS"]
    out = resize(sliced, (4, 4))
    ref = resize_py(np.ascontiguousarray(sliced), (4, 4))
    assert np.array_equal(out, ref)


def test_negative_values_float32():
    img = np.full((2, 2, 2), -37.5, dtype=np.float32)
    out = resize(img, (3, 3, 2))
    assert np.all(out == np.float32(-37.5))
