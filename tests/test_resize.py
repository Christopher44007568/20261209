import numpy as np
import pytest

from fastresize import axis_contributions, resize, resize_batch, resize_py
from fastresize.numpy_impl import resize_numpy

rng = np.random.default_rng(20261209)

SHAPE_PAIRS = [
    ((1, 1), (1, 1)),
    ((1, 1), (7, 7)),
    ((7, 7), (1, 1)),
    ((2, 2), (3, 3)),
    ((3, 3), (2, 2)),
    ((5, 7), (11, 4)),
    ((11, 4), (5, 7)),
    ((13, 17), (13, 17)),
    ((31, 29), (17, 23)),
    ((100, 1), (40, 1)),
    ((1, 100), (1, 40)),
]
CHANNELS = [1, 2, 3, 4]


def _as_image(shape2d, channels, dtype):
    h, w = shape2d
    if channels == 1:
        if dtype == np.uint8:
            return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        return rng.standard_normal((h, w)).astype(np.float32)
    if dtype == np.uint8:
        return rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8)
    return rng.standard_normal((h, w, channels)).astype(np.float32)


@pytest.mark.parametrize("src_shape,dst_shape", SHAPE_PAIRS)
@pytest.mark.parametrize("channels", CHANNELS)
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_native_matches_reference(src_shape, dst_shape, channels, dtype):
    img = _as_image(src_shape, channels, dtype)
    out_shape = dst_shape if img.ndim == 2 else dst_shape + (channels,)
    got = resize(img, out_shape, backend="native")
    ref = resize_py(img, out_shape)
    assert got.dtype == img.dtype
    assert got.shape == ref.shape
    assert np.array_equal(got, ref)
    vec = resize_numpy(img, out_shape)
    assert np.array_equal(got, vec)
