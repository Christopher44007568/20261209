import math

import numpy as np
import pytest

from fastresize import axis_contributions, resize


def test_half_pixel_centers_upscale_2x():
    entries = axis_contributions(2, 4)
    scale = 2.0 / 4.0
    expected_centers = [(i + 0.5) * scale - 0.5 for i in range(4)]
    for (i0, i1, w0, w1), center in zip(entries, expected_centers):
        assert i0 == max(0, math.floor(center))
        assert w0 + w1 == pytest.approx(1.0)


def test_half_pixel_centers_downscale():
    entries = axis_contributions(4, 2)
    # scale = 2.0 -> centers are 0.5 and 2.5, both interior
    i0, i1, w0, w1 = entries[0]
    assert (i0, i1) == (0, 1)
    assert w0 == pytest.approx(0.5) and w1 == pytest.approx(0.5)
    i0, i1, w0, w1 = entries[1]
    assert (i0, i1) == (2, 3)
    assert w0 == pytest.approx(0.5) and w1 == pytest.approx(0.5)


def test_negative_center_is_clamped_to_first_pixel():
    # 2 -> 4 upscale: center0 = 0.25 - 0.5 = -0.25, clamped to 0
    i0, i1, w0, w1 = axis_contributions(2, 4)[0]
    assert (i0, i1) == (0, 1)
    assert w0 == 1.0 and w1 == 0.0
    # 3 -> 10 upscale: center0 = 0.15 - 0.5 = -0.35, also clamped
    i0, i1, w0, w1 = axis_contributions(3, 10)[0]
    assert (i0, i1) == (0, 1)
    assert w0 == 1.0 and w1 == 0.0


def test_first_output_maps_to_first_pixel():
    # for upscaling the first output center is negative and must clamp to 0
    for src, dst in [(2, 4), (3, 10), (4, 20)]:
        i0, i1, w0, w1 = axis_contributions(src, dst)[0]
        assert i0 == 0 and i1 == 1
        assert w0 == 1.0
        assert w1 == 0.0
    # downscaling starts at a positive center: verify against the formula
    i0, i1, w0, w1 = axis_contributions(10, 3)[0]
    center = 0.5 * (10.0 / 3.0) - 0.5
    assert i0 == math.floor(center) == 1
    assert w1 == pytest.approx(center - 1.0)


def test_last_output_anchored_on_last_pixel():
    for src, dst in [(2, 4), (5, 3), (10, 7), (7, 7)]:
        i0, i1, w0, w1 = axis_contributions(src, dst)[-1]
        assert i1 == src - 1
        if src > 1:
            assert i0 == src - 2 or i0 == src - 1
    # center 1.25 is clamped onto the last source pixel: full weight there
    i0, i1, w0, w1 = axis_contributions(2, 4)[-1]
    assert (i0, i1) == (1, 1)
    assert w0 == 1.0 and w1 == 0.0


def test_identity_size_preserves_values_and_geometry():
    img = np.arange(7 * 5, dtype=np.uint8).reshape(7, 5)
    out = resize(img, (7, 5))
    assert np.array_equal(out, img)
    # axis map at identical size is the identity with integer weights
    entries = axis_contributions(7, 7)
    # interior rows are exact integer positions; boundary rows fold the
    # outside neighbor back onto the edge pixel with zero weight
    for i, (i0, i1, w0, w1) in enumerate(entries):
        assert i0 == i
        assert i1 == min(i + 1, 6)
        assert w0 == 1.0 and w1 == 0.0
    assert entries[0][:2] == (0, 1)
    assert entries[-1][:2] == (6, 6)


def test_corner_pixels_are_exact_source_corners():
    img = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    out = resize(img, (4, 4))
    assert out[0, 0] == 10
    assert out[0, -1] == 20
    assert out[-1, 0] == 30
    assert out[-1, -1] == 40
