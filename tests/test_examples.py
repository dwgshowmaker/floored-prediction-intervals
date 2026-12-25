"""Checks for the two examples that run without external research data."""

import numpy as np
import pytest

from examples.delayed_feedback import replay
from examples.ks_field import trajectory


def test_delayed_response():
    _, bounds, hits = replay()
    np.testing.assert_array_equal(hits["X"], [False, True, True, True])
    np.testing.assert_array_equal(hits["W"], [True, True, True, True])
    np.testing.assert_array_equal(hits["P"], [True, True, False, False])
    np.testing.assert_array_equal(bounds["W"][:2], bounds["P"][:2])
    assert bounds["W"][2, 1] > bounds["P"][2, 1]


def test_zero_floor():
    _, bounds, hits = replay(0)
    for key in ("W", "P"):
        np.testing.assert_array_equal(bounds[key], bounds["X"])
        np.testing.assert_array_equal(hits[key], hits["X"])


@pytest.mark.parametrize("floor", [-1, np.nan, np.inf])
def test_invalid_floor(floor):
    with pytest.raises(ValueError, match="floor"):
        replay(floor)


def test_ks_field():
    seed, u = trajectory()
    assert seed == 60402000
    assert u.shape == (32, 64)
    assert u.dtype == np.float64
    assert np.isfinite(u).all()
    assert not np.allclose(u[0], u[-1])
    # The spatial mean is conserved even when FFT roundoff differs by platform.
    np.testing.assert_allclose(u.mean(axis=1), 0.0, atol=1e-12)
