"""Offline regression tests for the pressure replay."""

import numpy as np
import pytest
from scripts.fetch_wind import install
from wind import scalar


def test_foreign_archive_is_rejected(tmp_path):
    archive = tmp_path / "incomplete.zip"
    archive.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checksum mismatch"):
        install(tmp_path / "external", archive)
    assert not (tmp_path / "external").exists()


def test_load_switch_uses_first_new_measurement():
    loads = np.array([0.1, 0.1, 0.2, 0.2, 0.2, 0.01])
    np.testing.assert_array_equal(scalar.events(loads), [2, 5])


def test_history_and_target_indices():
    y = np.arange(48, dtype=float).reshape(24, 2)
    x, targets = scalar.pairs(y, 4)
    np.testing.assert_array_equal(x[0].reshape(-1, 2), y[:16])
    np.testing.assert_array_equal(targets, y[19:])


def test_delayed_updates_and_floor():
    center = np.zeros((8, 2))
    radii = np.ones((2, 2))

    def replay(y):
        return scalar.track(
            center, y, radii, 1.0, 4, [0.1, 0.1], np.array([False, True])
        )[0]

    all_hits = replay(center)
    changed = center.copy()
    changed[1, 0] = 2
    one_miss = replay(changed)
    np.testing.assert_array_equal(all_hits[:5], one_miss[:5])
    assert one_miss[5, 0] > all_hits[5, 0] and one_miss[5, 1] > 1
    assert (all_hits[4:, 0] < 1).all()
    np.testing.assert_array_equal(all_hits[:, 1], 1)


def test_endpoints_and_interval_score():
    hit, width, score = scalar.score(np.array([-1.0, 1.0, 1.5]), -1.0, 1.0)
    np.testing.assert_array_equal(hit, [True, True, False])
    np.testing.assert_array_equal(score, [2.0, 2.0, 12.0])
    assert width == 2.0
