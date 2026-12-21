"""Checks based on Supplement S1.3, S3.6, S10.3 and the original unit tests."""

from pathlib import Path
import shutil
import hashlib
import numpy as np
import pytest
from controllers import oracle, ctrl, dyn, slow, metrics
from controllers.__main__ import parity, regression, s22
from controllers.checks import checks

native = pytest.mark.skipif(not shutil.which("g++"), reason="Needs GCC with OpenMP")
examples = Path(__file__).resolve().parents[1] / "examples"


def test_scalar_four_issue_example():
    src = np.tile([-0.99, 0.99], 128)
    z = np.array([0.995, 0, 1.1, 1.1])
    x, p = [oracle(src, z, np.zeros_like(z), 2, q, "R") for q in (0, 1)]
    w = np.stack((np.minimum(x[:, 0], -1), np.maximum(x[:, 1], 1)), axis=1)
    assert [np.sum((z >= a[:, 0]) & (z <= a[:, 1])) for a in (x, w, p)] == [3, 4, 2]


def test_controller_examples_integrity():
    for f, expected in [
        (
            "fixtures.csv",
            "71941da2534ce6422eca004ca40c15842178c913555f17403cff47f68e978dad",
        ),
        (
            "r_original.csv",
            "05315e8b5c016e9d4994629f95eff367d96346c38e9767dbf2ab948952093f53",
        ),
    ]:
        assert hashlib.sha256((examples / f).read_bytes()).hexdigest() == expected


@native
def test_reference_decisions_and_all_controller_steps():
    a = examples / "fixtures.csv"
    b = examples / "r_original.csv"
    rows, targets = parity(a)
    assert sum(row["issues"] for row in rows) == 1296
    assert all(row["status"] == "PASS" for row in rows)
    assert all(t["status"] == "PASS" for t in checks(a, b, s22(targets, b)))


@native
def test_delayed_queues_and_feedback_paths():
    assert all(row["status"] == "PASS" for row in regression())


@native
def test_rolling_ac():
    data = np.genfromtxt(examples / "fixtures.csv", delimiter=",", skip_header=1)[
        :280, 2:
    ]
    src, x = data[:256], data[256:]
    native_ac = dyn(src[:, :, None], [1, 2, 3, 4], x[None, :, :, None])
    expected = slow(src, [1, 2, 3, 4], x, 1)
    for j, arr in enumerate(native_ac):
        np.testing.assert_allclose(arr[0, :, 0, :3], expected[:, j], rtol=0, atol=1e-9)


@native
def test_rule_variants_and_signed_reduction():
    src = np.tile([-0.2, 0.2], 128)[:, None]
    y = np.zeros((1, 96, 1))
    for rule in "RMVB":
        for q in (0, 1):
            out = ctrl(src, y, y, 1, q, rule)
            ref = oracle(src[:, 0], y.ravel(), y.ravel(), 1, q, rule)
            np.testing.assert_allclose(out[0, :, 0], ref, atol=1e-10, rtol=0)
    x, p = [ctrl(src, y, y + 2, 1, q) for q in (0, 1)]
    met = metrics(x, p, 1, y, 0.1 + y, 0.5 + y, y, y + 2)
    np.testing.assert_allclose(met[0, 0, 2], [1, 1.2, 0, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        met[0, 0, 1, 1] + 20 * met[0, 0, 1, 2], 18.2, atol=1e-12, rtol=0
    )
