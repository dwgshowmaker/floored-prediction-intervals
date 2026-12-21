"""Crossed paired draws and utility functions. Leading dimensions fit, family."""

from scripts.locations import RUNS, folder

R = RUNS / "N38"
O = folder("N38")


def blocks():
    for i in range(0, 160, 16):
        for p in range(5):
            yield i, p


def rng():
    v = {
        k: list(range(1560000000 + j * 10000, 1560000000 + j * 10000 + n))
        for j, (k, n) in enumerate(
            dict(prefix=160, noise=160, initial=8, initial_noise=8, crossed=1, phase=2).items()
        )
    }
    a = sum(v.values(), [])
    assert len(set(a)) == len(a)
    return v


Hs = sorted(
    [*range(32, 65), *range(176, 209), 16, 24, 80, 96, 112, 128, 144, 160, 224, 256, 320, 384, 512]
)
windows = [list(range(40, 56)), list(range(184, 200))]
gains = [0.015, 0.03, 0.05, 0.1, 0.2, 0.4]
metrics = (
    "O X W P wO wX wW wP dO dX dW dP recentX recentP preO preX preW preP allpreX allpreW allpreP".split()
)
detail = "contained raw effective sufficient crossingX crossingP Wonly Ponly excW excP nonnestW nonnestP weighted weightedEff corrected prop rectified width loss rawFail exception".split()

import pandas as pd, numpy as np, functools

methods = ["AC", "MP"]
hs = [8, 16]
pol = "OXWP"


@functools.cache
def weights():
    r = np.random.default_rng(rng()["crossed"][0])
    return tuple(r.multinomial(n, np.full(n, 1 / n), 10000) / n for n in (5, 160))


@functools.cache
def cross():
    a, b = weights()
    return (a[:, :, None] * b[:, None, :]).reshape(10000, 800)


def boot(a):
    """First row exact average. Others same resamples for every outcome."""
    assert a.shape[:2] == (5, 160)
    z = a.reshape(800, -1)
    return np.concatenate((z.mean(0, keepdims=True), cross() @ z)).reshape(10001, *a.shape[2:])


def ci(a):
    return np.r_[a[0], np.percentile(a[1:], [2.5, 97.5])]


def value(z, key, a):
    z[key], z[key + "_lo"], z[key + "_hi"] = ci(a)


def measures(z, d):
    for k, a in d.items():
        value(z, k, a)
    return z


def test(a):
    return (1 + np.sum(abs(a[1:] - a[0]) >= abs(a[0]))) / len(a) if np.ptp(a) > 1e-12 else 1.0


def holm(a):
    a = np.asarray(a)
    idx = np.argsort(a)
    out = np.empty(len(a))
    out[idx] = np.minimum(1, np.maximum.accumulate(a[idx] * np.arange(len(a), 0, -1)))
    return out


def write(name, rows):
    d = pd.DataFrame(rows)
    assert (
        len(d) > 0
        and not d.isna().any().any()
        and np.isfinite(d.select_dtypes(include="number")).all().all()
    ), (name, d.columns[d.isna().any()])
    d.to_csv(O / (name + ".csv"), index=False)
    return d


def branch(y):
    return np.stack([y[:, :, 0], y[:, :, 1:].mean(2)], 2)


def met(v):
    out = {k: 100 * v[..., i] for i, k in enumerate(pol)}
    out.update(G=out["W"] - out["X"], Psi=out["P"] - out["W"], N=out["P"] - out["X"])
    return out


def familyrate(pred, *data):
    """Recompute family label after resampling fits. Never resample the sites."""
    a, b = weights()
    w, ind = np.unique(a, axis=0, return_inverse=True)
    v = pred(*[w @ z for z in data])
    return np.r_[pred(*[z.mean(0) for z in data]).mean(), (v[ind] * b).sum(1)] * 100


def readpair(tag, rule, H, ext):
    for i, p in blocks():
        with np.load(R / f"paired_{tag}_{i}_{p}.npz") as src:
            d = src[rule + str(H) + ext]
        z = np.moveaxis(d, 4, 0)
        if i == p == 0:
            a = np.empty((5, 160, *z.shape[1:]))
        a[p, i : i + 16] = z
    return a


def both(a):
    return np.concatenate([a[..., :2, :], a[..., :2, :].mean(-2, keepdims=True)], -2)
