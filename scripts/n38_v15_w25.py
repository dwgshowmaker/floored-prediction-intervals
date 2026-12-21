"""Shared W25 tables and family-level checks. No simulation or model inference."""

from scripts.n38_v15_style import *

with np.load(D / "n37.npz") as f:
    cov = f["coverage"]
    wid = f["width"]
    masks = f["mask"]
    targets = f["targets"]
net = cov[..., 3] - cov[..., 1]
gap = net[:, :, :, 1] - net[:, :, :, 0]
R = [0, 4, 8, 16]
M = ["AC", "MP"]
H = ["S", "L", "D"]


def ns(name, m, j=0, r=8, h=None, win="early", **kw):
    kw.update(method=M[m], history=H[j], ramp=r, sign=0, window=win)
    if h is not None:
        kw["h"] = h
    return match("n37_" + name, **kw)


def eff(m, j, r, h, win="early"):
    return ns("effects", m, j, r, h, win)


def raw(m, j, r, h, k, win="early"):
    return ns("absolute", m, j, r, h, win, policy=k)


def ci(v, k):
    return np.array([v[k + q] for q in ("", "Lo", "Hi")])


def verify():
    assert cov.shape == (4, 3, 2, 2, 160, 6)
    for z, r in enumerate(R):
        for j in range(3):
            for m in range(2):
                np.testing.assert_allclose(gap[z, j, m].mean(), ns("contrast", m, j, r)["D"], atol=1e-7)
                for l, h in enumerate([8, 16]):
                    v = eff(m, j, r, h)
                    for k, c in enumerate("OXWP"):
                        q = raw(m, j, r, h, c)
                        np.testing.assert_allclose(
                            [cov[z, j, m, l, :, k].mean(), wid[z, j, m, l, :, k].mean()],
                            [q["coverage"], q["width"]],
                            atol=1e-7,
                        )
                    np.testing.assert_allclose(
                        [
                            net[z, j, m, l].mean(),
                            v["N"],
                            v["G"] + v["Psi"],
                            v["Q"] + eff(m, j, 0, h)["N"],
                        ],
                        v["N"],
                        atol=1e-7,
                    )
    for m in range(2):
        for z, lab in [(2, "T4"), (0, "T5")]:
            v = match("n37_tests", method=M[m], id=lab)
            np.testing.assert_allclose((gap[z, 1, m] - gap[z, 0, m]).mean(), v["pp"], atol=1e-7)
    np.testing.assert_array_equal(masks[3].sum(-1), [[62, 59, 64, 62], [36, 41, 52, 36]])
    assert np.all(masks[0, :, 0])


verify()


def hline(f, l, r, y, c=fog, w=0.46):
    f.f.add_artist(
        Line2D(
            [l / f.w, r / f.w], [1 - y / f.h] * 2, color=c, lw=w, transform=f.f.transFigure, zorder=-1
        )
    )


def bandline(a, x, v, c, ls="-", mk=None, ms=3.5, open=False, lw=1.28):
    avg, lo, hi = np.array(v).T
    a.fill_between(x, lo, hi, fc=c, alpha=0.18, edgecolor="none")
    a.plot(x, avg, color=c, marker=mk, ls=ls, lw=lw, ms=ms, mfc="white" if open else c, mew=0.75)


def shift_d(d):
    return ("+" if d > 0 else "−" if d < 0 else "") + f"{abs(d):.2f}"
