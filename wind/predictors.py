"""Moving-average fit and the MP forecast, using the calibration history."""

import numpy as np


def ma(y, h):
    # Hannan-Rissanen innovations regression, MA(h-1), free intercept.
    if h == 1:
        return y.mean(), np.empty(0)
    lag = h - 1
    p = max(8, h + 4)
    X = np.lib.stride_tricks.sliding_window_view(y - y.mean(), p + 1)
    b = np.linalg.lstsq(X[:, :p], X[:, p], rcond=None)[0]
    e = X[:, p] - X[:, :p] @ b
    Z = np.lib.stride_tricks.sliding_window_view(e, h)[:, :-1]
    M = np.c_[np.ones(len(Z)), Z[:, ::-1]]
    coef, _, rank, _ = np.linalg.lstsq(M, y[p + lag :], rcond=None)
    assert rank == h
    return coef[0], coef[1:]


def fit(src, hs):
    params = []
    for j, h in enumerate(hs):
        rows = []
        for y in src.transpose(2, 0, 1):
            v = y[:, j]
            mu, b = ma(v, h)
            reg = np.c_[np.ones(len(y)), y[:, :j]]
            beta, _, rank, _ = np.linalg.lstsq(reg, v, rcond=None)
            assert rank == j + 1
            # nonseasonal Theta via one-step SES squared error on source
            grid = np.linspace(0.001, 0.999, 101)
            s = np.full_like(grid, v[0])
            loss = s * 0
            for a in v[1:]:
                loss += (a - s) ** 2
                s += grid * (a - s)
            idx = loss.argmin()
            rows.append([mu, grid[idx], s[idx], *beta, *b])
        params.append(np.array(rows))
    return params


def casts(src, hs, x, par):
    N, T, _, J = x.shape
    ac = []
    theta = []
    for j, h in enumerate(hs):
        u = par[j]
        v = src[:, j]
        beta = u[:, 3 : 4 + j]
        a = np.broadcast_to(u[:, 0], (N, T, J)).copy()
        if j:
            a = (a + beta[:, 0] + sum(z * beta[:, k + 1] for k, z in enumerate(ac))) / 2
        ac.append(a)
        n = len(v)
        lvl = u[:, 2].copy() + np.zeros((N, J))
        g = u[:, 1]
        sy = v.sum(0) + np.zeros_like(lvl)
        sty = np.arange(n) @ v + np.zeros_like(lvl)
        path = []
        for t in range(T):
            if t >= h:
                new = x[:, t - h, j]
                lvl += g * (new - lvl)
                sy += new
                sty += n * new
                n += 1
            slope = (sty - (n - 1) * sy / 2) * 12 / (n * (n * n - 1))
            path.append(lvl + slope * 0.5 * (h - 1 + (1 - (1 - g) ** n) / g))
        theta.append(np.stack(path, 1))
    return ac, theta
