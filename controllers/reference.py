"""Scalar two-tail reference and signed-score predictors (Supplement S3)."""

import numpy as np


# Separate scalar oracle for all control variants
def oracle(
    src, z, D, h, q, rule, lag=0, dl=0, reset=0, rho=0.4, path=-1, ref=None, tau=48
):
    """Replay one site at one lead. Columns are listed in docs/controller.md."""
    p = np.sort(src)[[12, 243]] * [-1.0, 1.0]
    i = np.zeros(2)
    history = list(src)
    out = []
    for t, d in enumerate(D):
        s = t - h - dl
        k = t - h - lag
        if s >= 0:
            history.append(z[s])
        if t < reset:
            out.append(np.zeros(24))
            continue
        a = np.zeros(24)
        eta = rho * max(map(abs, history[-256:]))
        a[14] = eta
        if k >= reset:
            own = path < 0 or (
                path // 2 if k + h <= tau else path % 2 if k < tau else path != 4
            )
            if path == 4 and k < tau:
                own = True
            err = (out if own else ref)[k][12:14]
            inc = err - 0.05
            if rule == "B":
                skip = (out[k][16:18] > 0) & (err == 0)
                a[18:20] = skip
                inc[skip] = 0
            p += inc * eta
            i += inc
        nobs = 256 + max(0, k + 1 - reset)
        arg = i * np.log(nobs) / (nobs * (2 / np.pi * (1 - 1 / np.log(5000.0))))
        offset = 2 * np.tan(arg.clip(-1.56, 1.56))
        a[4] = max(abs(arg)) > 1.56
        a[9] = max(abs(arg)) >= np.pi / 2
        a[5:9] = [*p, *i]
        b = p + offset
        L, U = d - b[0], d + b[1]
        a[10:12] = L, U
        a[20] = sum(b)
        a[3] = L > U
        if rule in ("B", "V"):
            a[15] = max(0, -sum(b) / 2)
            p += a[15]
            L = d - (p[0] + offset[0])
            U = d + (p[1] + offset[1])
            if L > U:
                a[21] = 1
                L = U = (L + U) / 2
        elif L > U:
            L = U = d if rule == "R" else (L + U) / 2
        a[22:24] = U - L <= 1e-10, U == L
        if q:
            a[16:18] = L > -q, U < q
            a[2] = max(a[16:18])
            L = min(L, -q)
            U = max(U, q)
        a[:2] = L, U
        a[12:14] = z[t] < L, z[t] > U
        out.append(a)
    return np.array(out)


def slow(src, hs, x, step):
    """NumPy AC predictor for one site; last axis is combined, MA, regression."""
    out = np.empty((len(x), 4, 3))

    def ls(A, y):
        if not A.any():
            return np.zeros(A.shape[1])
        return np.linalg.solve(
            A.T @ A + np.eye(A.shape[1]) * 1e-9 * (A * A).sum() / A.shape[1], A.T @ y
        )

    for j, h in enumerate(hs):
        for t in range(len(x)):
            k = max(t - h + 1, 0)
            y = np.vstack([src, x[:k]])[-256:]
            v = y[:, j]
            if h == 1:
                mu = v.mean()
            elif not t or (k and (k - 1) % step == 0):
                p = max(8, h + 4)
                w = np.lib.stride_tricks.sliding_window_view(v - v.mean(), p + 1)
                e = w[:, -1] - w[:, :p] @ ls(w[:, :p], w[:, -1])
                Z = np.lib.stride_tricks.sliding_window_view(e, h)[:, :-1]
                b = v[p + h - 1 :]
                mu = b.mean() - Z.mean(0) @ ls(Z - Z.mean(0), b - b.mean())
            A = np.c_[np.ones(256), y[:, :j]]
            w, _, rank, _ = np.linalg.lstsq(A, v, rcond=None)
            reg = w @ np.r_[1, out[t, :j, 0]] if rank == j + 1 and j else mu
            out[t, j] = [(mu + reg) / 2, mu, reg]
    return out


def casts(src, hs, x, par):
    """Return the earlier static predictor and the growing-record MP forecast.

    Only the second result is used here. Use dyn or slow for the rolling AC fit.
    """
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


def mp_parameters(src):
    """Fit the MP grid per lead and site using the original parity protocol.

    The first and last columns are zero placeholders for the unused static fit.
    """
    if src.ndim != 3 or src.shape[:2] != (256, 4):
        raise ValueError("Expected (256, 4, sites) source scores.")
    pars = []
    for j in range(4):
        rows = []
        for site in range(src.shape[2]):
            u = src[:, j, site]
            grid = np.linspace(0.001, 0.999, 101)
            level = np.full_like(grid, u[0])
            loss = level * 0
            for val in u[1:]:
                loss += (val - level) ** 2
                level += grid * (val - level)
            best = loss.argmin()
            rows.append([0, grid[best], level[best], *([0] * (j + 1))])
        pars.append(np.array(rows))
    return pars
