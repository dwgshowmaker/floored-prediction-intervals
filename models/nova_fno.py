"""Two-scale L96 and KS initial states and the spectral KS solver."""

import numpy as np


def initial(name, ids):
    def one(i):
        r = np.random.default_rng(i)
        if name == "two":
            return np.r_[r.normal(2, 1, 8), r.normal(0, 0.1, 64)]
        a = r.normal(size=6) + 1j * r.normal(size=6)
        return 0.35 * np.real(
            a @ np.exp(2j * np.pi * np.outer(np.arange(1, 7), np.arange(64) / 64))
        )

    return np.stack([one(i) for i in ids])


def spectral(g, state, n, param, burn):
    # u_t = -u u_x - a u_xx - u_xxxx; ETDRK4, 32 upper semicircle quadrature points.
    N = state.shape[1]
    h = g["dt"]
    k = 2 * np.pi * np.fft.rfftfreq(N, d=22 / N)
    keep = np.arange(len(k)) < N / 3
    L = param * k**2 - k**4
    E = np.exp(h * L)
    E2 = np.exp(h * L / 2)
    z = h * L[:, None] + np.exp(1j * np.pi * (np.arange(32) + 0.5) / 32)

    def avg(v):
        return h * v.real.mean(-1)

    Q = avg((np.exp(z / 2) - 1) / z)
    f1 = avg((-4 - z + np.exp(z) * (4 - 3 * z + z**2)) / z**3)
    f2 = avg((2 + z + np.exp(z) * (-2 + z)) / z**3)
    f3 = avg((-4 - 3 * z - z * z + np.exp(z) * (4 - z)) / z**3)
    mult = -0.5j * k * keep

    def nonlinear(u):
        return mult * np.fft.rfft(np.fft.irfft(u) ** 2)

    def step(u):
        v = nonlinear(u)
        a = E2 * u + Q * v
        va = nonlinear(a)
        b = E2 * u + Q * va
        vb = nonlinear(b)
        vc = nonlinear(E2 * a + Q * (2 * vb - v))
        return E * u + f1 * v + 2 * f2 * (va + vb) + f3 * vc

    u = np.fft.rfft(state) * keep
    out = np.empty((len(state), n, N))
    for _ in range(burn):
        u = step(u)
    for i in range(n):
        for j in range(g["sub"]):
            u = step(u)
        out[:, i] = np.fft.irfft(u)
    return out
