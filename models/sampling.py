"""State trajectories, observation windows and counterfactual targets."""

import numpy as np
from . import nova_flow as flow
from .nova_flow import integrate


def streams(c, name, p, role):
    start = (
        c["root"]
        + list(c["systems"]).index(name) * 200000
        + 10000 * p
        + 1000 * ["train", "valid", "eval", "cal"].index(role)
    )
    return np.arange(start, start + c[role]), np.arange(start + 500, start + 500 + c[role])


def raw(name, g, ids, n):
    if name != "rossler":
        return flow.multiscale(name, g, ids, n)
    x = np.array([np.random.default_rng(i).uniform([-5, -5, 0], [5, 5, 2]) for i in ids])
    return flow.integrate(name, g, x, n, g["base"], g["burn"])


def features(name, full):
    return full[..., : 3 if name == "rossler" else (8 if name == "two" else 64)]


def norms(name, full):
    t = features(name, full)
    axes = (0, 1) if name == "rossler" else None
    return dict(mean=t.mean(axes).tolist(), sd=t.std(axes).tolist())


def windows(c, name, raw, st, train=False):
    full, obs = raw
    g = c["systems"][name]
    x = (features(name, full) - st["mean"]) / st["sd"]
    y = x[..., : g["mesh"]]
    noisy = x + c["noise"] * np.stack(
        [np.random.default_rng(i).standard_normal(x.shape[1:]) for i in obs]
    )
    size = g["L"] + max(g["H"])
    stride = c["stride"] if train else size
    starts = np.arange(0, x.shape[1] - size + 1, stride)
    ix = starts + g["L"] - 1
    a = noisy[:, starts[:, None] + np.arange(g["L"])]
    b = y[:, ix[:, None] + np.array(g["H"])]
    return (
        a.reshape(-1, *a.shape[2:]).astype("f"),
        b.reshape(-1, *b.shape[2:]).astype("f"),
        full[:, ix].reshape(-1, full.shape[-1]),
    )


def blocks(c, name, p, role):
    ids, obs = streams(c, name, p, role)
    g = c["systems"][name]
    full = raw(name, g, ids, 4 * (g["L"] + max(g["H"])))
    u = windows(c, name, (full, obs), dict(mean=0.0, sd=1.0))[2]
    return (full, obs), u


def physical(name, g, u, t):
    y = integrate(name, g, u, max(g["H"]), g["base"] + float(t) * g["radius"], 0)
    return y[:, np.array(g["H"]) - 1, : g["mesh"]]


def normal(y, spec):
    mu, sd = [np.ravel(spec["stats"][a])[0] for a in ("mean", "sd")]
    return (y - mu) / sd


def normalized(y, m, u):
    e = y - m[:, None]
    return np.maximum(-e / u[:, 0, None], e / u[:, 1, None])
