"""Original seed blocks, physical branches and shared-prefix neural inference."""

import numpy as np
from models import nova_flow as flow, protocol36, protocol37
from models.inference import config, stamp
from models.sampling import raw, features

g = config("calibration")["systems"]["ks"]
hs = g["H"]


def rng():
    used = set()
    for protocol in (protocol36, protocol37):
        used.update(sum(protocol.keys().values(), []))
    v = {
        k: list(range(1560000000 + j * 10000, 1560000000 + j * 10000 + n))
        for j, (k, n) in enumerate(
            dict(prefix=160, noise=160, initial=8, initial_noise=8, crossed=1, phase=2).items()
        )
    }
    a = sum(v.values(), [])
    assert len(set(a)) == len(a) and not used.intersection(a)
    return v


Hs = sorted(
    [*range(32, 65), *range(176, 209), 16, 24, 80, 96, 112, 128, 144, 160, 224, 256, 320, 384, 512]
)
windows = [list(range(40, 56)), list(range(184, 200))]


def follow(state, steps, ramp, H, sub=5):
    out = []
    dt = 0.25 / sub
    times = (H * sub + np.arange(steps * sub) + 0.5) / sub - H
    z = np.sign(ramp) * 0.75 * (1 - np.cos(np.pi * np.clip(times / max(1, abs(ramp)), 0, 1)))
    for t, b in enumerate(z):
        state = flow.integrate("ks", dict(g, sub=1, dt=dt), state, 1, 1 + 0.12 * b, 0)[:, 0]
        if t % sub == sub - 1:
            out.append(state)
    return np.stack(out, 1)


def gen(k, i, m, H, arms):
    ids = k["prefix"][i : i + m]
    u = raw("ks", g, ids, 16)
    noise = 0.02 * np.stack(
        [np.random.default_rng(a).standard_normal((H + 48, 64)) for a in k["noise"][i : i + m]]
    )
    pre = np.concatenate((u, follow(u[:, -1], H, 0, H)), axis=1)
    return np.stack([np.concatenate((pre, follow(pre[:, -1], 32, r, H)), 1) for r in arms]), noise


def infer(tc, a, noise, p, H, check=False):
    B, N = a.shape[:2]
    T = H + 16
    st = tc.info("ks", p)["stats"]
    y = (a - st["mean"]) / st["sd"]
    obs = y + noise[None]
    ix = np.arange(T)[:, None] + np.arange(16)
    assert (obs[:, :, : H + 16] == obs[:1, :, : H + 16]).all()
    pack = np.concatenate([obs[0][:, ix[: H + 1]], *[b[:, ix[H + 1 :]] for b in obs]], 1).astype(
        "f"
    )
    z = tc.infer("ks", p, pack.reshape(-1, 16, 64)).reshape(N, -1, 4, 4, 64)
    z = np.stack(
        [np.concatenate([z[:, : H + 1], piece], 1) for piece in np.split(z[:, H + 1 :], B, axis=1)]
    )
    lab = y[:, :, np.arange(T)[:, None] + 15 + np.array(hs)]
    if check:
        assert stamp(z, lab) == check
    e = lab - z[:, :, :, 0]
    l = z[:, :, :, 2]
    u = z[:, :, :, 3]
    assert min(l.min(), u.min()) > 0 and np.isfinite(z).all()
    return e / np.where(e < 0, l, u), e, l, u


def keys(s, b):
    # N34 source stream, inherited by the later KS experiments.
    if b != 0 or s != "ks":
        raise ValueError("Only the KS source is used here")
    stream = 1031000000 + list(config("calibration")["systems"]).index(s) * 1000000 + np.arange(1)
    return stream, stream + 10000


def source(tc, s, g):
    x, y = keys(s, 0)
    L = g["L"]
    N = 256
    J = g["mesh"]
    a = features(s, raw(s, g, x, L + N + max(g["H"])))
    noise = np.random.default_rng(y[0]).standard_normal(a.shape) * 0.02
    for p in range(5):
        v = tc.info(s, p)["stats"]
        clean = (a - v["mean"]) / v["sd"]
        z = tc.infer(
            s, p, (clean + noise)[0, np.arange(N)[:, None] + np.arange(L)].astype("f")
        ).astype("d")
        e = clean[0, np.arange(N)[:, None] + L - 1 + g["H"], :J] - z[:, 0]
        yield p, e, e / np.where(e < 0, z[:, 2], z[:, 3])


def archived(assets):
    with np.load(assets / "simulation_data/N38/ini.npz", allow_pickle=False) as f:
        return f["hist"], f["pars"], f["q"]


def initial(tc, calibration, destination):
    """Regenerate the common history and eight additional initializations."""
    keys = rng()
    prior = list(source(tc, "ks", g))
    a = raw("ks", g, keys["initial"], 288)
    noise = 0.02 * np.stack(
        [np.random.default_rng(j).standard_normal((288, 64)) for j in keys["initial_noise"]]
    )
    hist = []
    pars = []
    q = []
    for p in range(5):
        h0 = prior[p][2]
        with np.load(calibration / f"ks_{p}_cal.npz", allow_pickle=False) as f:
            cal = {"origin": f["origin"]}
        st = tc.info("ks", p)["stats"]
        y = (a - st["mean"]) / st["sd"]
        pack = (y + noise)[:, np.arange(256)[:, None] + np.arange(16)].astype("f")
        z = tc.infer("ks", p, pack.reshape(-1, 16, 64)).reshape(8, 256, 4, 4, 64)
        e = y[:, np.arange(256)[:, None] + 15 + np.array(hs)] - z[:, :, 0]
        h = np.concatenate([h0[None], e / np.where(e < 0, z[:, :, 2], z[:, :, 3])])
        hist.append(h)
        q.append(cal["origin"])
        # Recover MP smoothing coefficient & terminal level, identical 101-value grid.
        grid = np.linspace(0.001, 0.999, 101)
        level = np.repeat(h[:, 0, ..., None], 101, -1)
        loss = np.zeros_like(level)
        for w in h[:, 1:].transpose(1, 0, 2, 3):
            delta = w[..., None] - level
            loss += delta**2
            level += grid * delta
        ix = loss.argmin(-1)
        par = np.stack((grid[ix], np.take_along_axis(level, ix[..., None], -1)[..., 0]), -1)
        pars.append(par)
    np.savez_compressed(
        destination, hist=np.stack(hist), pars=np.stack(pars), q=np.stack(q), fields=a
    )

    return np.stack(hist), np.stack(pars), np.stack(q)
