"""Generate the original physical branches and standardized errors for N36."""

import numpy as np
from . import nova_flow as flow
from .sampling import raw
from .inference import config

c = config("protocol36")
g = config("calibration")["systems"]["ks"]
hs = c["h"]


def keys():
    k = {m: [c[m]] for m in ["synthetic", "bootstrap_key", "audit_key"]}
    k["synthetic"].append(c["synthetic"] + 1)
    for i, (m, b) in enumerate(c["n"].items()):
        a = c["root"] + c["stride_role"] * i + np.arange(b)
        for s, val in zip(["", "noise", "direction"], [0, 10000, 60000]):
            k[m + s] = (a + val).tolist()
    allk = sum(k.values(), [])
    assert len(set(allk)) == len(allk)
    return k


def wave(a, offset):
    t = (np.arange((208 + offset) * 5) + 0.5) / 5
    v = a / 2 * (1 - np.cos(np.pi * np.clip((t - 48 - offset) / 8, 0, 1)))
    if a == 1.5 and not offset:
        assert np.array_equal(v, 0.75 * (1 - np.cos(np.pi * np.clip((t - 48) / 8, 0, 1))))
    if not a:
        assert not v.any()
    return v


def physical(role, i, N, offset):
    ks = keys()
    ix = slice(i, i + N)
    ids = ks[role][ix]
    sig = np.array([np.random.default_rng(a).choice([-1, 1]) for a in ks[role + "direction"][ix]])
    a = raw("ks", g, ids, 16)
    T = 208 + offset
    noise = 0.02 * np.stack(
        [np.random.default_rng(a).standard_normal((16 + T, 64)) for a in ks[role + "noise"][ix]]
    )

    def one(amp):
        out = np.empty((N, T, 64))
        fine = dict(g, sub=1)
        for sign in np.unique(sig):
            mask = sig == sign
            state = a[mask, -1]
            for k, v in enumerate(wave(amp, offset)):
                state = flow.integrate("ks", fine, state, 1, g["base"] + sign * g["radius"] * v, 0)[
                    :, 0
                ]
                if (k + 1) % 5 == 0:
                    out[mask, k // 5] = state
        assert np.isfinite(out).all() and abs(out).max() < 200
        return np.concatenate([a, out], 1)

    amps = [0] if role == "dev" else [0, 1.5] if offset else c["amplitude"]
    full = {amp: one(amp) for amp in amps}
    for v in full.values():
        assert np.array_equal(v[:, : 64 + offset], full[0][:, : 64 + offset])
    if role == "screen":
        b = a[:, -1]
        for t in range(T):
            for _ in range(5):
                b = flow.integrate("ks", dict(g, sub=1), b, 1, g["base"], 0)[:, 0]
            np.testing.assert_array_equal(b, full[0][:, 16 + t])
    return full, noise, sig


def inputs(frozen, v, noise, p, dev):
    st = frozen.info("ks", p)["stats"]
    y = (v - st["mean"]) / st["sd"]
    T = 192 if dev else len(v[0]) - 32
    ix = np.arange(T)[:, None]
    lab = y[:, ix + 15 + np.array(hs)]
    x = (y + noise)[:, ix + np.arange(16)].astype("f")
    z = frozen.infer("ks", p, x.reshape(-1, 16, 64)).reshape(len(x), T, 4, 4, 64).astype("d")
    e = lab - z[:, :, 0]
    l = z[:, :, 2]
    u = z[:, :, 3]
    assert min(l.min(), u.min()) > 0
    if dev:
        for j, h in enumerate(hs):
            e[:, 193 - h :, j] = 0
    return z, e / np.where(e < 0, l, u), e, l, u
