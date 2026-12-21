"""Generate the original physical branches and standardized errors for N37."""

import numpy as np
from . import nova_flow as flow
from .sampling import raw
from .inference import config, stamp

c = config("protocol37")
g = config("calibration")["systems"]["ks"]
hs, arms = c["h"], c["branches"]
tau = c["tau"]
T = tau + max(hs)


def keys():
    sets = {
        role: [c[base] + i for i in range(c[role])]
        for role, base in [("screen", "screen_root"), ("n", "root")]
    }
    sets.update(
        {name + "_noise": [i + c["noise_offset"] for i in ids] for name, ids in list(sets.items())}
    )
    sets["aux"] = [c["synthetic"], c["bootstrap_key"]]
    a = sum(sets.values(), [])
    assert len(a) == len(set(a))
    return sets


def wave(ramp, steps=32):
    # Keep N36's absolute microstep clock even when computing a short suffix.
    t = (tau * g["sub"] + np.arange(steps * g["sub"]) + 0.5) / g["sub"] - tau
    if not ramp:
        return np.zeros_like(t)
    return np.sign(ramp) * c["amp"] / 2 * (1 - np.cos(np.pi * np.clip(t / abs(ramp), 0, 1)))


def physical(role, i, count):
    """Raw [7,B,240,64] at clean input and target times, common observation errors."""
    streams = keys()
    ids = streams[role][i : i + count]
    states = raw("ks", g, ids, 16)
    noise = c["noise"] * np.stack(
        [
            np.random.default_rng(k).standard_normal((T + 32, 64))
            for k in streams[role + "_noise"][i : i + count]
        ]
    )
    fine = dict(g, sub=1)

    def follow(state, values):
        out = []
        for t, z in enumerate(values):
            state = flow.integrate("ks", fine, state, 1, g["base"] + g["radius"] * z, 0)[:, 0]
            if t % 5 == 4:
                out.append(state)
        return np.stack(out, 1)

    pre = follow(states[:, -1], wave(0, tau))
    a = np.stack([np.concatenate([states, pre, follow(pre[:, -1], wave(b))], axis=1) for b in arms])
    assert a.shape == (7, count, T + 32, 64) and np.isfinite(a).all() and abs(a).max() < 200
    return a, noise


def inputs(frozen, a, noise, p):
    """Infer a shared prefix once. Column tau is the issue at the physical change."""
    st = frozen.info("ks", p)["stats"]
    y = (a - st["mean"]) / st["sd"]
    obs = y + noise[None]
    N = a.shape[1]
    assert (obs[:, :, : tau + 16] == obs[:1, :, : tau + 16]).all()
    idx = np.arange(T)[:, None] + np.arange(16)
    pre = obs[0][:, idx[: tau + 1]]
    tail = np.concatenate([branch[:, idx[tau + 1 :]] for branch in obs], 1)
    pack = np.concatenate([pre, tail], 1).astype("f")
    z = frozen.infer("ks", p, pack.reshape(-1, 16, 64)).reshape(N, -1, 4, 4, 64)
    z = np.stack(
        [
            np.concatenate([z[:, : tau + 1], piece], 1)
            for piece in np.split(z[:, tau + 1 :], 7, axis=1)
        ]
    )
    lab = y[:, :, np.arange(T)[:, None] + 15 + np.array(hs)]
    e, l, u = lab - z[:, :, :, 0], z[:, :, :, 2], z[:, :, :, 3]
    assert min(l.min(), u.min()) > 0 and np.isfinite(z).all()
    x = e / np.where(e < 0, l, u)
    for j, h in enumerate(hs):
        assert (x[:, :, : tau + 1 - h, j] == x[:1, :, : tau + 1 - h, j]).all()
    return x, e, l, u, stamp(z, lab)
