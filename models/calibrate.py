"""Rebuild the 256-trajectory reference tables used by downstream controllers."""

import argparse
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from . import nova_flow as flow
from .inference import Frozen, config
from .sampling import blocks, physical, windows, normal, normalized

c = config("calibration")


def variants(name, g, u):
    noise = np.random.default_rng(60800000 + list(c["systems"]).index(name)).normal(size=u.shape)
    for tag, span in [
        ("origin", 1.0),
        ("narrow", 0.5),
        ("wide", 1.5),
        ("latent", 1.0),
        ("coarse", 1.0),
    ]:
        x = u if tag != "latent" else u + 0.05 * u.std(0) * noise
        if tag == "latent" and name == "rossler":
            x[:, 2] = u[:, 2] * (1 + 0.05 * noise[:, 2])
        gg = g
        if tag == "coarse":
            if name == "two":
                x = x.copy()
                x[:, 8:] = 0
            else:
                gg = dict(g, dt=g["dt"] * 5, sub=g["sub"] // 5)

        def one(d):
            if tag == "coarse" and name == "two":
                a = np.empty_like(x, order="C")
                f = np.empty((len(x), max(g["H"]), 72))
                a[:] = x
                flow.build("n30_slow.cpp")(
                    len(a),
                    len(f[0]),
                    0,
                    g["sub"],
                    g["dt"],
                    g["base"] + g["radius"] * d,
                    a.ctypes.data,
                    f.ctypes.data,
                )
                return f[:, np.array(g["H"]) - 1, :8]
            return physical(name, gg, x, d)

        t = clock()
        y = np.stack([one(d) for d in np.linspace(-span, span, 21)], 1)
        assert abs(y).max() < 200
        yield tag, y, clock() - t


def calibration(models_path, device, r):
    frozen = Frozen(models_path, device)
    for name, g in c["systems"].items():
        data, u = blocks(c, name, 8, "cal")
        models = []
        for p in range(5):
            spec = frozen.info(name, p)
            z = frozen.infer(name, p, windows(c, name, data, spec["stats"])[0])
            models.append((spec, z, {}))
        for tag, y, sec in variants(name, g, u):
            for spec, z, q in models:
                v = normalized(normal(y, spec), z[:, 0], z[:, 2:])
                a = np.sort(v, axis=3).max(1)

                def rank(x):
                    x = np.sort(x.transpose(1, 0, 2).reshape(4, -1))
                    return x[:, int(np.ceil(0.9 * 257 * (x.shape[1] // 256))) - 1]

                q[tag] = rank(a)
                if tag == "origin":
                    q["pool"] = rank(v.transpose(0, 2, 1, 3).reshape(len(v), 4, -1))
                    q["site"] = rank(v.max(1))
                    q["table"] = np.sort(a.transpose(1, 0, 2).reshape(4, -1))
                    assert (q["pool"] <= q[tag]).all() and (q[tag] <= q["site"]).all()
                assert ((q[tag] > 0.0001) & (q[tag] < 1e4)).all()
        for p, (_, _, q) in enumerate(models):
            np.savez_compressed(r / f"{name}_{p}_cal.npz", **q)

        print(name, "calibrated", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    calibration(args.assets, args.device, args.output)
