"""Recalculate the fixed-history grid example in Supplement S2.7."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.nova_flow import integrate
from .__main__ import compare


def physical(name, g, u, t):
    y = integrate(name, g, u, max(g["H"]), g["base"] + float(t) * g["radius"], 0)
    return y[:, np.array(g["H"]) - 1, : g["mesh"]]


def normal(y, spec):
    mu, sd = [np.ravel(spec["stats"][a])[0] for a in ("mean", "sd")]
    return (y - mu) / sd


def threshold(z, n):
    f = quantile(z.transpose(2, 1, 0, 3).reshape(4, z.shape[1], -1), n, [0.9])[0].max(1)
    a = np.sort(z, axis=3).max(1)
    t = quantile(a.transpose(1, 0, 2).reshape(4, -1), n, [0.9])[0]
    assert np.all(t >= f - 1e-10)
    return np.stack([f, t])


def seven(c):
    return np.rint((np.array(c["support"]) + 1.25) * 40).astype(int)


def required(n, m, c):
    return ((n + 1) * m * int(round(c * 100)) + 99) // 100


def quantile(z, n, levels):
    # Input shape [h, scenario if applicable, examples]. Each trajectory has the same mass.
    assert z.shape[-1] % n == 0
    ix = [required(n, z.shape[-1] // n, q) - 1 for q in levels]
    if max(ix) >= z.shape[-1]:
        out = np.full((len(ix), *z.shape[:-1]), np.inf)
        for j, i in enumerate(ix):
            if i < z.shape[-1]:
                out[j] = np.partition(z, i, axis=-1)[..., i]
        return out
    return np.moveaxis(np.partition(z, ix, axis=-1)[..., ix], -1, 0)


def raw(a):
    return a["B"][:, 0], np.logaddexp(0, a["R"]) + 1e-4


def normalized(y, m, u):
    e = y - m[:, None]
    return np.maximum(-e / u[:, 0, None], e / u[:, 1, None])


def sweep(y, l, h):
    # shape [case,branch,lead,site]. Work only on segments crossing a boundary.
    n, b, t, m = y.shape
    a = y.transpose(0, 2, 1, 3).reshape(n * t, b, m)
    left, right = [x.reshape(n * t, 1, m) for x in (l, h)]
    below = a < left
    above = a > right
    counts = m - below.sum(2) - above.sum(2)
    arg = counts.argmin(1)
    val = counts.min(1)
    at = arg.astype(float)
    events = []
    for mask, edge in [(below, left), (above, right)]:
        i, j, k = np.where(mask[:, :-1] != mask[:, 1:])
        frac = (edge[i, 0, k] - a[i, j, k]) / (a[i, j + 1, k] - a[i, j, k])
        events.append((i, j, frac, np.where(mask[i, j, k], 1, -1)))
    i, j, f, sgn = (np.concatenate(v) for v in zip(*events))
    if len(i):
        order = np.lexsort((-sgn, f, j, i))
        i, j, f, sgn = (x[order] for x in (i, j, f, sgn))
        group = i * b + j
        start = np.r_[True, np.diff(group) != 0]
        cum = sgn.cumsum()
        jump = cum - (cum - sgn)[start][np.cumsum(start) - 1]
        hits = counts[i, j] + jump
        stop = np.where(np.r_[np.diff(group) != 0, True], 1.0, np.roll(f, -1))
        take = (stop > f) & (hits < val[i])
        np.minimum.at(val, i[take], hits[take])
        take &= hits == val[i]
        ix = np.flatnonzero(take)
        ix = ix[np.unique(i[ix], return_index=True)[1]]
        at[i[ix]] = j[ix] + 0.5 * (f[ix] + stop[ix])
    return (val / m).reshape(n, t), (-1.25 + at * 2.5 / (b - 1)).reshape(n, t)


def run(root):
    cfg = json.loads(Path(__file__).with_name("n12.json").read_text("utf8"))
    rows = []
    for name, g in cfg["systems"].items():
        with np.load(root / (name + ".npz"), allow_pickle=False) as data:
            spec = {"stats": {"mean": data["mean"], "sd": data["sd"]}}
            m0, w0 = raw({k: data["cal_" + k] for k in ["B", "R"]})
            if len(m0) != cfg["cal"] * cfg["origins"]:
                raise ValueError("Invalid calibration length")
            z = normalized(normal(data["cal_y"], spec), m0, w0)
            # Simultaneous coverage threshold from the seven calibration offsets.
            t = threshold(z, cfg["cal"])[1]
            m, w = raw({k: data["eval_" + k] for k in ["B", "R"]})
            u = data["state"]
            y = data["eval_y"]
            if y.shape != (cfg["eval"] * cfg["origins"], cfg["fine"], 4, g["mesh"]):
                raise ValueError("Invalid evaluation grid dimensions")
            lo = m - w[:, 0] * t[:, None]
            hi = m + w[:, 1] * t[:, None]
            selected = []
            # The search is separable over origins. Blocks limit peak memory.
            for start in range(0, len(m), 32):
                batch = slice(start, start + 32)
                yn = normal(y[batch], spec)
                z = normalized(yn, m[batch], w[batch])
                hit = (z <= t[:, None]).mean(3)
                edge = hit[:, [0, -1]].min(1)
                coarse = hit[:, seven(cfg)]
                best, where = sweep(yn, lo[batch], hi[batch])
                if not np.all(best <= hit.min(1) + 1e-10):
                    raise ArithmeticError("Invalid piecewise-linear minimum")
                for k, l in np.argwhere(best < edge):
                    selected.append(
                        (
                            start + k,
                            l,
                            where[k, l],
                            edge[k, l],
                            coarse[k, :, l].min(),
                            best[k, l],
                        )
                    )
            for i, l, dv, end, s7, linear in selected[:10]:
                actual = normal(physical(name, g, u[i : i + 1], dv), spec)[0, l]
                cov = np.mean((actual >= lo[i, l]) & (actual <= hi[i, l]))
                rows.append([name, i, g["H"][l], dv, end, s7, linear, cov])
    return pd.DataFrame(
        rows, columns="system origin lead offset endpoints seven linear solved".split()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = run(args.assets / "simulation_data" / "N12")
    args.output.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output / "S1.csv", index=False)
    checks = compare({"S1": out}, reference="s1_expected.csv")
    checks.to_csv(args.output / "S1_checks.csv", index=False)
    print(checks.status.value_counts().to_string())
    if (checks.status != "PASS").any():
        print(checks[checks.status != "PASS"].to_string(index=False))
        raise SystemExit("Grid discrepancies detected.")


if __name__ == "__main__":
    main()
