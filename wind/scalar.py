"""Ridge forecasts, asymmetric radii and scalar feedback for Supplement S8."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

C = yaml.safe_load(
    Path(__file__).with_name("protocol.yaml").read_text(encoding="utf-8")
)
HS = C["h"]
H = max(HS)
K = C["history"] - 1
A = C["alpha"]
ROLES = C["roles"]
M = C["methods"]


def configure(dataset, output):
    global D, R, B
    D = Path(dataset)
    R = Path(output)
    B = R / "intermediate"
    B.mkdir(parents=True)


def rows(i):
    return pd.read_csv(D / f"load_in_seed_{i}.csv", float_precision="round_trip")


def read(name):
    return json.loads((R / name).read_bytes())


def put(name, obj):
    with (R / name).open("x", encoding="utf8") as f:
        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda v: v.tolist(),
        )
        f.write("\n")


def table(name, rows):
    pd.DataFrame(rows).to_csv(R / name, index=False, mode="x", lineterminator="\n")


def events(x):
    return np.flatnonzero(np.diff(x) != 0) + 1


def screen():
    """Verify record continuity, acquisition settings and switch locations."""
    if sorted(i for records in ROLES.values() for i in records) != list(range(10)):
        raise ValueError("Record roles must partition the ten experiments.")
    rec = []
    ev = []
    fixed = []
    for role, ids in ROLES.items():
        for i in ids:
            df = rows(i)
            names = list(df)
            assert len(names) == 37 and df.config.eq("standard").all()
            assert (
                not df.isna().any().any()
                and np.isfinite(df.drop(columns="config").values).all()
            )
            assert df.flag.eq(0).all() and (np.diff(df.counter) == 1).all()
            cols = [
                c
                for c in names
                if c.startswith(("osr_", "pot_", "res_", "v_"))
                or c in ("load_out", "hatch")
            ]
            assert df[cols].nunique().max() == 1
            fixed.append(df[cols].iloc[0].to_dict())
            t = df.timestamp.values
            dt = np.diff(t)
            x = df.load_in.values
            a = events(x)
            assert (dt > 0).all() and np.array_equal(
                np.flatnonzero(df.intervention), np.r_[0, a]
            )
            assert df.intervention.isin([0, 1]).all()
            assert np.abs(x[:, None] - C["levels"]).min(1).max() < C["tol"]
            assert len(a) == 9 and np.diff(np.r_[0, a, len(x)]).min() >= 100
            rec.append(
                {
                    "seed": i,
                    "role": role,
                    "n": len(t),
                    "start": t[0],
                    "end": t[-1],
                    "dt_min": dt.min(),
                    "dt_med": np.median(dt),
                    "dt_max": dt.max(),
                    "long": int((dt > C["gap"]).sum()),
                    "events": len(a),
                    "up": int((x[a] > x[a - 1]).sum()),
                    "sha256": hashlib.sha256(
                        (D / f"load_in_seed_{i}.csv").read_bytes()
                    ).hexdigest(),
                }
            )
            for j, (l, k, r) in enumerate(zip(np.r_[0, a], a, np.r_[a[1:], len(x)])):
                ev.append(
                    [
                        f"load_in_seed_{i}.csv",
                        j + 1,
                        k,
                        t[k],
                        x[k - 1],
                        x[k],
                        k - l,
                        r - k,
                        dt[k - 1],
                        np.median(dt),
                        dt[k - 24 : k + 24].max(),
                    ]
                )

    assert all(v == fixed[0] for v in fixed)
    assert sum(r["n"] for r in rec) == 20297 and len({r["sha256"] for r in rec}) == 10
    table("roles.csv", rec)
    cols = [
        "record",
        "event",
        "index",
        "time_s",
        "previous_load",
        "new_load",
        "before_n",
        "after_n",
        "dt_s",
        "median_dt_s",
        "local_max_dt_s",
    ]
    table("events.csv", pd.DataFrame(ev, columns=cols))


def data(role):
    if role == "test" and not (R / "match.json").exists():
        raise RuntimeError("Complete development before the held-out replay.")
    return {i: rows(i) for i in ROLES[role]}


def pairs(y, h):
    # Each individual record has already passed the uninterrupted counter and finite-value gate.
    t = np.arange(K, len(y) - h)
    return y[t[:, None] + np.arange(-K, 1)].reshape(len(t), -1), y[t + h]


def score(y, lo, hi):
    hit = (y >= lo) & (y <= hi)
    w = hi - lo
    return hit, w, w + 2 / A * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def fit():
    """Fit the centres and tail radii on 0–2 and calibrate a pooled multiplier on 3–4."""
    train = data("fit")
    cat = lambda seq: np.concatenate(list(seq))
    y = cat(d[C["targets"]].values for d in train.values())
    mu = y.mean(0)
    sd = y.std(0)
    assert (sd > 0).all()
    model = {"mu": mu, "sd": sd, "by_h": {}}

    def stack(group, h):
        return map(
            cat,
            zip(
                *(pairs((d[C["targets"]].values - mu) / sd, h) for d in group.values())
            ),
        )

    for h in HS:
        x, y = stack(train, h)
        xc = x - x.mean(0)
        beta = np.linalg.solve(
            xc.T @ xc + C["ridge"] * np.eye(x.shape[1]), xc.T @ (y - y.mean(0))
        )
        intercept = y.mean(0) - x.mean(0) @ beta
        residual = y - (x @ beta + intercept)
        raw = np.quantile(residual, [A / 2, 1 - A / 2], axis=0) * np.array([[-1], [1]])
        model["by_h"][str(h)] = {
            "nfit": len(y),
            "beta": beta,
            "bias": intercept,
            "r": np.maximum(raw, C["eps"]),
            "clip": raw < C["eps"],
        }
    cal = data("cal")
    for h in HS:
        v = model["by_h"][str(h)]
        x, y = stack(cal, h)
        err = y - (x @ v["beta"] + v["bias"])
        z = np.sort(np.maximum(-err / v["r"][0], err / v["r"][1]).ravel())
        k = math.ceil((1 - A) * len(z))
        q = max(z[k - 1], C["eps"])
        v.update(
            ncal=len(z),
            rank=k,
            q=q,
            q_clip=z[k - 1] < C["eps"],
            coverage=(z <= q).mean(),
        )
    put("model.json", model)
    return read("model.json")


def track(center, y, r, q, h, targets, floor):
    """Return q, endpoint arrays and active projections by issue and policy.
    y[i] is label for issue i, first consumed by the update at i+h.
    """
    targets = np.asarray(targets)
    n = len(y)
    qv = np.empty((n, len(targets)))
    lo = np.empty((*qv.shape, 2))
    hi = np.empty_like(lo)
    flags = np.zeros(qv.shape, np.int8)
    low, high = np.log(C["guard"])
    base = math.log(q)
    u = np.full(len(targets), base)
    for i in range(n):
        if i >= h:
            j = i - h
            miss = ((y[j] < lo[j]) | (y[j] > hi[j])).mean(axis=1)
            u += C["eta"] * (miss - targets)
            flags[i] = (u > high).astype(np.int8) - (u < low).astype(np.int8)
            u = np.clip(u, low, high)
            project = floor & (u < base)
            flags[i, project] = 2
            u[project] = base
        qv[i] = np.where(u == base, q, np.exp(u))
        lo[i] = center[i] - qv[i, :, None] * r[0]
        hi[i] = center[i] + qv[i, :, None] * r[1]
    assert np.isfinite(qv).all()
    return qv, lo, hi, flags


def predict(d, model, h):
    v = model["by_h"][str(h)]
    x, y = pairs((d[C["targets"]].values - model["mu"]) / model["sd"], h)
    return x @ v["beta"] + v["bias"], y, np.array(v["r"]), v["q"]


def choose(grid, width, f):
    err = np.abs(width / f - 1)
    return grid[np.flatnonzero(err == err.min())[-1]]


def dev():
    """Select scalar targets and scale factors using pre-change widths on 5–6."""
    model = fit()
    grid = np.linspace(0, A, C["grid"])
    devset = data("dev")
    widths = []
    records = []
    for h in HS:
        per = []
        for i, d in devset.items():
            m, y, r, q = predict(d, model, h)
            qs, *_ = track(m, y, r, q, h, np.r_[A, grid], np.arange(1 + len(grid)) == 0)
            w = qs * r.sum() / 2
            mat = np.stack(
                [w[k - 4 * H - K : k - h - K].mean(0) for k in events(d.load_in.values)]
            )
            per.append(mat.mean(0))
            for j, row in enumerate(mat):
                records.append([i, h, j + 1, *row])
        widths.append(np.mean(per, 0))
    np.savez_compressed(B / "development.npz", rows=records)
    out = {}
    g = []
    for h, w in zip([0] + HS, [np.mean(widths, 0)] + widths):
        f = w[0]
        a = choose(grid, w[1:], f)
        out[str(h)] = {
            "alpha": a,
            "c": f / w[-1],
            "boundary": bool(a in (0, A)),
            "F": f,
            "U": w[-1],
            "T": w[1:][grid == a][0],
        }
        g.extend(
            {
                "h": h,
                "alpha": x,
                "F": f,
                "T": t,
                "gap": 100 * (t / f - 1),
                "selected": bool(a == x),
            }
            for x, t in zip(grid, w[1:])
        )
    table("grid.csv", g)
    put("match.json", out)


def replay(m, y, r, q, h, settings):
    global_, local = settings["0"], settings[str(h)]
    qs, _, _, flags = track(
        m,
        y,
        r,
        q,
        h,
        [A, A, global_["alpha"], local["alpha"]],
        np.array([False, True, False, False]),
    )
    u, f, t, th = qs.T
    Q = np.stack([u * 0 + q, u, f, t, u * global_["c"], th, u * local["c"]], 1)
    lo = m[:, None] - Q[:, :, None] * r[0]
    hi = m[:, None] + Q[:, :, None] * r[1]
    hit, width, is90 = score(y[:, None], lo, hi)
    assert np.isfinite(is90).all()
    return {
        "m": m,
        "y": y,
        "r": r,
        "q": Q,
        "lo": lo,
        "hi": hi,
        "hit": hit,
        "width": width,
        "is90": is90,
        "flags": flags,
    }


def evaluate():
    """Replay all scalar policies on held-out records, carrying state across switches."""
    model = read("model.json")
    for i, d in data("test").items():
        for h in HS:
            out = replay(*predict(d, model, h), h, read("match.json"))
            np.savez_compressed(
                B / f"{i}_{h}.npz",
                **out,
                seed=i,
                h=h,
                methods=M,
                sites=C["targets"],
                t=np.arange(K, len(d) - h),
                time=d.timestamp.values,
                load=d.load_in.values,
                intervention=d.intervention.values,
                pressure=d[C["targets"]].values,
            )
