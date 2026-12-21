"""Two-sided wind replay for S11.6. Development selects gains on records 5 and 6."""

import numpy as np
import pandas as pd

from . import native, predictors
from . import scalar as wt
from .native import args, engine, ptr

methods = ["AC", "MP"]
pol = "OXWP"
leads = wt.HS
gains = wt.C["gains"]
assert leads == [1, 2, 4, 8] and wt.ROLES == {
    "fit": [0, 1, 2],
    "cal": [3, 4],
    "dev": [5, 6],
    "test": [7, 8, 9],
}


def write(name, rows):
    d = pd.DataFrame(rows)
    if (
        d.empty
        or d.isna().any().any()
        or not np.isfinite(d.select_dtypes(include="number")).all().all()
    ):
        raise ValueError(f"Invalid values in {name}")
    wt.table(name + ".csv", d)
    return d


def record(i, model):
    """Return signed scores (issue, lead, sensor), ridge errors and switch indices."""
    if i >= 7 and not (wt.R / "selection.json").exists():
        raise RuntimeError("Select gains before testing.")
    d = wt.rows(i)
    T = len(d) - wt.K - 1
    a = np.zeros((T, 4, 2))
    data = {}
    for j, h in enumerate(leads):
        m, y, r, q = wt.predict(d, model, h)
        e = y - m
        a[: len(y), j] = e / np.where(e < 0, r[0], r[1])
        data[h] = (e, r, q)
        if i >= 7:
            with np.load(wt.B / f"{i}_{h}.npz") as ref:
                for k, w in [("m", m), ("y", y), ("r", r)]:
                    np.testing.assert_allclose(ref[k], w, atol=1e-12)
                np.testing.assert_array_equal(ref["q"][:, 0], np.full(len(e), q))
    assert T + 256 < 8192
    return a, data, wt.events(d.load_in.to_numpy()) - wt.K


def forecast(a, hist, pars):
    T = len(a)

    def ac(x):
        out = np.empty((4, 1, len(x), 2))
        buf = args(hist, x[None], out, np.empty((1, len(x), 2, 5)))
        for j, h in enumerate(leads):
            engine()(1, len(x), 2, h, j, 1, *ptr(buf))
            out[j] = buf[-1][..., 0]
        return out[:, 0]

    ac0 = ac(a)
    mp0 = np.stack(predictors.casts(hist, leads, a[None], pars)[1])[:, 0]
    # All missing terminal labels may change arbitrarily without changing a single forecast.
    b = a.copy()
    for j, h in enumerate(leads):
        b[T - h + 1 :, j] = 1e5
    np.testing.assert_array_equal(ac0, ac(b))
    np.testing.assert_array_equal(
        mp0, np.stack(predictors.casts(hist, leads, b[None], pars)[1])[:, 0]
    )
    return ac0, mp0


def policies(hist, d, x, data, h, rule, rho):
    """Return coverage, width and score by issue and policy, averaging both sensors."""
    j = leads.index(h)
    e, r, q = data[h]
    n = len(e)

    def ctl(f):
        return native.ctrl(
            hist[:, j], x[None, :n, j], d[j, None, :n], h, f, rule=rule, rho=rho
        )[0, :, :, :2]

    X = ctl(0)
    P = ctl(q)
    off = np.broadcast_to([-q, q], X.shape)
    W = np.stack([np.minimum(-q, X[..., 0]), np.maximum(q, X[..., 1])], -1)
    u = np.stack([off, X, W, P], 2)
    bounds = u * np.where(u < 0, r[0][None, :, None, None], r[1][None, :, None, None])
    L, U = np.moveaxis(bounds, -1, 0)
    hit, w, score = wt.score(e[..., None], L, U)
    assert (
        (U >= L).all()
        and (hit[..., 2:] >= hit[..., 0, None]).all()
        and (hit[..., 2] >= hit[..., 1]).all()
    )
    return np.stack([hit, w, score], -1).mean(1)


def dev(model, hist, pars):
    """Minimize worst absolute coverage error over leads 4 and 8 on records 5–6."""
    rows = []
    for i in wt.ROLES["dev"]:
        x, data, _ = record(i, model)
        for m, d in enumerate(forecast(x, hist, pars)):
            for rule in "RB":
                for rho in gains:
                    for h in [4, 8]:
                        cx, w, score = policies(hist, d, x, data, h, rule, rho)[
                            :, 1
                        ].mean(0)
                        rows.append(
                            {
                                "record": i,
                                "method": methods[m],
                                "rule": rule,
                                "rho": rho,
                                "h": h,
                                "X": cx,
                                "width": w,
                                "IS": score,
                            }
                        )
    df = write("wp6_development", rows)
    selected = {}
    for (m, r), sub in df.groupby(["method", "rule"]):
        tab = sub.groupby(["rho", "h"]).mean(numeric_only=True).reset_index()
        options = [
            (abs(z.X - 0.9).max(), z.IS.mean(), rho) for rho, z in tab.groupby("rho")
        ]
        selected[m + r] = float(min(options)[2])

    wt.put(
        "selection.json",
        {
            "calibration_history": "last 256 common fully verified issues, record 4",
            "selection": selected,
        },
    )


def summarize(a):
    row = {}
    for j, k in enumerate(pol):
        row.update({k: 100 * a[j, 0], "w" + k: a[j, 1], "IS" + k: a[j, 2]})
    return dict(
        **row, N=row["P"] - row["X"], G=row["W"] - row["X"], Psi=row["P"] - row["W"]
    )


def test(model, hist, pars):
    rows = []
    cfg = wt.read("selection.json")["selection"]
    for i in wt.ROLES["test"]:
        x, data, events = record(i, model)
        assert len(events) == 9
        for m, d in enumerate(forecast(x, hist, pars)):
            for rule in "RB":
                for mode, rho in [
                    ("selected", cfg[methods[m] + rule]),
                    ("high", wt.C["high_gain"]),
                ]:
                    for h in leads:
                        a = policies(hist, d, x, data, h, rule, rho)
                        z = {
                            "record": i,
                            "method": methods[m],
                            "rule": rule,
                            "mode": mode,
                            "rho": rho,
                            "h": h,
                        }
                        for j, k in enumerate(events, 1):
                            cuts = [k - 32, k - h, k, k + h, k + 40, k + 64]
                            for phase, t, u in zip(
                                ["before", "bridging", "onset", "transition", "late"],
                                cuts,
                                cuts[1:],
                            ):
                                rows.append(
                                    dict(
                                        **z,
                                        event=j,
                                        phase=phase,
                                        n=u - t,
                                        **summarize(a[t:u].mean(0)),
                                    )
                                )
                        rows.append(
                            dict(
                                **z,
                                event=0,
                                phase="full",
                                n=len(a),
                                **summarize(a.mean(0)),
                            )
                        )
    df = write("wp6_event_detail", rows)
    keys = ["method", "rule", "mode", "rho", "phase"]
    rec = (
        df.drop(columns=["event"])
        .groupby([*keys, "record", "h"], as_index=False)
        .mean()
    )
    write("wp6_records", rec)
    steps = rec.drop(columns=["record"]).groupby(keys + ["h"], as_index=False).mean()
    group = steps.drop(columns=["h"]).groupby(keys, as_index=False).mean()
    group["h"] = "equal"
    write("wp6_windtunnel_twosided", pd.concat([steps, group], ignore_index=True))
    old = pd.read_csv(wt.R / "summary.csv", dtype={"level": str})
    s = old[(old.method == "O") & (old.axis == "all") & (old["mask"] == "all")].iloc[0]
    for name, key in zip(
        ["before", "bridging", "onset", "transition", "late", "full"],
        ["pre", "bridge", "early", "transition", "late", "total"],
    ):
        for col, suffix, k in [("O", "C", 100), ("wO", "W", 1), ("ISO", "I", 1)]:
            np.testing.assert_allclose(
                group[group.phase == name][col],
                k * s[key + "_" + suffix],
                atol=1e-10,
                rtol=0,
            )

    return export(group)


def export(group):
    """Select equal-lead onset estimates in the printed row order."""
    table = group[group.phase == "onset"][
        [
            "method",
            "rule",
            "rho",
            "O",
            "X",
            "W",
            "P",
            "G",
            "Psi",
            "N",
            "wX",
            "wW",
            "wP",
            "ISX",
            "ISW",
            "ISP",
        ]
    ]
    table = table.sort_values(
        ["method", "rule", "rho"], ascending=[True, False, True]
    ).reset_index(drop=True)
    wt.table("table_S31.csv", table)
    return table


def run():
    model = wt.read("model.json")
    cal, _, _ = record(4, model)
    hist = cal[: len(cal) - 7][-256:].copy()
    pars = predictors.fit(hist, leads)
    dev(model, hist, pars)
    return test(model, hist, pars)
