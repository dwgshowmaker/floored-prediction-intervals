"""Aggregate within switch, record and lead for Table S13."""

import numpy as np
import pandas as pd

from . import scalar
from .scalar import HS, ROLES, C, H, K, M, events, read, table


def clock(t, h, time):
    g = np.r_[0, np.cumsum(np.diff(time) > C["gap"])]
    return g[t + h] == g[t - K]


def local(hit, mask, tm, k, h):
    # hit and mask: 64 issue rows, beginning at the event.
    w = np.lib.stride_tricks.sliding_window_view(np.where(mask, hit, np.nan), H).mean(
        -1
    )
    late = w[5 * H :]
    valid = np.isfinite(late)
    low = late < C["low"]
    zeros = np.flatnonzero(~np.r_[False, low, False])
    pairs = np.isfinite(w[H:] + w[:-H])
    ok = np.flatnonzero((w[H:] >= C["recover"]) & (w[:-H] >= C["recover"]))
    n = ok[0] + 2 * H if len(ok) else np.nan
    return {
        "windows": valid.sum(),
        "worst": np.nanmin(late) if valid.any() else np.nan,
        "low": low.sum() / valid.sum() if valid.any() else np.nan,
        "run": np.diff(zeros).max() - 1 if valid.any() else np.nan,
        "pairs": pairs.sum(),
        "first": float(n == 2 * H) if pairs[0] else np.nan,
        "cens": float(not len(ok)) if pairs.any() else np.nan,
        "steps": n,
        "seconds": tm[k + n - 1] - tm[k] if len(ok) else np.nan,
        "verified": tm[k + n - 1 + h] - tm[k] if len(ok) else np.nan,
    }


def phase(key, inds, metrics):
    out = {key + "_n": len(inds)}
    for label, arr in metrics.items():
        out[key + "_" + label] = arr[inds].mean() if len(inds) else np.nan
    return out


def units():
    ev = []
    full = []
    delays = []
    flags = []
    for seed in ROLES["test"]:
        for h in HS:
            z = dict(np.load(scalar.B / f"{seed}_{h}.npz"))
            t, tm, x = z["t"], z["time"], z["load"]
            a = events(x)
            for maskname, mask in [
                ("all", np.ones(len(t), bool)),
                ("short", clock(t, h, tm)),
            ]:
                delay = tm[t[mask] + h] - tm[t[mask]]
                delays.append(
                    {
                        "mask": maskname,
                        "seed": seed,
                        "h": h,
                        "n": len(delay),
                        "p05": np.quantile(delay, 0.05),
                        "median": np.median(delay),
                        "p95": np.quantile(delay, 0.95),
                        "maximum": delay.max(),
                    }
                )
                for j, name in enumerate(M):
                    uid = {"mask": maskname, "seed": seed, "h": h, "method": name}
                    if maskname == "all" and name in ["U", "F", "T", "Th"]:
                        f = z["flags"][:, ["U", "F", "T", "Th"].index(name)]
                        flags.append(
                            dict(
                                **uid,
                                n=len(t) - h,
                                project=(f == 2).sum(),
                                lower=(f == -1).sum(),
                                upper=(f == 1).sum(),
                            )
                        )
                    for site, col in [("both", slice(None)), ("up", 0), ("down", 1)]:
                        key = dict(**uid, site=site)
                        metrics = {
                            label: z[k][:, j, col]
                            for label, k in zip("CWI", ["hit", "width", "is90"])
                        }
                        full.append(
                            dict(**key, **phase("total", np.flatnonzero(mask), metrics))
                        )
                        for e, (k, r) in enumerate(zip(a, np.r_[a[1:], len(tm)])):
                            assert k - 4 * H >= K and k + 8 * H - 1 + h < r
                            item = dict(
                                **key,
                                event=e + 1,
                                direction="rise" if x[k] > x[k - 1] else "fall",
                            )
                            cuts = [k - 4 * H, k - h, k, k + h, k + 5 * H, k + 8 * H]
                            for tag, l, u in zip(
                                [
                                    "pre",
                                    "bridge",
                                    "early",
                                    "transition",
                                    "late",
                                    "platform",
                                ],
                                cuts[:-1] + [k],
                                cuts[1:] + [r - h],
                            ):
                                ix = np.arange(l - K, u - K)
                                item.update(phase(tag, ix[mask[ix]], metrics))
                            if site == "both":
                                sl = slice(k - K, k - K + 8 * H)
                                item.update(
                                    local(metrics["C"][sl].mean(1), mask[sl], tm, k, h)
                                )
                            ev.append(item)
    return pd.DataFrame(ev), pd.DataFrame(full), delays, flags


def summarize(ev, full):
    keys = ["mask", "seed", "h", "site", "method"]

    def group(df, k):
        return df.groupby(k, sort=False, as_index=False).mean(numeric_only=True)

    cells = group(ev, keys).drop(columns="event").merge(full, on=keys, validate="1:1")
    dr = group(ev, keys + ["direction"]).drop(columns="event")
    for suffix in ["n", "C", "W", "I"]:
        dr["total_" + suffix] = dr["platform_" + suffix]
    pieces = []
    for axis, ds in [
        ("all", {"all": cells[cells.site == "both"]}),
        ("lead", {str(h): cells[(cells.h == h) & (cells.site == "both")] for h in HS}),
        (
            "record",
            {
                str(i): cells[(cells.seed == i) & (cells.site == "both")]
                for i in ROLES["test"]
            },
        ),
        (
            "omit",
            {
                str(i): cells[(cells.seed != i) & (cells.site == "both")]
                for i in ROLES["test"]
            },
        ),
        ("site", {s: cells[cells.site == s] for s in ["up", "down"]}),
        (
            "direction",
            {
                s: dr[(dr.direction == s) & (dr.site == "both")]
                for s in ["rise", "fall"]
            },
        ),
    ]:
        for name, part in ds.items():
            a = group(
                group(part.drop(columns=["h"]), ["mask", "method", "seed"]).drop(
                    columns="seed"
                ),
                ["mask", "method"],
            )
            a["axis"] = axis
            a["level"] = name
            pieces.append(a)
    df = pd.concat(pieces, ignore_index=True)
    for phase_name in ["pre", "bridge", "early", "transition", "late", "total"]:
        df[phase_name + "_gap_pp"] = 100 * (df[phase_name + "_C"] - 0.9)
    df["ratio"] = df.early_W / df.pre_W
    df["units"] = "standardized"
    raw = df[df.axis == "site"].copy()
    for col in raw.columns:
        if col.endswith(("_W", "_I")):
            raw[col] *= raw.level.map(
                dict(zip(["up", "down"], read("model.json")["sd"]))
            )
    raw["units"] = "instrument"
    df = pd.concat([df, raw], ignore_index=True)
    index = ["mask", "axis", "level", "units"]
    fx = df[df.method == "F"].set_index(index)
    f = fx.loc[pd.MultiIndex.from_frame(df[index])].reset_index(drop=True)
    df["budget_pct"] = 100 * (df.pre_W / f.pre_W - 1)
    df["early_pp"] = 100 * (f.early_C - df.early_C)
    df["score_diff"] = df.total_I - f.total_I
    df["width_diff"] = df.late_W - f.late_W
    df["score_pct"] = 100 * (1 - f.total_I / df.total_I)
    df["save_pct"] = 100 * (1 - f.late_W / df.late_W)
    assert not np.isinf(df.select_dtypes("number")).any().any()
    return df, cells


def run():
    ev, full, delays, flags = units()
    df, cells = summarize(ev, full)
    cols = [
        "mask",
        "axis",
        "level",
        "units",
        "method",
        "budget_pct",
        "early_pp",
        "score_diff",
        "width_diff",
        "score_pct",
        "save_pct",
    ]
    outputs = {
        "event_metrics": ev,
        "record_lead": cells,
        "delay": delays,
        "updates": flags,
        "summary": df,
        "effects": df[cols],
    }
    for key, v in outputs.items():
        table(key + ".csv", v)

    return export(df)


def export(df):
    """Select the both-sensor, all-record rows, retaining full precision."""
    selected = df[
        (df.axis == "all") & (df["mask"] == "all") & (df.units == "standardized")
    ]
    data = selected.set_index("method").loc[M].reset_index()
    result = pd.DataFrame(
        {
            "method": data.method,
            "pre_width": data.pre_W,
            "gap": data.budget_pct,
            "onset": 100 * data.early_C,
            "score": data.total_I,
            "late": 100 * data.late_C,
            "overall": 100 * data.total_C,
            "worst": 100 * data.worst,
        }
    )
    table("table_S13.csv", result)
    return result
