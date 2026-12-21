"""N37 paired inference. Inputs are sealed block summaries, never forecast streams.

Run via the stage driver after its lock check. Only twelve rows in tests.csv
belong to the Holm family. Other intervals are pointwise, including sensitivity.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scripts.locations import RUNS, ROOT, folder


RUN = RUNS / "N37"
OUT = folder("N37")
LEADS = (1, 4, 8, 16)
HISTORIES = ("S", "L", "D")
METHODS = ("AC", "MP")
BRANCHES = (0, -4, 4, -8, 8, -16, 16)
POLICIES = ("O", "X", "W", "P")
PANELS, FAMILIES, BLOCK, SITES = 5, 160, 16, 64


def read_blocks():
    """Return family means over valid issues and sums by issue across families.

    First axes are branch, history, method. Last axis holds O/X/W/P/C10/C01
    coverage in percent, four mean widths and four mean outside distances in SD.
    Never include padded issue slots. Keep both analysis windows paired.
    """
    head = (len(BRANCHES), len(HISTORIES), len(METHODS))
    data = {}
    timeline = {}
    for h in LEADS:
        timeline[h] = np.zeros((*head, h, 14))
        for window in ("early", "common8") if h >= 8 else ("early",):
            data[window, h] = np.empty((*head, PANELS, FAMILIES, 14))
    for i in range(0, FAMILIES, BLOCK):
        for p in range(PANELS):
            with np.load(RUN / f"b{i:03d}_p{p}.npz", allow_pickle=False) as f:
                hits, width, dist = (f[k] for k in ("hits", "width", "dist"))
            shape = (*head, len(LEADS), BLOCK, max(LEADS))
            assert hits.shape == (*shape, 6) and hits.dtype == np.uint8
            assert width.shape == dist.shape == (*shape, 4)
            for j, h in enumerate(LEADS):
                a, w, d = (v[:, :, :, j, :, :h, :] for v in (hits, width, dist))
                assert np.all(a <= SITES) and w.min() >= 0 and d.min() >= 0
                assert np.isfinite(w).all() and np.isfinite(d).all()
                assert np.all(a[..., 2] >= np.maximum(a[..., 0], a[..., 1]))
                assert np.all(a[..., 3:] >= a[..., :1])
                # At onset the selector for bridge feedback cannot matter yet.
                np.testing.assert_array_equal(a[..., 0, 4], a[..., 0, 3])
                np.testing.assert_array_equal(a[..., 0, 5], a[..., 0, 2])
                v = np.concatenate([a.astype(float) * (100 / SITES), w, d], axis=-1)
                timeline[h] += v.sum(axis=3)
                data["early", h][..., p, i : i + BLOCK, :] = v.mean(axis=-2)
                if h >= 8:
                    data["common8", h][..., p, i : i + BLOCK, :] = v[..., :8, :].mean(axis=-2)
    for values in timeline.values():
        values /= PANELS * FAMILIES
    return data, timeline


def draws(cfg):
    """One common pair of multinomial weight matrices for the entire study."""
    rng = np.random.default_rng(cfg["bootstrap_key"])
    return tuple(rng.multinomial(k, [1 / k] * k, cfg["reps"]) / k for k in (PANELS, FAMILIES))


def branch(a, ramp, sign):
    if ramp == 0:
        return a[0]
    if sign:
        return a[BRANCHES.index(sign * ramp)]
    return (a[BRANCHES.index(-ramp)] + a[BRANCHES.index(ramp)]) / 2


def effects(a):
    _, x, w, p, c10, c01 = np.moveaxis(a[..., :6], -1, 0)
    return dict(
        N=p - x,
        G=w - x,
        Psi=p - w,
        C00=w,
        C10=c10,
        C01=c01,
        C11=p,
        interaction=p - c10 - c01 + w,
        pre=c10 - w,
        bridge=p - c10,
        bridgeFirst=c01 - w,
        preLast=p - c01,
    )


def lead_order(data, window, ramp, sign):
    """Return D for all history, method, panel, family pairs."""

    def net(h):
        a = branch(data[window, h], ramp, sign)
        return a[..., 3] - a[..., 1]

    return net(16) - net(8)


def paired_vectors(data, window, sign):
    d0, d4, d8, d16 = (lead_order(data, window, r, sign) for r in (0, 4, 8, 16))
    duration = (d16 - d0) - (d4 - d0)
    return {
        "T1": duration[0],
        "T2": duration[1],
        "T3": duration[1] - duration[0],
        "T4": d8[1] - d8[0],
        "T5": d0[1] - d0[0],
        "T6": (d8 - d0)[1] - (d8 - d0)[0],
    }


def holm(values):
    order = np.argsort(values)
    out = np.empty(len(order))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(order), 0, -1))
    )
    return out


def inference(data, cfg, weights):
    p, f = weights
    tests, sensitivity = [], []
    for window in ("early", "common8"):
        for sign in (0, -1, 1):
            contrasts = paired_vectors(data, window, sign)
            for m, method in enumerate(METHODS):
                for key, matrix in contrasts.items():
                    x = matrix[m]
                    v = x.mean()
                    ds = ((f @ x.T) * p).sum(1)
                    lo, hi = np.percentile(ds, [2.5, 97.5])
                    base = dict(method=method, id=key, pp=v, lo=lo, hi=hi)
                    sensitivity.append(dict(**base, window=window, sign=sign))
                    if window != "early" or sign:
                        continue
                    panel = x.mean(1)
                    raw = (1 + np.sum(abs(ds - v) >= abs(v))) / (len(ds) + 1)
                    valid = np.ptp(ds) > 1e-12
                    row = dict(
                        **base,
                        raw=raw,
                        input=raw if valid else 1.0,
                        votes=np.sum(panel * np.sign(v) > 0),
                        valid=valid,
                        practical=abs(v) >= cfg["practical"],
                    )
                    for j, value in enumerate(panel):
                        row[f"p{j}"] = value
                        row[f"omit{j}"] = (panel.sum() - value) / (PANELS - 1)
                    row["panelLo"], row["panelHi"] = np.percentile(p @ panel, [2.5, 97.5])
                    row["trackLo"], row["trackHi"] = np.percentile(f @ x.mean(0), [2.5, 97.5])
                    tests.append(row)
    table = pd.DataFrame(tests)
    assert len(table) == 12 and len(sensitivity) == 72
    table["holm"] = holm(table["input"])
    table["passed"] = table.valid & (table.holm <= cfg["level"]) & (table.votes >= cfg["votes"])
    return {"tests": table, "sensitivity": pd.DataFrame(sensitivity)}


def with_intervals(rows, crossed):
    """Vectorize descriptive intervals in batches, reusing paired draws."""
    columns = list(rows[0][1])
    vectors = np.stack([list(stats.values()) for _, stats in rows])
    assert vectors.shape == (len(rows), len(columns), PANELS, FAMILIES)
    means = vectors.mean(axis=(-2, -1))
    flat = vectors.reshape(-1, PANELS * FAMILIES)
    ci = np.empty((len(flat), 2))
    for i in range(0, len(flat), 128):
        chunk = flat[i : i + 128]
        ci[i : i + len(chunk)] = np.percentile(chunk @ crossed.T, [2.5, 97.5], axis=1).T
    ci = ci.reshape(len(rows), len(columns), 2)
    table = pd.DataFrame([key for key, _ in rows])
    for j, col in enumerate(columns):
        table[col] = means[:, j]
        table[col + "Lo"] = ci[:, j, 0]
        table[col + "Hi"] = ci[:, j, 1]
    return table


def descriptive(data, timeline, weights):
    absolute, pairs, orders, line = [], [], [], []
    for ramp in (0, 4, 8, 16):
        for sign in (0, -1, 1) if ramp else (0,):
            for k, history in enumerate(HISTORIES):
                for m, method in enumerate(METHODS):
                    key = dict(method=method, history=history, ramp=ramp, sign=sign)
                    for h in LEADS:
                        a = branch(timeline[h], ramp, sign)[k, m]
                        for t, rec in enumerate(a):
                            row = dict(**key, h=h, t=t, **effects(rec))
                            for j, policy in enumerate(POLICIES):
                                row[policy] = rec[j]
                                row[policy + "width"] = rec[6 + j]
                                row[policy + "dist"] = rec[10 + j]
                                row[policy + "score"] = rec[6 + j] + 20 * rec[10 + j]
                            line.append(row)
                    for window in ("early", "common8"):
                        idx = dict(**key, window=window)
                        z = {}
                        for h in LEADS if window == "early" else (8, 16):
                            a = branch(data[window, h], ramp, sign)[k, m]
                            ref = effects(data[window, h][0, k, m])
                            z[h] = effects(a)
                            z[h].update(
                                Q=z[h]["N"] - ref["N"],
                                dG=z[h]["G"] - ref["G"],
                                dPsi=z[h]["Psi"] - ref["Psi"],
                            )
                            pairs.append((dict(**idx, h=h), z[h]))
                            for j, policy in enumerate(POLICIES):
                                width, dist = a[..., 6 + j], a[..., 10 + j]
                                absolute.append(
                                    (
                                        dict(**idx, h=h, policy=policy),
                                        dict(
                                            coverage=a[..., j],
                                            width=width,
                                            dist=dist,
                                            score=width + 20 * dist,
                                        ),
                                    )
                                )
                        fields = {
                            "D": "N",
                            "Z": "Q",
                            "DG": "G",
                            "ZG": "dG",
                            "DPsi": "Psi",
                            "ZPsi": "dPsi",
                        }
                        orders.append((idx, {col: z[16][v] - z[8][v] for col, v in fields.items()}))
    p, f = weights
    crossed = (p[:, :, None] * f[:, None, :]).reshape(len(p), -1)
    return dict(
        absolute=with_intervals(absolute, crossed),
        effects=with_intervals(pairs, crossed),
        contrast=with_intervals(orders, crossed),
        timeline=pd.DataFrame(line),
    )


def main():
    cfg = yaml.safe_load((ROOT / "configs/nova37.yaml").read_bytes())
    # The packed array format has no axis labels. Refuse a mismatched protocol.
    assert tuple(cfg["branches"]) == BRANCHES and tuple(cfg["h"]) == LEADS
    assert tuple(cfg["history"]) == HISTORIES and tuple(cfg["methods"]) == METHODS
    assert (cfg["panels"], cfg["n"], cfg["block"]) == (PANELS, FAMILIES, BLOCK)
    data, timeline = read_blocks()
    weights = draws(cfg)
    tables = inference(data, cfg, weights)
    tables.update(descriptive(data, timeline, weights))
    for key, table in tables.items():
        assert np.isfinite(table.select_dtypes(include="number")).all().all()
        table.to_csv(OUT / f"{key}.csv", index=False)


if __name__ == "__main__":
    main()
