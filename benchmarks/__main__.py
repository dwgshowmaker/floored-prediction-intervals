"""Crossed bootstrap analyses of the frozen trial summaries (S5–S7, S11.7)."""

import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def protocol(stage):
    return yaml.safe_load((CONFIG / f"nova{stage}.yaml").read_text("utf8"))


# Evaluation systems in their original bootstrap-stream order.
SYSTEMS = {
    "rossler": {"mesh": 1, "H": [5, 14, 27, 54]},
    "two": {"mesh": 8, "H": [1, 3, 6, 12]},
    "ks": {"mesh": 64, "H": [1, 4, 8, 16]},
}
c = protocol(31)


def pvalue(obs, dr, b):
    return (1 + np.count_nonzero(dr - obs >= obs - b)) / (len(dr) + 1)


def holm(p):
    rank = np.argsort(p)
    out = np.empty(len(p))
    out[rank] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[rank] * np.arange(len(p), 0, -1))
    )
    return out


def interval(v):
    return np.percentile(v, [2.5, 97.5])


def gap(x, y):
    return 100 * (x / y - 1)


def match(lo, hi):
    return bool(-c["match_pct"] <= lo <= hi <= c["match_pct"])


def support(pan, b):
    return int(np.sum(pan > b))


def draw(i):
    rng = np.random.default_rng(c["bootstrap_root"] + i)
    return [
        rng.multinomial(n, np.full(n, 1 / n), c["bootstrap"]) / n
        for n in (5, c["eval"], c["eval"])
    ]


def local(hit, H, J):
    a = np.cumsum(np.pad(hit[:, :, 3 * H :], ((0, 0), (0, 0), (1, 0))), axis=-1)
    w = (a[:, :, H:] - a[:, :, :-H]) / (H * J)
    z = w[:, :, 2 * H :]
    ok = (w[:, :, H:] >= c["guard"]) & (w[:, :, :-H] >= c["guard"])
    return np.stack(
        [
            z.min(-1),
            (z < c["low"]).mean(-1),
            np.where(ok.any(-1), ok.argmax(-1) + 2 * H, 9 * H + 1),
            ~ok.any(-1),
        ],
        -1,
    )


def masks(h, H):
    t = np.arange(12 * H)
    return [
        t >= 0,
        t + h <= 3 * H,
        (t < 3 * H) & (t + h > 3 * H),
        (t >= 3 * H) & (t < 3 * H + h),
        (t >= 3 * H + h) & (t < 5 * H),
        t >= 5 * H,
    ]


def pval(v, b, two):
    if not np.isfinite(b).all() or np.ptp(b) < 1e-12:
        return 1.0
    return (1 + np.sum(abs(b - v) >= abs(v) if two else b - v >= v)) / (len(b) + 1)


def inputs(r, s, g):
    records = []
    for p in range(5):
        with (
            np.load(r / f"{s}_periodic_{p}.npz") as a,
            np.load(r / f"{s}_breach_{p}.npz") as b,
        ):
            records.append(
                np.stack(
                    [
                        np.concatenate(
                            [
                                a["direct" + str(h)][:, :, 0],
                                b["direct" + str(h)].reshape(4, c["eval"], 12),
                                local(b["hits" + str(h)][:4], max(g["H"]), g["mesh"]),
                            ],
                            -1,
                        )
                        for h in g["H"]
                    ]
                )
            )
    return np.stack(records)  # panel,h,method,trajectory,19 metrics


metrics = [
    "periodic_C",
    "periodic_W",
    "periodic_S",
    "breach_C",
    "breach_W",
    "breach_S",
    "pre_C",
    "pre_W",
    "pre_S",
    "on_C",
    "on_W",
    "on_S",
    "post_C",
    "post_W",
    "post_S",
    "worst",
    "low",
    "delay",
    "fail",
]


def scalar(r):
    tests = []
    panels = []
    comp = []
    absolute = []
    for i, (s, g) in enumerate(SYSTEMS.items()):
        raw = inputs(r, s, g)
        A, P, B = draw(i)

        def boot(Y):
            return (A * (Y[1] @ Y[0].T)).sum(1)

        for j, h in enumerate(g["H"] + [0]):
            v = raw[:, j] if h else raw.mean(1)
            values = []
            for m, name in enumerate(c["methods"]):
                x = v[:, m]
                mu = x.mean((0, 1))
                absolute.append(
                    dict(
                        system=s,
                        h=h,
                        method=name,
                        **dict(zip(metrics, mu)),
                        score=(mu[2] + mu[5]) / 2,
                        on_pre=mu[10] / mu[7],
                    )
                )
                # pre_W, on_C, composite score, post_W
                u = x[:, :, [7, 9, 2, 5, 13]]
                z = np.stack(
                    [boot((u[:, :, k], P if k == 2 else B)) for k in range(5)], 1
                )

                def fields(y):
                    return np.stack(
                        [y[:, 0], y[:, 1], (y[:, 2] + y[:, 3]) / 2, y[:, 4]], 1
                    )

                values.append(fields(np.vstack([u.mean((0, 1)), u.mean(1), z])))
            f = values[0]
            for m, method in enumerate(c["methods"][1:], 1):
                y = values[m]
                effects = dict(
                    gap=gap(y[:, 0], f[:, 0]),
                    C=100 * (f[:, 1] - y[:, 1]),
                    S=y[:, 2] - f[:, 2],
                    W=y[:, 3] - f[:, 3],
                    saving=-gap(f[:, 3], y[:, 3]),
                )
                row = dict(system=s, h=h, method=method)
                for k, val in effects.items():
                    row[k] = val[0]
                    row[k + "_lo"], row[k + "_hi"] = interval(val[6:])
                row["matched"] = match(row["gap_lo"], row["gap_hi"])
                comp.append(row)
                if h or method != "T":
                    continue
                for p in range(5):
                    panels.append(
                        dict(
                            system=s,
                            panel=p,
                            **{k: val[p + 1] for k, val in effects.items()},
                        )
                    )
                for k, b in [("C", c["margin_pp"]), ("S", 0), ("W", 0)]:
                    x = effects[k]
                    tests.append(
                        dict(
                            system=s,
                            endpoint=k,
                            boundary=b,
                            estimate=x[0],
                            lo=row[k + "_lo"],
                            hi=row[k + "_hi"],
                            p=pvalue(x[0], x[6:], b),
                            agree=support(x[1:6], b),
                            matched=row["matched"],
                        )
                    )

    t = pd.DataFrame(tests)
    assert len(t) == 9
    t["holm"] = holm(t.p)
    t["passed"] = t.matched & (t.agree >= c["agree"]) & (t.holm <= c["fwer"])
    t["joint"] = t.system.map(t[t.endpoint != "W"].groupby("system").passed.all())

    ab = pd.DataFrame(absolute)
    sel = ab[(ab.h == 0) & (ab.method.isin(["F", "T"]))]
    out_a = []
    out_b = []
    for row in comp:
        if row["h"] or row["method"] != "T":
            continue
        s = row["system"]
        f, t = [sel[(sel.system == s) & (sel.method == x)].iloc[0] for x in ("F", "T")]
        out_a.append(
            [
                s,
                row["gap"],
                row["gap_lo"],
                row["gap_hi"],
                100 * f.on_C,
                100 * t.on_C,
                f.score,
                t.score,
                row["saving"],
            ]
        )
        out_b.append(
            [
                s,
                100 * f.worst,
                100 * t.worst,
                f.delay,
                t.delay,
                100 * f.fail,
                100 * t.fail,
            ]
        )
    return dict(
        S10a=pd.DataFrame(
            out_a, columns="system gap lo hi C_F C_T IS_F IS_T saving".split()
        ),
        S10b=pd.DataFrame(
            out_b,
            columns="system worst_F worst_T steps_F steps_T failed_F failed_T".split(),
        ),
        S10c=pd.DataFrame(tests).assign(holm=holm([d["p"] for d in tests]))[
            ["system", "endpoint", "estimate", "lo", "hi", "p", "holm", "agree"]
        ],
    )


def unpack(d, law, J, H, hs):
    hits = d["hit"]
    metrics = {}
    for k, stage in enumerate(
        ["periodic"]
        if law == "periodic"
        else ["breach", "pre", "bridge", "early", "transition", "post"]
    ):
        for j, h in enumerate(hs):
            sel = masks(h, H)[k]
            size = sel.sum()
            if not size:
                v = np.full((*hits[:, j].shape[:-1], 6), np.nan)
            else:
                w, dist, left, right = np.moveaxis(d["parts"][:, j, :, k] / size, -1, 0)
                cov = hits[:, j][:, :, sel].mean(-1) / J
                np.testing.assert_allclose(cov, 1 - left - right, atol=1e-12)
                v = np.stack([cov, w, w + 20 * dist, 20 * dist, left, right], -1)
            for l, col in enumerate(["C", "W", "IS", "pen", "left", "right"]):
                metrics.setdefault(stage + "_" + col, []).append(v[..., l])
    if law == "breach":
        for j, h in enumerate(hs):
            loc = local(hits[:, j], H, J)
            for i, k in enumerate(["worst", "low", "delay", "fail"]):
                metrics.setdefault(k, []).append(loc[..., i])
    return {k: np.stack(v, 1) for k, v in metrics.items()}


def online(r):
    cfg = protocol(34)
    tests = []
    absolute = []
    exts = ["AC", "MP", "DA", "SA"]
    for i, (s, g) in enumerate(SYSTEMS.items()):
        hs = g["H"]
        H = max(hs)
        groups = []
        for p in range(5):
            a = {}
            for law in ["periodic", "breach"]:
                with np.load(r / f"{s}_{p}_{law}.npz", allow_pickle=False) as raw:
                    names = list(raw["names"])
                    keep = [
                        i
                        for i, m in enumerate(names)
                        if m
                        in [
                            "F",
                            "Roll+",
                            "AC",
                            "MP",
                            "DA",
                            "SA",
                            "AC+",
                            "MP+",
                            "AC*G",
                            "MP*G",
                        ]
                    ]
                    names = [names[i] for i in keep]
                    d = {k: raw[k][keep] for k in ["hit", "parts"]}
                a.update(unpack(d, law, g["mesh"], H, hs))
            groups.append(a)
        data = {k: np.stack([a[k] for a in groups]) for k in a}
        rng = np.random.default_rng(cfg["bootstrap_root"] + i)
        P, L, B = [
            rng.multinomial(k, np.full(k, 1 / k), 10000) / k
            for k in [5, cfg["eval"], cfg["eval"]]
        ]

        @lru_cache(128)
        def sample(m, k, j=0, mode=0):
            v = data[k][:, names.index(m)]
            y = v.mean(1) if not j else v[:, j - 1]
            if mode == 1:
                return P @ y.mean(1)
            if mode == 2:
                return B @ y.mean(0)
            return np.r_[
                y.mean(),
                y.mean(1),
                (((L if k.startswith("periodic") else B) @ y.T) * P).sum(1),
            ]

        def score(m):
            return (sample(m, "periodic_IS") + sample(m, "breach_IS")) / 2

        for m in ["F", "Roll+", *exts]:
            absolute.append(
                [
                    s,
                    m,
                    100 * sample(m, "early_C")[0],
                    score(m)[0],
                    100 * sample(m, "post_C")[0],
                    100 * sample(m, "worst")[0],
                    sample(m, "pre_W")[0],
                ]
            )
        for m in exts:
            for family, x, y in [
                ("A", "F", m),
                ("B1", m + "+", m),
                ("B2", m + "+", m + "*G"),
            ]:
                if family != "A" and m not in exts[:2]:
                    continue
                ratio = 100 * (sample(y, "pre_W") / sample(x, "pre_W") - 1)
                lo, hi = interval(ratio[6:])
                ok = match(lo, hi)
                effects = {
                    "early_pp": 100 * (sample(x, "early_C") - sample(y, "early_C")),
                    "IS": score(y) - score(x),
                }
                for k, t in effects.items():
                    if (family == "A" and k in ["early_pp", "IS"]) or (
                        family != "A" and m in exts[:2] and k == "early_pp"
                    ):
                        bound = -1 if family == "A" and k == "early_pp" else 0
                        tests.append(
                            [
                                s,
                                ("A1" if k == "early_pp" else "A2")
                                if family == "A"
                                else family,
                                x,
                                y,
                                t[0],
                                *interval(t[6:]),
                                pvalue(t[0], t[6:], bound),
                                sum(t[1:6] > bound),
                                ok,
                                np.ptp(t[6:]) < 1e-12,
                                lo,
                                hi,
                            ]
                        )
        sample.cache_clear()
    df = pd.DataFrame(
        tests,
        columns="system family left right estimate lo hi p votes matched degenerate gap_lo gap_hi".split(),
    )
    assert len(df) == 36
    df["holm"] = holm(df.p.fillna(1).values)
    df["passed"] = (
        (df.holm <= 0.05)
        & (df.votes >= 4)
        & ~df.degenerate
        & (df.family.str.startswith("A") | (df.estimate >= 1))
        & ((df.family != "B2") | df.matched)
    )

    return dict(
        S11=pd.DataFrame(
            absolute,
            columns="system method onset score sustained worst pre_width".split(),
        ),
        S12=df["system family left right estimate lo hi holm matched passed".split()],
        S32b=df[df.family == "B2"][
            "system left right estimate p holm gap_lo gap_hi matched passed".split()
        ],
    )


def contrasts(r):
    cfg = protocol(35)
    s = cfg["confirm"]
    i = list(SYSTEMS).index(s)
    hs = SYSTEMS[s]["H"]
    rng = np.random.default_rng(cfg["bootstrap_root"] + i)
    P, L, B = [rng.multinomial(k, np.full(k, 1 / k), 10000) / k for k in [5, 160, 160]]

    def boot(z, w=B):
        return ((w @ z.T) * P).sum(1)

    frames = []
    for p in range(5):
        with np.load(r / f"eval_{s}_breach_{p}.npz", allow_pickle=False) as a:
            frames.append(pd.DataFrame(a["v"].T, columns=a["cols"]))
    d = pd.concat(frames, ignore_index=True)

    def get(h, m, k):
        return d[f"{h}/{m}/{k}"].to_numpy().reshape(5, -1)

    rows = []
    for m in ["AC", "MP"]:

        def avg(k, z="earlyC", leads=hs[2:]):
            return np.mean([get(h, m + k, z) for h in leads], 0)

        def net(t="", leads=hs[2:]):
            return avg("P" + t, leads=leads) - avg("X" + t, leads=leads)

        def R(leads):
            return avg("W", leads=leads) - avg("P", leads=leads)

        for j, z in enumerate(
            [
                net("", hs[:2]),
                -net(),
                R(hs[2:]) - R(hs[:2]),
                avg("P", "C00") - avg("P", "C10"),
                avg("P", "C11") - avg("P", "C10"),
                net("late") - net(),
            ],
            1,
        ):
            z = z * 100
            v = z.mean()
            a = z.mean(1)
            loo = (a.sum() - a) / 4
            bs = boot(z)
            two = j >= 5
            vote = sum(a * np.sign(v) > 0) if two else sum(a > 0)

            rows.append(
                [
                    m,
                    "H" + str(j),
                    v,
                    *interval(bs),
                    pval(v, bs, two),
                    vote,
                    np.ptp(bs) < 1e-12,
                ]
            )
    df = pd.DataFrame(
        rows, columns="method test estimate lo hi p votes degenerate".split()
    )
    df["holm"] = holm(df.p.values)
    df["passed"] = (df.holm <= 0.05) & (df.votes >= 4) & ~df.degenerate
    return {"S9": df["method test estimate lo hi p holm votes passed".split()]}


def compare(tables, reference="published.csv"):
    """Compare by study, row key and field only after computing the estimates."""
    targets = pd.read_csv(Path(__file__).with_name(reference), dtype={"row": str})
    fields = {
        "S1": 3,
        "S9": 2,
        "S10a": 1,
        "S10b": 1,
        "S10c": 2,
        "S11": 2,
        "S12": 4,
        "S32b": 3,
    }
    actual = {}
    for key, df in tables.items():
        for row in df.itertuples(index=False, name=None):
            label = "/".join(map(str, row[: fields[key]]))
            for col, value in zip(df.columns[fields[key] :], row[fields[key] :]):
                idx = (key, label, col)
                if idx in actual:
                    raise ValueError(f"Duplicate result {idx}")
                actual[idx] = float(value)
    checks = []
    for key, label, col, want, tol in targets.itertuples(index=False, name=None):
        value = actual.pop((key, label, col))
        diff = abs(value - want)
        relative = diff / abs(want) if want else (0 if diff == 0 else np.nan)
        checks.append(
            [
                f"Table {key}/{label}/{col}",
                want,
                value,
                diff,
                relative,
                tol,
                "PASS" if diff <= tol else "FAIL",
            ]
        )
    if actual:
        raise ValueError("Unexpected extra benchmark results.")
    return pd.DataFrame(
        checks,
        columns="item expected reproduced absolute_difference relative_difference tolerance status".split(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Extracted asset directory containing simulation_data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for recalculated tables and checks",
    )
    args = parser.parse_args()
    data = args.assets / "simulation_data"
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for stage, analysis in (("N35", contrasts), ("N31", scalar), ("N34", online)):
        results = analysis(data / stage)
        for key, table in results.items():
            table.to_csv(args.output / (key + ".csv"), index=False)
            print(key, len(table), "rows")
        tables.update(results)
    checks = compare(tables)
    checks.to_csv(args.output / "numerical_checks.csv", index=False)
    print(checks.status.value_counts().to_string())
    if (checks.status != "PASS").any():
        print(checks[checks.status != "PASS"].to_string(index=False))
        raise SystemExit("Benchmark discrepancies detected.")


if __name__ == "__main__":
    main()
