"""Reconstruct the KS tables from analysis outputs and compare with the printed cells."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]


def frame(path):
    """Read archived decimal strings with Python's correctly rounded float conversion."""

    def numeric(value):
        if value in ("True", "False"):
            return value == "True"
        if value == "":
            return np.nan
        try:
            return float(value) if "." in value or "e" in value.lower() else int(value)
        except ValueError:
            return value

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        names = next(rows)
        # N37 protocol labels are homogeneous in these files.
        return pd.DataFrame([[numeric(v) for v in row] for row in rows], columns=names)


def select(df, **keys):
    for name, val in keys.items():
        df = df[df[name] == val]
    return df


def one(df, **keys):
    result = select(df, **keys)
    if len(result) != 1:
        raise ValueError(f"Expected one row for {keys}, got {len(result)}")
    return result.iloc[0]


def earlier(assets):
    """Repeat the N35 breach bootstrap, using its own panel and family streams."""
    cfg = yaml.safe_load((REPO / "configs/nova35.yaml").read_bytes())
    rng = np.random.default_rng(cfg["bootstrap_root"] + 2)
    panels, _, families = [rng.multinomial(n, np.full(n, 1 / n), 10000) / n for n in (5, 160, 160)]
    frames = []
    for p in range(5):
        with np.load(assets / f"simulation_data/N35/eval_ks_breach_{p}.npz", allow_pickle=False) as z:
            frames.append(pd.DataFrame(z["v"].T, columns=z["cols"]))
    data = pd.concat(frames, ignore_index=True)
    results = {}
    for method in ["AC", "MP"]:
        for rho, tag in [("0.200", "slow"), ("0.400", ""), ("0.800", "fast")]:
            x, w, p = [
                100
                * np.mean(
                    [
                        data[f"{h}/{method}{policy}{tag}/earlyC"].to_numpy().reshape(5, 160)
                        for h in [8, 16]
                    ],
                    axis=0,
                )
                for policy in "XWP"
            ]
            boot = ((families @ (p - x).T) * panels).sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            results[(method, rho)] = {
                "X": x.mean(),
                "W": w.mean(),
                "P": p.mean(),
                "N": (p - x).mean(),
                "G": (w - x).mean(),
                "Psi": (p - w).mean(),
                "lo": lo,
                "hi": hi,
            }
    return results


def subset(assets):
    """Select held-out families by pre-onset coverage after averaging the five fits."""
    recent = np.empty((5, 160, 2, 2))
    fixed = np.empty((5, 160, 2, 3))
    ramp = np.empty_like(fixed)
    for p in range(5):
        for i in range(0, 160, 16):
            with np.load(assets / f"simulation_data/N36/warm_144_{i}_{p}.npz", allow_pickle=False) as z:
                # The final two channels are AC and MP at lead 16.
                a = z["0_L0_sums"][-2:].swapaxes(0, 1)
                b = z["3_L0_sums"][-2:].swapaxes(0, 1)
                recent[p, i : i + 16] = a[:, :, 2, 1:4:2, 0] / 16
                fixed[p, i : i + 16] = a[:, :, 4, 1:4, 0] / 16
                ramp[p, i : i + 16] = b[:, :, 4, 1:4, 0] / 16
    values = {}
    for j, m in enumerate(["AC", "MP"]):
        v = recent[:, :, j, 0].mean(0)
        mask = (v >= 0.88) & (v <= 0.92)
        pre, x0, x = [100 * data[:, mask, j].mean((0, 1)) for data in [recent, fixed, ramp]]
        values[m] = {
            "n": mask.sum(),
            "Xlast_C": pre[0],
            "Plast_C": pre[1],
            "X": x[0],
            "W": x[1],
            "P": x[2],
            "N0": x0[2] - x0[0],
            "N": x[2] - x[0],
        }
    return values


def calculate(source, assets):
    """Yield (table identifier, row label, numerical results) without reading references."""
    a, b = source / "N36", source / "N37"
    tests, cells, signs, bridge = [
        frame(a / (key + ".csv")) for key in ["tests", "cells", "direction", "bridge"]
    ]
    direct = frame(assets / "figure_data/legacy/direct.csv")
    # Validate the direction, panel votes and Holm family independently of the display.
    values = tests.input.to_numpy()
    rank = np.argsort(values)
    holm = np.minimum(1, np.maximum.accumulate(values[rank] * np.arange(len(values), 0, -1)))
    np.testing.assert_allclose(tests.holm.to_numpy()[rank], holm, rtol=0, atol=1e-15)
    for v in tests.itertuples():
        sign = 1 if v.id in ("K01", "K07", "K09") else np.sign(v.pp)
        votes = sum(sign * getattr(v, f"p{i}") > 0 for i in range(5))
        if votes != v.votes or v.passed != (v.valid and v.holm <= 0.05 and votes >= 4):
            raise ValueError(f"Panel decision disagrees for {v.method} {v.id}")
    # The direct paired counts are X vs P. Joint-event totals refer to W vs P.
    for _, r in tests.iterrows():
        vals = r.to_dict()
        vals["passed"] = int(r.passed)
        yield "S2", f"{r.method} {r.id}", vals
    for m in ("AC", "MP"):

        def cell(arm, h, amp=1.5, method=m):
            return one(cells, arm=arm, h=h, method=method, amp=amp)

        for h in [1, 4, 8, 16]:
            row = cell("R", h)
            x = row.to_dict()
            for k in "OXWP":
                x[k] *= 100
            yield "S3", f"{m} {h}", x
            d = one(direct, amp=1.5, arm="R", method=m, h=h, stage="early")
            assert d.total == 64 * 160 * 5 * h
            net = 100 * (d.won - d.lost) / d.total
            np.testing.assert_allclose(net, row.N, rtol=0, atol=1e-9)
            yield (
                "S6",
                f"{m} {h}",
                {
                    "total": d.total,
                    "lost": d.lost,
                    "won": d.won,
                    "disagreement": 100 * (d.lost + d.won) / d.total,
                    "net": net,
                },
            )
        for t, arms in [
            ("S4", "R M V B i8 i16 f8 f16 S0 D0 L0 BS BL tuned"),
            ("S5", "pool R site narrow wide z50 z75"),
        ]:
            for arm in arms.split():
                pair = [cell(arm, h) for h in (8, 16)]
                yield (
                    t,
                    f"{m} {arm}",
                    {
                        k: np.mean([v[k] for v in pair]) * (100 if k in "OXWP" else 1)
                        for k in [
                            "O",
                            "X",
                            "P",
                            "W",
                            "G",
                            "Psi",
                            "N",
                            "Ppre_W",
                            "Pall_IS",
                        ]
                    },
                )
        # K01 was defined as -N.
        test = one(tests, method=m, id="K01")
        v = {f"p{i}": -test[f"p{i}"] for i in range(5)}
        for k, s in (("minus", -1), ("plus", 1)):
            v[k] = -one(signs, method=m, id="K01", sign=s)["mean"]
        yield "S7", m, v
        for amp in [0, 0.5, 1, 1.5]:
            pair = [one(bridge, arm="R", method=m, h=h, amp=amp) for h in (8, 16)]
            yield (
                "S8",
                f"{m} {amp}",
                {
                    k: np.mean([z[k] for z in pair]) * (100 if k.startswith("C") else 1)
                    for k in [
                        "C00",
                        "C10",
                        "C01",
                        "C11",
                        "stable",
                        "bridgeGivenStable",
                        "interaction",
                    ]
                },
            )
        for arm, steps, rule, gain in [
            ("R", 48, "R", "0.400"),
            ("S0", 48, "R", "0.400"),
            ("L0", 192, "R", "0.400"),
            ("BL", 192, "B", "0.400"),
            ("tuned", 192, "B", "0.015"),
        ]:
            z = cell(arm, 16)
            v = {k: 100 * z[k] for k in ["Xlast_C", "Plast_C", "X", "W", "P"]}
            v.update(
                N=z.N,
                N0=cell(arm, 16, 0).N,
                n=one(signs, method=m, id="K01" if arm == "R" else "K08", sign=0).n,
            )
            yield "S20a" if arm == "R" else "S20b", f"{m} {rule} {steps} {gain}", v
    for m, z in subset(assets).items():
        yield "S20c", f"{m} R 192 0.400", z
    for k, z in earlier(assets).items():
        yield "S21a", " ".join(k), z

    (
        tests,
        sensitivity,
        components,
        absolute,
        effects,
        contrast,
        gains,
        crossings,
        exposure,
        displacement,
        change,
        timeline,
    ) = [
        frame(b / (key + ".csv"))
        for key in (
            "tests",
            "sensitivity",
            "exploratory_components",
            "absolute",
            "effects",
            "contrast",
            "gains",
            "crossings",
            "exposure",
            "displacement",
            "first_change",
            "exploratory_ac16",
        )
    ]
    for _, v in tests.iterrows():
        key = {"method": v.method, "id": v.id}
        label = f"{v.method} {v.id}"
        common = one(sensitivity, **key, window="common8", sign=0)
        z = v.to_dict()
        z.update(
            k=round(v.raw * 10001),
            common=common.pp,
            commonLo=common.lo,
            commonHi=common.hi,
        )
        for s, name in [(-1, "minus"), (1, "plus")]:
            z[name] = one(sensitivity, **key, window="early", sign=s).pp
        yield "S14", label, z
        leave = [v[f"omit{i}"] for i in range(5)]
        out = {"omitLo": min(leave), "omitHi": max(leave)}
        for pol in "PX":
            row = one(components, **key, component=pol)
            for tag in ("", "Lo", "Hi"):
                out[pol + tag] = row["full" + tag]
        yield "S16", label, out
    for m in ("AC", "MP"):
        for hist in "SLD":
            for ramp in [8] if hist == "D" else [0, 4, 8, 16]:
                key = {
                    "method": m,
                    "history": hist,
                    "window": "early",
                    "ramp": ramp,
                    "sign": 0,
                }
                row = {"D": one(contrast, **key).D}
                for h in (8, 16):
                    v = one(effects, **key, h=h)
                    row[f"N{h}"] = v.N
                    row[f"Q{h}"] = v.Q
                    for p in "XP":
                        row[f"{p}{h}"] = one(absolute, **key, h=h, policy=p).coverage
                    if ramp != 8 or hist == "D":
                        continue
                    z = v.to_dict()
                    for p in "WP":
                        s = one(absolute, **key, h=h, policy=p)
                        z[p + "width"], z[p + "score"] = s.width, s.score
                    label = f"{m} {hist} {h}"
                    yield "S19a", label, z
                    g = select(gains, method=m, history=hist, h=h, sign=0)
                    r = g[g.ramp == 8].sort_values("rho")
                    w = {}
                    for p in "XWP":
                        w[p + "min"] = r[p].min()
                        w[p + "max"] = r[p].max()
                    for j in (0, 8):
                        for rho, tag in [(0.015, "low"), (0.4, "high")]:
                            w[f"N{j}{tag}"] = one(g, ramp=j, rho=rho).N
                    yield "S19b", label, w
                    saved = r.Wwidth - r.Pwidth
                    z = {f"N{round(i.rho * 1000):03}": i.N for i in r.itertuples()}
                    z.update(
                        gapMin=-r.Psi.max(),
                        gapMax=-r.Psi.min(),
                        savedMin=saved.min(),
                        savedMax=saved.max(),
                    )
                    yield "S21b", f"{m} {48 if hist == 'S' else 192} {h}", z
                yield "S15", f"{m} {hist} {ramp}", row
    for h in (8, 16):
        for br in [-4, 4, -8, 8, -16, 16]:
            key = {"method": "AC", "history": "S", "h": h, "branch": br, "quartile": 0}
            z = one(crossings, **key, policy="O")
            e = one(exposure, h=h, branch=br, t=0)
            d = one(displacement, h=h, branch=br, quartile=0)
            v = one(change, **key).to_dict()
            v.update(
                mean_abs_A=abs(e.mean_signed_A),
                outside=100 * e.fraction_outside,
                meanAbsShift=d.meanAbsShift,
                exitLeft=z.exitLeft,
                exitRight=z.exitRight,
                entered=z.enterLeft + z.enterRight,
                forced=z.forced,
            )
            yield "S17", f"{h} {br}", v
    for t in (0, 1, 2, 3, 4, 8, 12, 15):
        yield "S18", str(t), one(timeline, t=t).to_dict()
    for hist, steps in [("S", 48), ("L", 192)]:
        for p in "XP":
            z = select(crossings, method="AC", history=hist, h=16, quartile=0, policy=p)
            v = z[z.branch.abs() == 8]
            assert set(v.branch) == {-8, 8} and len(v) == 2
            x = v.mean(numeric_only=True)
            yield (
                "3",
                f"{steps} {p}",
                {
                    "fixed": x.initial,
                    "entries": x.enterLeft + x.enterRight,
                    "exits": x.exitLeft + x.exitRight,
                    "ramp": x.forced,
                    "change": x.change,
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing N36 and N37 tables",
    )
    parser.add_argument("--assets", type=Path, help="Asset root, defaulting to parent of --input")
    parser.add_argument("--out", type=Path, default=Path("outputs/ks"))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    rows = {(table, key): v for table, key, v in calculate(args.input, args.assets or args.input.parent)}
    write_checks(rows, "ks", args)


def write_checks(rows, group, args):
    """Write computed values. References supply column order and comparison precision."""
    records = []
    tables = {}
    with (REPO / "configs" / f"{group}_reference.csv").open(encoding="utf-8", newline="") as f:
        for ref in csv.DictReader(f):
            table, key, k, x = (ref[j] for j in ["table", "row", "metric", "expected"])
            actual = rows[table, key][k]
            tables.setdefault(table, {}).setdefault(key, {})[k] = actual
            expected = Decimal(x)
            y = Decimal(str(actual))
            delta = abs(y - expected)
            tol = Decimal(5).scaleb(expected.as_tuple().exponent - 1) if "." in x else Decimal(0)
            records.append(
                [
                    f"Table {table} {key} {k}",
                    x,
                    y,
                    delta,
                    delta / abs(expected) if expected else "",
                    tol,
                    "PASS" if delta <= tol else "FAIL",
                ]
            )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        pd.DataFrame.from_dict(data, orient="index").rename_axis("row").to_csv(
            args.out / f"table_{name}.csv"
        )
    checks = pd.DataFrame(
        records,
        columns=[
            "item",
            "expected",
            "reproduced",
            "absolute_difference",
            "relative_difference",
            "tolerance",
            "status",
        ],
    )
    checks.to_csv(args.out / "numerical_checks.csv", index=False)
    failed = checks[checks.status == "FAIL"]
    print(f"{len(checks) - len(failed)}/{len(checks)} numerical checks passed.")
    if len(failed):
        print(failed.to_string(index=False))
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
