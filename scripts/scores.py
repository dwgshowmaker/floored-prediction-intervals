"""Build Tables 1, 2, 4 and S28–S30, then compare against the printed precision."""

import argparse
from decimal import Decimal
from pathlib import Path
import json
import pandas as pd
import numpy as np
import yaml
from scripts.locations import ROOT, OUTPUT, DATA


def check(name, target, found):
    x, y = Decimal(str(target)), Decimal(str(found))
    error = abs(x - y)
    tol = Decimal(5).scaleb(x.as_tuple().exponent - 1) if x.as_tuple().exponent < 0 else Decimal(0)
    if name.startswith("Abstract") and name.endswith(("RecW", "RecP")):
        tol = Decimal("0.5")
    return dict(
        item=name,
        expected=x,
        reproduced=y,
        absolute_difference=error,
        relative_difference=error / abs(x) if x else "",
        tolerance=tol,
        status="PASS" if error <= tol else "FAIL",
    )


def build(src, out):
    out.mkdir(parents=True, exist_ok=True)

    def read(k):
        return pd.read_csv(src / "N38" / ("wp" + k + ".csv"))

    def cols(r, *keys):
        return {k: r[k] for k in keys}

    def ci(r, *keys):
        return {k + s: r[k + s] for k in keys for s in ("", "_lo", "_hi")}

    cfg = lambda i: yaml.safe_load((ROOT / f"configs/nova{i}.yaml").read_bytes())
    a, b = cfg(36), cfg(37)
    assert a["n"]["regular"] == b["n"] and a["h"] == b["h"]
    design = pd.DataFrame(
        {
            "quantity": [
                "Families",
                "Onset",
                "Branches",
                "Amplitude in A",
                "Ramp steps",
                "Direction",
                "History",
                "Estimand",
            ],
            "Amplitude": [
                a["n"]["regular"],
                b["short"],
                len(a["amplitude"]),
                str(a["amplitude"][1:]),
                8,
                "One random sign per family",
                b["short"],
                "Equal mean of N at leads 8 and 16",
            ],
            "Duration": [
                b["n"],
                b["tau"],
                len(b["branches"]),
                b["amp"],
                str(sorted({abs(k) for k in b["branches"] if k})),
                "Both signs",
                f"{b['short']}, {b['tau']} or reset {b['short']} steps before onset",
                "N16 minus N8",
            ],
        }
    )
    design.to_csv(out / "Table1.csv", index=False)
    values = {}

    def row(table, label, data):
        values.setdefault(table, []).append({"case": label, **data})

    # Use the amplitude experiment's original resampling stream for Table 2.
    pairs = pd.read_csv(src / "N36" / "paired.csv")
    pairs = pairs.query("library=='regular' & amp==1.5 & arm=='R' & h==-1 & metric=='N'").set_index(
        "method"
    )
    levels = read("4_table4_levels")
    reco = read("4_recovery_ci")
    cross = read("4_penalty_crossover")
    alpha = 0.10
    for m in ["AC", "MP"]:
        z = levels.query("method==@m and h=='equal'").set_index("policy")
        x, w, p = z.loc[list("XWP"), "coverage"]
        np.testing.assert_allclose(p - x, pairs.loc[m, "pp"], atol=1e-11, rtol=0)
        row("2", m, dict(X=x, W=w, P=p, G=w - x, Psi=p - w, N=p - x, **cols(pairs.loc[m], "lo", "hi")))
        for policy in "XWP":
            q = z.loc[policy]
            np.testing.assert_allclose(q.width + (2 / alpha) * q.d, q.IS, rtol=0, atol=1e-12)
            row("4", m + " " + policy, cols(q, "coverage", "width", "d", "per_miss", "IS"))
    t = read("4_tests")
    for _, r in t.iterrows():
        if r.contrast != "W-X" or r.metric == "IS":
            row("S28a", f"{r.method} {r.contrast} {r.metric}", {**ci(r, "estimate"), "holm": r.holm})
    for _, r in reco.merge(cross, on=["method", "h"], validate="one_to_one").iterrows():
        row("S28b", r.method + " " + r.h, ci(r, "RecW", "RecP", "RecGap", "lambda_star"))
    r = reco.query("method=='AC' & h=='equal'").iloc[0]
    stars = cross.query("h=='equal'").set_index("method")
    row(
        "Abstract",
        "equal",
        dict(
            RecW=r.RecW,
            RecP=r.RecP,
            AC=stars.loc["AC", "lambda_star"],
            MP=stars.loc["MP", "lambda_star"],
            standard=2 / alpha,
        ),
    )
    for _, r in (
        read("4_budget_overlap")
        .query("window=='all' & rhoP==0.4")
        .sort_values(["H", "method", "h"])
        .iterrows()
    ):
        d = cols(r, "preP", "minW", "maxW")
        if r.support:
            d.update(cols(r, "rho1", "rho2"))
            d.update(ci(r, "deltaC", "deltaIS"))
        row("S29a", f"{r.H} {r.method} {r.h}", dict(**d, draws=r.support_draws))
    for _, r in read("4_dev_matched").query("rhoW==0.4").sort_values(["H", "method", "h"]).iterrows():
        row(
            "S29b",
            f"{r.H} {r.method} {r.h}",
            dict(
                multiplier=r.multiplier,
                **ci(r, "gap_pct"),
                match=int(r.match),
                **ci(r, "deltaC"),
                deltaWidth=r.deltaWidth,
                deltaIS=r.deltaIS,
            ),
        )
    for _, r in read("5_convergence").query("sign=='both' & h!='equal'").iterrows():
        row(
            "S30a",
            f"{r.grid} {r.method} {r.h}",
            dict(**cols(r, *["flip_" + s for s in "OXWP"]), **ci(r, "delta_G", "delta_Psi", "delta_N")),
        )
    for _, r in read("5_physical").query("sign=='both' & lead in [0,16]").iterrows():
        row("S30b", f"{r.grid} {r.lead}", dict(**ci(r, "RMS"), maximum=r.max_family_rms))
    ref = json.loads((ROOT / "configs/score_reference.json").read_bytes())
    checks = []
    for key, rows in values.items():
        pd.DataFrame(rows).to_csv(out / f"Table{key}.csv", index=False)
        for r, expected in zip(rows, ref[key], strict=True):
            for (k, x), target in zip(list(r.items())[1:], expected, strict=True):
                checks.append(check(f"{key} {r['case']} {k}", target, x))
    df = pd.DataFrame(checks)
    df.to_csv(out / "numerical_checks.csv", index=False)
    print(df.groupby("status").size().to_dict())
    print(pd.DataFrame(values["2"]).to_string(index=False))
    print(values["Abstract"])
    return all(df.status == "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "aggregated_data")
    parser.add_argument("--out", type=Path, default=OUTPUT / "scores")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    ok = build(args.input, args.out)
    if not ok:
        print("Check S29a in numerical_checks.csv")
        if args.strict:
            raise SystemExit(1)
