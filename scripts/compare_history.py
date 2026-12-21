"""Check both panels of Tables S23–S27 from the N38 aggregate data."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .compare_ks import frame, one, write_checks
else:
    from compare_ks import frame, one, write_checks


def calculate(root):
    def data(name):
        return frame(root / f"wp{name}.csv")

    reversal = data("1_reversal")
    drift = data("1_drift_interaction")
    ranges = data("1_init_ranges")
    variance = data("1_variance")
    for m in ("AC", "MP"):
        for category, mode in [
            ("anchors", "R"),
            ("average", "average"),
            ("random", "random"),
            ("B_anchors", "B"),
        ]:
            r = one(reversal, method=m, comparison=category, branch="ramp")
            fixed = one(reversal, method=m, comparison=category, branch="fixed")
            d = one(drift, method=m, mode=mode)
            np.testing.assert_allclose(
                [r.long - r.short, r["shift"] - fixed["shift"]],
                [r["shift"], d.interaction],
                rtol=0,
                atol=1e-10,
            )
            v = r.to_dict()
            v["reversal_pct"] = 100 * r.families / 160
            yield "S23a", f"{category} {m}", v
            yield "S23b", f"{mode} {m}", d.to_dict()
        for window, metric in [
            ("short", "N"),
            ("short", "Psi"),
            ("long", "N"),
            ("long", "Psi"),
            ("long-short", "shift"),
        ]:
            key = {
                "comparison": "average",
                "branch": "ramp",
                "method": m,
                "window": window,
                "metric": metric,
                "h": "16-8" if metric == "shift" else "equal",
            }
            label = f"{m} {window} {metric}"
            v = one(variance, **key)
            shares = [
                "init",
                "fit",
                "family",
                "init_fit",
                "init_family",
                "fit_family",
                "init_fit_family",
            ]
            np.testing.assert_allclose(sum(v[k] for k in shares), 100, rtol=0, atol=1e-10)
            yield "S24a", label, one(ranges, **key).to_dict()
            yield "S24b", label, v.to_dict()

    curvature = data("2_curvature_joint")
    gradient = data("2_gradient")
    tests = data("2_tests")
    buffer = data("2_mode_buffer")
    spectrum = data("2_spectrum_lyapunov")
    features = data("2_family_correlations")
    # The adjustment includes both loss and W-only tests.
    if len(tests) != 32:
        raise ValueError("Expected all 32 curvature tests")
    order = np.argsort(tests.p.to_numpy())
    adjusted = np.minimum(1, np.maximum.accumulate(tests.p.to_numpy()[order] * np.arange(32, 0, -1)))
    np.testing.assert_allclose(tests.holm.to_numpy()[order], adjusted, rtol=0, atol=1e-15)
    for w in ["first", "early"]:
        key = {"H": 48, "method": "AC", "h": 16, "ramp": 8, "sign": 0, "window": w}
        for q in range(1, 5):
            v = one(curvature, **key, quartile=q)
            vals = v.to_dict()
            for p in "WP":
                vals["Rec" + p] = 100 * (v[p] - v.O) / (100 - v.O)
            vals["gap"] = v.wW - v.wP
            yield "S25a", f"{w} Q{q}", vals
        for feature in ("curvature", "growth", "D16"):
            yield (
                "S26b",
                f"{w} {feature}",
                one(features, **key, feature=feature).to_dict(),
            )

    for H in (48, 192):
        for m in ("AC", "MP"):
            for h in (8, 16):
                key = {"H": H, "method": m, "h": h, "ramp": 8, "sign": 0}
                row = {}
                for name, metric, w in [
                    ("first", "loss", "first"),
                    ("early", "loss", "early"),
                ]:
                    x = one(gradient, **key, window=w, metric=metric)
                    for suffix in ("", "_lo", "_hi"):
                        row[name + suffix] = x["Q4minusQ1" + suffix]
                    if metric == "loss":
                        row[name + "_holm"] = one(tests, **key, window=w, metric=metric).holm
                control = one(buffer, H=H, method=m, h=h, ramp=8, group="Q4-Q1")
                for suffix in ("", "_lo", "_hi"):
                    row["uniform" + suffix] = control["uniformOnly" + suffix]
                # The caption defines signed width difference. The positive part of
                # each tail extension is a distinct control and is reported separately.
                row["extra"] = control.extra
                row["gap"] = one(gradient, **key, window="first", metric="gap").Q4minusQ1
                yield "S25b", f"{H} {m} {h}", row

    for branch in [-8, 8]:
        for h in [1, 4, 8, 16]:
            s = one(spectrum, branch=branch, h=h)
            row = s.to_dict()
            row.update(pooled_pct=100 * s.pooled_unstable, damped_pct=100 * s.damped)
            yield "S26a", f"{branch} {h}", row

    audit = data("3_theory_audit")
    links = data("3_theory_links")
    for tag, H, rule in [
        ("n37", 48, "R"),
        ("n37", 48, "B"),
        ("n37", 192, "R"),
        ("n37", 192, "B"),
        ("reg", 48, "R"),
    ]:
        for m in ("AC", "MP"):
            for h in (8, 16):
                row = one(
                    audit,
                    tag=tag,
                    H=H,
                    method=m,
                    h=h,
                    rule=rule,
                    branch="ramp",
                    rho=0.4,
                    window="early",
                )
                yield "S27a", f"{tag} {H} {m} {h} {rule}", row.to_dict()
    for rho in [0.015, 0.03, 0.05, 0.1, 0.2, 0.4]:
        row = {}
        for target in ("width", "loss"):
            r = one(
                links,
                tag="n37",
                H=48,
                method="AC",
                h=16,
                rule="R",
                branch="ramp",
                rho=rho,
                feature="weighted",
                target=target,
            )
            for field in ("pearson", "spearman", "slope"):
                row[target + "_" + field] = r[field]
        yield "S27b", f"{rho:.3f}", row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Parent directory of N38")
    parser.add_argument("--out", type=Path, default=Path("outputs/history"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 on any comparison failure",
    )
    args = parser.parse_args()
    rows = {(table, key): v for table, key, v in calculate(args.input / "N38")}
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "S25b_width_diagnostic.csv").open("w", encoding="utf-8") as f:
        f.write("row,signed_width_gradient,positive_extension_gradient\n")
        for (table, key), v in rows.items():
            if table == "S25b":
                print(key, v["gap"], v["extra"], sep=",", file=f)
    write_checks(rows, "history", args)


if __name__ == "__main__":
    main()
