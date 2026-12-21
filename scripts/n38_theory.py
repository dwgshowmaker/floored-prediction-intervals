"""Empirical containment, tests and width decomposition on every observed site."""

from scripts.n38_stats import *
from scipy.stats import rankdata
import time


def association(x, y):
    if min(np.ptp(x), np.ptp(y)) == 0:
        return ("undefined",) * 3
    return (
        np.corrcoef(x, y)[0, 1],
        np.corrcoef(rankdata(x), rankdata(y))[0, 1],
        np.mean((x - x.mean()) * (y - y.mean())) / np.var(x),
    )


def analyze():
    rows = []
    families = []
    assoc = []
    for tag, H in [("n37", 48), ("n37", 192), ("reg", 48), ("warm", 192)]:
        for rule in "RB":
            print(tag, H, rule, flush=True)
            a = readpair(tag, rule, H, "f")
            for b, label in (
                [(slice(1, 3), "ramp"), (slice(0, 1), "fixed")]
                if tag == "n37"
                else [(slice(0, 1), "ramp")]
            ):
                y = a[:, :, :, b].mean(3)
                for m, name in enumerate(methods):
                    for j, h in enumerate(hs):
                        for k, rho in enumerate(gains):
                            meta = dict(tag=tag, H=H, rule=rule, branch=label, method=name, h=h, rho=rho)
                            for l, window in enumerate(["prefix", "early"]):
                                if l == 0 and label == "fixed":
                                    continue
                                v = y[:, :, k, m, j, l]
                                assert np.allclose(v[..., 6] - v[..., 7], v[..., 18])
                                f = v.mean(0)
                                d = dict(zip(detail, v.mean((0, 1))))
                                z = dict(
                                    **meta,
                                    window=window,
                                    sites=5
                                    * 160
                                    * 64
                                    * (h if l else H)
                                    * (2 if tag == "n37" and label == "ramp" and l else 1),
                                )
                                for r, key in enumerate(detail):
                                    z[key] = d[key] * (1 if 12 <= r <= 17 else 100)
                                for key, den in [("exc", "exception"), ("nonnest", "contained")]:
                                    D = d[den] if key == "exc" else 1 - d[den]
                                    for u in "WP":
                                        z[key + u + "_conditional"] = (
                                            100 * d[key + u] / D if D > 1e-12 else "undefined"
                                        )
                                if l == 1:
                                    sel = [
                                        "contained",
                                        "raw",
                                        "effective",
                                        "sufficient",
                                        "Wonly",
                                        "Ponly",
                                        "loss",
                                        "width",
                                    ]
                                    booted = boot(v[:, :, [detail.index(c) for c in sel]])
                                    for a0, c in enumerate(sel):
                                        value(z, c, booted[:, a0] * (1 if c == "width" else 100))
                                    for i, t in enumerate(f):
                                        families.append(
                                            dict(
                                                **meta,
                                                family=i,
                                                rawWeighted=t[12],
                                                effectiveWeighted=t[13],
                                                corrected=t[14],
                                                prop=t[15],
                                                rectified=t[16],
                                                width=t[17],
                                                loss=100 * t[18],
                                            )
                                        )
                                    for feature in [
                                        "weighted",
                                        "weightedEff",
                                        "corrected",
                                        "prop",
                                        "width",
                                    ]:
                                        for target in ["width", "loss"]:
                                            if feature == target:
                                                continue
                                            x = f[:, detail.index(feature)]
                                            obs = f[:, detail.index(target)] * (
                                                100 if target == "loss" else 1
                                            )
                                            pe, sp, sl = association(x, obs)
                                            assoc.append(
                                                dict(
                                                    **meta,
                                                    feature=feature,
                                                    target=target,
                                                    pearson=pe,
                                                    spearman=sp,
                                                    slope=sl,
                                                )
                                            )
                                rows.append(z)
    tab = pd.DataFrame(rows)
    # Pointwise intervals pertain to the early window. Keep prefix diagnostics separate.
    write("wp3_theory_prefix", tab[tab.window == "prefix"].dropna(axis=1, how="all"))
    write("wp3_theory_audit", tab[tab.window == "early"])
    write("wp3_theory_families", families)
    write("wp3_theory_links", assoc)


if __name__ == "__main__":
    analyze()
