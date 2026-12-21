"""WP2. From common onset fields and drift-frozen differences to joint policy hits."""

from scripts.n38_stats import *
from scipy.stats import rankdata
import time

arms = [0, -4, 4, -8, 8, -16, 16]


def curve(u):
    k = 2 * np.pi * np.fft.rfftfreq(64, 22 / 64)
    second = np.fft.irfft(-(k**2) * np.fft.rfft(u))
    q = np.argsort(np.argsort(abs(second), axis=1, kind="stable"), axis=1) // 16
    return second, q


def rms(a):
    return np.sqrt((a * a).mean(-1))


def physics():
    a = np.concatenate([np.load(R / f"n37_field_{i}.npz")["a"] for i in range(0, 160, 16)], 1)
    u = a[0, :, 0]
    d, q = curve(u)
    delta = a[1:, :, 0:] - a[:1, :, 0:]
    phys = []
    spectrum = []
    families = []
    modes = []
    for ix, b in enumerate(arms[1:]):
        tau = delta[ix]
        drive = -np.sign(b) * d
        ce = rms(d) * np.sqrt(22)
        growth = np.log(rms(tau[:, 16]) / rms(tau[:, 1])) / (0.25 * 15)
        families.extend(
            dict(
                branch=b,
                family=i,
                curvature=ce[i],
                growth=growth[i],
                D1=rms(tau[i, 1]),
                D16=rms(tau[i, 16]),
            )
            for i in range(160)
        )
        for h in [1, 4, 8, 16]:
            y = tau[:, h]
            power = abs(np.fft.rfft(y) / 64) ** 2
            power[:, 1:-1] *= 2
            tot = power.sum(1)
            np.testing.assert_allclose(tot, rms(y) ** 2, atol=1e-16, rtol=1e-12)
            frac = power / tot[:, None]
            for m in range(33):
                modes.append(
                    dict(
                        branch=b,
                        h=h,
                        m=m,
                        power=power[:, m].mean(),
                        fraction=frac[:, m].mean(),
                        pooled=power[:, m].sum() / tot.sum(),
                    )
                )
            v = frac[:, 1:4].sum(1)
            spec = dict(
                branch=b,
                h=h,
                unstable=v.mean(),
                pooled_unstable=power[:, 1:4].sum() / tot.sum(),
                damped=frac[:, 4:].sum(1).mean(),
                dc=frac[:, 0].mean(),
                D_rms=rms(y).mean(),
            )
            value(spec, "unstable_pct", boot(np.broadcast_to(v, (5, 160))) * 100)
            spectrum.append(spec)
            term = 0.18 * np.pi**2 * (0.25 * h) ** 3 / (12 * (0.25 * b) ** 2) * drive
            for k in range(5):
                m = q == k - 1 if k else q >= 0
                phys.append(
                    dict(
                        branch=b,
                        h=h,
                        quartile=k,
                        absCurvature=abs(d[m]).mean(),
                        meanShift=y[m].mean(),
                        meanAbsShift=abs(y[m]).mean(),
                        sign_match=100 * (np.sign(drive[m]) == np.sign(y[m])).mean(),
                        leading_abs=abs(term[m]).mean(),
                        signed_r=np.corrcoef(y[m], drive[m])[0, 1],
                        rmse_term=rms((y - term)[m]),
                    )
                )
    ref = pd.read_csv(O.parent / "N37/displacement.csv")
    data = write("wp2_displacement", phys)
    tab = data.merge(ref, on=["branch", "h", "quartile"], validate="one_to_one")
    for k in ["absCurvature", "meanShift", "meanAbsShift"]:
        np.testing.assert_allclose(tab[k + "_x"], tab[k + "_y"], atol=1e-13)
    write("wp2_spectrum_lyapunov", spectrum)
    write("wp2_modes", modes)
    write("wp2_field_families", families)
    return d, q, delta


def analyze():
    from scipy.stats import pearsonr, spearmanr

    keys = np.load(R / "curv_0_0.npz")["keys"].tolist()
    allraw = []
    grad = []
    family = []
    corr = []
    tests = []
    fields = pd.read_csv(O / "wp2_field_families.csv")
    for H in [48, 192]:
        for m, name in enumerate(methods):
            for h in hs:
                vals = np.empty((5, 160, 6, 2, 4, len(keys)))
                for i, p in blocks():
                    with np.load(R / f"curv_{i}_{p}.npz") as z:
                        vals[p, i : i + 16] = z[f"{H}_{m}_{h}"].swapaxes(0, 1)
                for ramp in [4, 8, 16]:
                    pick = [arms.index(-ramp) - 1, arms.index(ramp) - 1]
                    for sign in [-1, 1, 0]:
                        sel = pick if sign == 0 else [pick[int(sign > 0)]]
                        v = vals[:, :, sel].mean(2)
                        g = (
                            fields.loc[fields.branch.isin(np.array(arms[1:])[sel])]
                            .groupby("family")
                            .mean()
                        )
                        for k, stage in enumerate(["first", "early"]):
                            meta = dict(H=H, method=name, h=h, ramp=ramp, sign=sign, window=stage)
                            v0 = v[:, :, k]
                            loss = v0[..., keys.index("W")] - v0[..., keys.index("P")]
                            y = 100 * loss.mean((0, 2))
                            for var in ["curvature", "growth", "D16"]:
                                x = g[var].to_numpy()
                                order = np.argsort(x)
                                q1 = y[order[:40]].mean()
                                q4 = y[order[-40:]].mean()
                                corr.append(
                                    dict(
                                        **meta,
                                        feature=var,
                                        pearson=pearsonr(x, y).statistic,
                                        spearman=spearmanr(x, y).statistic,
                                        Q1_loss=q1,
                                        Q4_loss=q4,
                                        Q4minusQ1=q4 - q1,
                                    )
                                )
                            family.extend(dict(**meta, family=ii, loss=t) for ii, t in enumerate(y))
                            # Resample additive sufficient statistics, then compute recovery ratios.
                            required = [
                                "O",
                                "X",
                                "W",
                                "P",
                                "Wonly",
                                "Ponly",
                                "exitO",
                                "exitToWonly",
                                "gap",
                                "wW",
                                "wP",
                                "shift",
                                "predWonly",
                            ]
                            ds = boot(v0[:, :, :, [keys.index(u) for u in required]])
                            a = {u: ds[:, :, l] for l, u in enumerate(required)}
                            a.update(
                                N=a["P"] - a["X"],
                                G=a["W"] - a["X"],
                                Psi=a["P"] - a["W"],
                                loss=a["W"] - a["P"],
                            )
                            for policy in "WP":
                                den = 1 - a["O"]
                                num = a[policy] - a["O"]
                                a["Rec" + policy] = np.divide(
                                    num, den, out=np.zeros_like(den), where=den > 0
                                )
                            a["RecGap"] = a["RecW"] - a["RecP"]
                            pcts = set(
                                keys[: keys.index("wW")]
                                + ["predWonly", "N", "G", "Psi", "loss", "RecW", "RecP", "RecGap"]
                            )
                            for u in a:
                                if u in pcts:
                                    a[u] = 100 * a[u]
                            for q in range(4):
                                row = dict(**meta, quartile=q + 1)
                                for u, z in zip(keys, v0[:, :, q].mean((0, 1))):
                                    row[u] = z * (100 if u in pcts else 1)
                                row["n_O_miss_draws"] = int((den[1:, q] > 0).sum())
                                for u, z in a.items():
                                    if u.startswith("Rec"):
                                        ok = den[:, q] > 0
                                        for suffix in ["", "_lo", "_hi"]:
                                            row[u + suffix] = "undefined"
                                        if ok[0] and ok.sum() > 1:
                                            value(row, u, z[ok, q])
                                    else:
                                        value(row, u, z[:, q])
                                allraw.append(row)
                            for u, z in a.items():
                                diff = z[:, -1] - z[:, 0]
                                ok = (
                                    ((den[:, 0] > 0) & (den[:, -1] > 0))
                                    if u.startswith("Rec")
                                    else np.ones(len(z), bool)
                                )
                                w = dict(**meta, metric=u, defined_draws=int(ok[1:].sum()))
                                if ok[0] and ok.sum() > 1:
                                    value(w, "Q4minusQ1", diff[ok])
                                else:
                                    w.update(
                                        Q4minusQ1="undefined",
                                        Q4minusQ1_lo="undefined",
                                        Q4minusQ1_hi="undefined",
                                    )
                                grad.append(w)
                                if sign == 0 and ramp == 8 and u in ["Wonly", "loss"]:
                                    tests.append(dict(**meta, metric=u, estimate=diff[0], p=test(diff)))
    assert len(tests) == 32
    t = pd.DataFrame(tests)
    t["holm"] = holm(t.p)
    write("wp2_tests", t)
    write("wp2_family_correlations", corr)
    write("wp2_family_loss", family)
    table = write("wp2_curvature_joint", allraw)
    write("wp2_gradient", grad)
    ref = pd.read_csv(O.parent / "N37/crossings.csv")
    rows = table.query("sign!=0 and window=='first'").copy()
    rows["history"] = rows.H.map({48: "S", 192: "L"})
    rows["branch"] = rows.sign * rows.ramp
    for policy in pol:
        original = ref[
            (ref.policy == policy) & (ref.quartile != 0) & (ref.history != "D") & ref.h.isin(hs)
        ]
        tmp = rows.merge(
            original, on=["history", "method", "h", "branch", "quartile"], validate="one_to_one"
        )
        assert len(tmp) == len(rows) == len(original)
        np.testing.assert_allclose(tmp[policy], tmp.forced, atol=1e-10)


if __name__ == "__main__":
    physics()
    analyze()
