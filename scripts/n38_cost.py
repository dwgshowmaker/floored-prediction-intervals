"""Frequency, severity and width. Table 4 reconstructed on the N36 amplitude families."""

from scripts.n38_stats import *

lambdas = [10, 20, 30, 40, 50, 75, 100, 150, 200]


def amplitude():
    cells = np.empty((5, 160, 2, 2, 4, 3))
    for i in range(0, 160, 16):
        for p in range(5):
            with np.load(R.parent / f"N36/regular_0_{i}_{p}.npz") as d:
                a = d["3_R_sums"][4:8, :, 4, :, :3].reshape(2, 2, 16, 4, 3)
                cells[p, i : i + 16] = (
                    a.transpose(2, 1, 0, 3, 4) / np.array([8, 16])[None, None, :, None, None]
                )
    y = readpair("reg", "R", 48, "y")[:, :, 5, 0]
    np.testing.assert_allclose(cells, np.stack([y[..., i : i + 4] for i in [0, 4, 8]], -1), atol=1e-10)
    return cells


def table4():
    a = amplitude()
    points = []
    diffs = []
    weights = []
    pen = []
    cost = []
    for m, name in enumerate(methods):
        for j, h in enumerate(["8", "16", "equal"]):
            x = a[:, :, m]
            v = boot(x[:, :, j] if j < 2 else x.mean(2))
            c, w, d = np.moveaxis(v, -1, 0)
            z = {"coverage": 100 * c, "width": w, "d": d, "per_miss": d / (1 - c), "IS": w + 20 * d}
            meta = dict(method=name, h=h)
            for i, policy in enumerate(pol):
                points.append(measures(dict(**meta, policy=policy), {k: t[:, i] for k, t in z.items()}))
            for left, right in ["PX", "PW", "WX"]:
                for key, t in z.items():
                    delta = t[:, pol.index(left)] - t[:, pol.index(right)]
                    row = measures(
                        dict(**meta, contrast=left + "-" + right, metric=key), dict(estimate=delta)
                    )
                    diffs.append(row)
                    if h == "equal":
                        weights.append(dict(**row, p=test(delta)))
            rw, rp = [100 * (c[:, k] - c[:, 0]) / (1 - c[:, 0]) for k in (2, 3)]
            measures0 = measures(dict(**meta), dict(RecW=rw, RecP=rp, RecGap=rw - rp))
            cost.append(measures0)
            num = w[:, 2] - w[:, 3]
            den = d[:, 3] - d[:, 2]
            assert (den > 0).all() and (num > 0).all()
            pen.append(measures(dict(**meta), dict(delta_w=num, saved_d=den, lambda_star=num / den)))
    tab = pd.DataFrame(weights)
    tab["holm"] = holm(tab.p)
    write("wp4_tests", tab)
    write("wp4_table4_ci", diffs)
    write("wp4_table4_levels", points)
    write("wp4_recovery_ci", cost)
    write("wp4_penalty_crossover", pen)
    scores = []
    for z in points:
        for lam in lambdas:
            scores.append(
                {k: z[k] for k in ["method", "h", "policy", "width", "d"]}
                | dict(penalty=lam, IS=z["width"] + lam * z["d"])
            )
    write("wp4_penalties", scores)


def budgets(a, meta, rows):
    # Piecewise linear mixtures of neighboring W policies. Mixing at assignment,
    # not interpolation of fitted controller outputs or claims about a continuous gain.
    for idx, label in [(19, "all"), (16, "recent")]:
        w = a[:, :, idx]
        p = a[:, :, idx + 1]
        for k, r in enumerate(gains):
            t = p[:, k]
            pair = next((i for i in range(5) if (w[0, i] - t[0]) * (w[0, i + 1] - t[0]) <= 0), None)
            z = dict(
                **meta,
                window=label,
                rhoP=r,
                preP=t[0],
                minW=w[0].min(),
                maxW=w[0].max(),
                support=pair is not None,
            )
            if pair is None:
                z.update(rho1="outside", rho2="outside", mix2="outside", support_draws=0)
                for c in ["deltaC", "deltaIS", "deltaW", "preGap", "adaptiveC", "adaptiveIS"]:
                    for suff in ["", "_lo", "_hi"]:
                        z[c + suff] = "outside"
            else:
                i = pair
                t1 = w[:, i]
                t2 = w[:, i + 1]
                beta = np.divide(t - t1, t2 - t1, out=np.full_like(t, -1), where=abs(t2 - t1) > 1e-12)
                ok = (beta >= 0) & (beta <= 1)
                assert ok[0]
                z.update(rho1=gains[i], rho2=gains[i + 1], mix2=beta[0], support_draws=int(ok[1:].sum()))

                def dx(y, b):
                    return (1 - b) * y[:, i, 2] + b * y[:, i + 1, 2] - y[:, k, 3]

                b = beta[0]
                score = a[:, :, 4:8] + 20 * a[:, :, 8:12]
                measures(
                    z,
                    dict(
                        deltaC=100 * dx(a, b),
                        deltaIS=dx(score, b),
                        deltaW=dx(a[:, :, 4:], b),
                        preGap=t1 * (1 - b) + t2 * b - t,
                        adaptiveC=100 * dx(a, beta)[ok],
                        adaptiveIS=dx(score, beta)[ok],
                    ),
                )
            rows.append(z)


def frontier():
    cells = []
    eff = []
    bud = []
    scores = []
    crosses = []
    source = pd.read_csv(O.parent / "N37/gains.csv").query("sign==0 and ramp==8")
    for H in (48, 192):
        a = readpair("n37", "R", H, "y")[:, :, :, 1:].mean(3)
        for m, method in enumerate(methods):
            for j, h in enumerate(hs):
                raw = a[:, :, :, m, j]
                v = boot(raw)
                meta = dict(H=H, h=h, method=method)
                budgets(v, meta, bud)
                block = []
                for k, rho in enumerate(gains):
                    b = v[:, k]
                    u = dict(**meta, rho=rho)
                    ref = source[
                        (source.method == method)
                        & (source.h == h)
                        & (source.rho == rho)
                        & (source.history == ("S" if H == 48 else "L"))
                    ].iloc[0]
                    ds = b[:, 11] - b[:, 10]
                    num = b[:, 6] - b[:, 7]
                    good = ds > 0
                    c = dict(**u, positive_denominator_draws=int(good[1:].sum()))
                    if good[0] and good.sum() > 1:
                        value(c, "lambda_star", num[good] / ds[good])
                    else:
                        c.update(
                            lambda_star="no_positive",
                            lambda_star_lo="no_positive",
                            lambda_star_hi="no_positive",
                        )
                    crosses.append(c)
                    for i, policy in enumerate(pol):
                        y = dict(
                            coverage=100 * b[:, i],
                            width=b[:, 4 + i],
                            d=b[:, 8 + i],
                            IS=b[:, 4 + i] + 20 * b[:, 8 + i],
                            recent=b[:, 14 + i],
                            pre=b[:, 17 + i] if i else b[:, 14],
                        )
                        np.testing.assert_allclose(
                            [y[n][0] for n in ["coverage", "width", "IS"]],
                            [ref[policy + s] for s in ["", "width", "score"]],
                            atol=1e-10,
                        )
                        if i:
                            row = measures(dict(**u, policy=policy), y)
                            block.append(row)
                            for lam in lambdas:
                                scores.append(
                                    dict(
                                        **u,
                                        policy=policy,
                                        penalty=lam,
                                        IS=y["width"][0] + lam * y["d"][0],
                                    )
                                )
                    for l, r in ["WX", "WP", "PX"]:
                        i, t = pol.index(l), pol.index(r)
                        dc = 100 * (b[:, i] - b[:, t])
                        dw = b[:, 4 + i] - b[:, 4 + t]
                        row = measures(dict(**u, contrast=l + "-" + r), dict(deltaC=dc, deltaWidth=dw))
                        row.update(
                            pp_per_01SD=0.1 * dc[0] / dw[0],
                            more_expensive=l if dw[0] > 0 else r,
                            denominator_crosses_zero=row["deltaWidth_lo"] <= 0 <= row["deltaWidth_hi"],
                        )
                        eff.append(row)
                for row in block:
                    row["pareto"] = not any(
                        z["width"] <= row["width"]
                        and z["coverage"] >= row["coverage"]
                        and (z["width"] < row["width"] or z["coverage"] > row["coverage"])
                        for z in block
                    )
                    cells.append(row)
    write("wp4_pareto_gains", cells)
    write("wp4_width_efficiency", eff)
    write("wp4_budget_overlap", bud)
    write("wp4_gain_scores", scores)
    write("wp4_gain_crossovers", crosses)


if __name__ == "__main__":
    table4()
    frontier()
