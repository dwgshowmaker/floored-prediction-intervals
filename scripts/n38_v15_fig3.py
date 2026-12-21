"""Change the future parameter path with the first issued endpoints held fixed."""

from scripts.n38_v15_w25 import *


def signed_profile(a, x, vals):
    # Insert linear zero crossings, so positive and negative fill never overlap.
    cut = []
    for i in range(len(x) - 1):
        if vals[i] * vals[i + 1] < 0:
            cut.append(x[i] - vals[i] / (vals[i + 1] - vals[i]) * (x[i + 1] - x[i]))
    xx = np.sort(np.r_[x, cut])
    vv = np.interp(xx, x, vals)
    vv[np.abs(vv) < 1e-11] = 0
    for s, c in [(1, RED), (-1, BLUE)]:
        q = vv * s > 0
        for seq in np.split(np.where(q)[0], np.where(np.diff(np.where(q)[0]) != 1)[0] + 1):
            if len(seq) == 0:
                continue
            idx = slice(max(0, seq[0] - 1), seq[-1] + 2)
            y = vv[idx]
            lo, hi = np.minimum(y, 0), np.maximum(y, 0)
            ribbon(a, xx[idx], lo, hi, c, 0.045 if s == 1 else 0.81, 0.81 if s == 1 else 0.045)
            a.plot(xx[idx], y, c=ink(c), lw=0.92)


def draw():
    f = Sheet(205.6)
    delta = targets[1:] - targets[0]
    assert np.max(abs(delta)) < 0.6
    idx = [0, 2, 4, 1, 3, 5]
    cmap = fieldscale
    x0 = [13.2, 99.5]
    w = 67.3
    for j, h in enumerate([8, 16]):
        x = x0[j]
        label = x - 11.4
        f.letter(label, 3.1, "ab"[j])
        f.title(x, 3.25, "Target displacement at lead " + str(h))
        a = f.ax(x, 7.3, w, 25)
        im = tiles(
            a,
            delta[idx, j, :],
            interpolation="none",
            cmap=cmap,
            vmin=-0.6,
            vmax=0.6,
            origin="upper",
            aspect="auto",
        )
        a.set(xticks=[], yticks=np.arange(6), yticklabels=["−4", "−8", "−16", "+4", "+8", "+16"])
        flat(a)
        a.tick_params(axis="y", labelsize=6.8, pad=2.55)
        for i in [0.5, 1.5, 2.5, 3.5, 4.5]:
            a.axhline(i, c="white", lw=1.2 if i == 2.5 else 0.58)
        if j == 0:
            a.set_ylabel("Signed ramp (steps)", labelpad=1.5)
        a.add_patch(Rectangle((-0.5, 0.5), 64, 1, fc="none", ec=G, lw=0.56, clip_on=False, zorder=4))
        if j == 1:
            f.bar(im, 168.6, 7.3, 1.9, 25, [-0.6, -0.3, 0, 0.3, 0.6], axis="vertical", sz=6.5)
            f.txt(170, 3.35, r"$\Delta u$", 7.45, "center")
        f.letter(label, 37.10, "cd"[j])
        f.title(x, 37.30, r"Eight-step decrease in $\theta$")
        f.txt(x + w, 37.25, f"Lead {h}", 7.15, "right", G)
        a = f.ax(x, 41.60, w, 19.8)
        a.set(
            xlim=(-0.5, 63.5),
            ylim=(-0.395, 0.395),
            xticks=[],
            yticks=[-0.3, 0, 0.3],
            yticklabels=["−0.3", "0", "0.3"],
        )
        if not j:
            a.set_ylabel(r"$\Delta u$", labelpad=1.6)
        frame(a)
        a.axhline(0, c=G, lw=0.5)
        for p in [16, 32, 48]:
            a.axvline(p, color=hair, ls=(0, (2, 2)), lw=0.55, zorder=0.5)
        signed_profile(a, np.arange(64), delta[2, j])
        # Coloured cells mean a miss. Empty light cells are hits.
        b = f.ax(x, 65.20, w, 15.9)
        b.set(
            ylim=(3.5, -0.5),
            xlim=(-0.5, 63.5),
            xticks=[0, 16, 32, 48, 63],
            yticks=range(4),
            yticklabels=list("OXWP"),
            xlabel="Site index",
        )
        flat(b)
        b.tick_params(axis="x", length=1.9, pad=2.1)
        b.tick_params(axis="y", pad=2.2)
        for l, c in enumerate([STEEL, X, W, P]):
            mask = masks[3, j, l]
            for site, good in enumerate(mask):
                b.add_patch(
                    Rectangle(
                        (site - 0.485, l - 0.445),
                        0.97,
                        0.89,
                        edgecolor="none",
                        facecolor="#EBEFF1" if good else c,
                    )
                )
            at(b, 65.15, l, str((~mask).sum()), ink(c), 6.95, "left", weight="bold", clip_on=False)
            b.get_yticklabels()[l].set_color(ink(c))
            b.get_yticklabels()[l].set_weight("bold")
        at(b, 67.4, -0.885, "Misses", G, 6.15, clip_on=False)
    for i, c in enumerate([BLUE, ORANGE]):
        x = [58, 92][i]
        gradient_key(f, x, 92.30, 6.7, 2.8, c)
        f.txt(x + 8, 93.70, r"Decreasing $\theta$" if not i else r"Increasing $\theta$", 7.15)
    for j, h in enumerate([8, 16]):
        x = x0[j]
        label = x - 11.4
        f.letter(label, 98.20, "ef"[j])
        f.title(x, 98.40, "First-issue loss of O coverage, lead " + str(h))
        a = f.ax(x, 102.40, w, 20.3)
        a.set(
            xlim=(-0.48, 2.48),
            xticks=[0, 1, 2],
            xticklabels=["4", "8", "16"],
            ylim=(0, 64),
            yticks=[0, 20, 40, 60],
        )
        if not j:
            a.set_ylabel("Loss (pp)")
        for z, r in enumerate([4, 8, 16]):
            k = []
            for i, c in enumerate([BLUE, ORANGE]):
                row = match(
                    "n37_first_change",
                    method="AC",
                    history="S",
                    h=h,
                    branch=(-1 if not i else 1) * r,
                    quartile=0,
                )
                mid, lo, hi = -ci(row, "dO")[[0, 2, 1]]
                xx = z + (0.14 if i else -0.14)
                gradrect(a, xx - 0.122, xx + 0.122, 0, mid, c, low=0.16, high=0.91)
                a.errorbar(
                    xx,
                    mid,
                    yerr=[[mid - lo], [hi - mid]],
                    fmt="none",
                    ecolor=mix(c, K, 0.45),
                    elinewidth=0.8,
                    capsize=1.8,
                    capthick=0.7,
                    zorder=2,
                )
                k.append(mid)
            at(a, z, max(k) + 7.1, f"{np.mean(k):.2f}", K, 6.85)
    legend(
        f,
        [
            handle(X, "X   Baseline", "-", "o", "white", 3.25),
            handle(P, "P   Own feedback", "-", "s", "white", 3.05),
            handle(ink(W), "W   Shadow", (0, (3.3, 2.0)), "^", "white", 3.35, 1.05),
        ],
        90.5,
        130.10,
        3,
        columnspacing=1.7,
        fontsize=7.15,
    )
    for j, h in enumerate([8, 16]):
        x = x0[j]
        label = x - 11.4
        f.letter(label, 134.80, "gh"[j])
        f.title(x, 135.00, "Onset coverage at lead " + str(h))
        b = f.ax(x, 139.00, w, 23.2)
        b.set(
            xlim=(-0.48, 2.48),
            xticks=[0, 1, 2],
            xticklabels=["4", "8", "16"],
            xlabel="Ramp duration (steps)",
            ylim=(24, 106),
            yticks=[40, 60, 80, 100],
        )
        frame(b)
        zero(b, 90)
        if not j:
            b.set_ylabel("Coverage (%)")
        for i, c, ls, mk, offset in [
            ("W", ink(W), (0, (3.3, 2.0)), "^", -0.092),
            ("X", X, "-", "o", 0),
            ("P", P, "-", "s", 0.092),
        ]:
            v = np.array([ci(raw(0, 0, r, h, i), "coverage") for r in [4, 8, 16]])
            points = np.arange(3) + offset
            b.fill_between(points, v[:, 1], v[:, 2], fc=c, alpha=0.17, lw=0, zorder=1)
            b.plot(points, v[:, 0], color=c, ls=ls, lw=1.05, zorder=1.5)
            b.errorbar(
                points,
                v[:, 0],
                yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                fmt=mk,
                mfc="white",
                mec=c,
                ms=2.65,
                mew=0.66,
                ecolor=c,
                elinewidth=0.78,
                capsize=2.35,
                capthick=0.64,
                zorder=3,
            )
            if i == "P":
                for k0 in range(3):
                    at(
                        b,
                        points[k0],
                        v[k0, 0] - (12.7 if j == 0 and k0 == 2 else 9.25),
                        f"{v[k0, 0]:.2f}",
                        ink(P),
                        6.95,
                        weight="bold",
                    )
    # Compare the same family and fit averages before differencing across leads.
    f.letter(1.45, 176.10, "i")
    f.title(7.4, 176.30, "Paired change from a 4- to a 16-step ramp (pp)")
    f.letter(97.3, 176.10, "j")
    f.title(103.3, 176.30, "Change at lead 16 minus lead 8 (pp)")
    top = 183.65
    dy = 5.65
    for x, lab in [(21, "Lead 8"), (62.2, "Lead 16"), (108, "Mean"), (146, "Paired 95% CI")]:
        f.txt(x, 181.20, lab, 7.0, "center", G)
    for k0 in [0, 1, 2, 3]:
        for x1, x2 in [(1.6, 94.2), (97.65, 175.7)]:
            hline(f, x1, x2, top + dy * k0, hair if k0 == 1 else fog)
    hist = [f.ax(x, top, 25.8, dy * 3) for x in [28, 68.4]]
    forest = f.ax(120, top, 54.9, dy * 3)
    for j, ax in enumerate(hist + [forest]):
        ax.set(yticks=[], ylim=(2.5, -0.5))
        ax.spines["left"].set_visible(False)
        ax.set_facecolor("none")
        ax.tick_params(pad=1.75, length=1.85, labelsize=6.8)
        ax.axvline(0, color=G, ls=(0, (2.4, 2.1)), lw=0.48, zorder=1)
        if j < 2:
            ax.set(xlim=(-8, 70), xticks=[0, 20, 40, 60])
        else:
            ax.set(xlim=(-50, 1.5), xticks=[-50, -40, -30, -20, -10, 0])
    step = cov[3, 0, 0] - cov[1, 0, 0]
    dx, dp = step[:, :, 1], step[:, :, 3]
    assert (dp[0] > dp[1]).all() and (dp[1] > 0).all()
    bins = np.arange(-8, 71, 2)
    for k0, (label, vals, c, mk) in enumerate(
        [("X", dx, X, "o"), ("P", dp, P, "s"), ("N", dp - dx, K, "D")]
    ):
        center = top + dy * (k0 + 0.5)
        f.txt(1.7, center, label if k0 < 2 else "P − X", 7.2, co=ink(c), bold=True)
        for j, values in enumerate(vals):
            assert values.shape == (160,)
            f.txt([26.05, 66.8][j], center, mark(values.mean(), 2), 7.1, "right")
            a = hist[j]
            freq, _ = np.histogram(values, bins=bins)
            assert freq.sum() == 160
            a.axhline(k0 + 0.365, color=hair, lw=0.35, zorder=0)
            for p0, q in zip(bins, freq):
                if q:
                    gradrect(
                        a,
                        p0,
                        p0 + 1.95,
                        k0 + 0.365,
                        k0 + 0.365 - 0.762 * q / freq.max(),
                        c if k0 < 2 else G,
                        low=0.23,
                        high=0.92,
                        edge=False,
                    )
            a.plot([values.mean()] * 2, [k0 - 0.413, k0 + 0.37], color=ink(c), lw=0.78, zorder=3)
        estimate, lo, hi = ci(match("components", component=label), "full")
        np.testing.assert_allclose((vals[1] - vals[0]).mean(), estimate, atol=1e-9)
        if k0 == 2:
            t1 = match("n37_tests", method="AC", id="T1")
            np.testing.assert_allclose([estimate, lo, hi], [t1[t] for t in ["pp", "lo", "hi"]])
        f.txt(114.8, center, mark(estimate, 2), 7.25, "right", ink(c), k0 == 2)
        gradrect(
            forest, 0, estimate, k0 - 0.23, k0 + 0.23, c if k0 < 2 else STEEL, True, 0.04, 0.56, False
        )
        forest.errorbar(
            estimate,
            k0,
            xerr=[[estimate - lo], [hi - estimate]],
            color=ink(c),
            fmt=mk,
            mfc=c,
            ms=3.15,
            mew=0.68,
            capsize=1.88,
            elinewidth=0.85,
            zorder=3,
        )
    f.save("Fig3")


if __name__ == "__main__":
    draw()
