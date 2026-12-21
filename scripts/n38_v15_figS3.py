"""Additional coverage, gain dependence and the choice of issue window."""

from scripts.n38_v15_w25 import *


def draw():
    f = Sheet(169)
    cells = []
    for m in [0, 1]:
        for j in [0, 1]:
            for h in [8, 16]:
                v = []
                for r in [4, 8, 16]:
                    o, x, p = (raw(m, j, r, h, q)["coverage"] for q in "OXP")
                    n = eff(m, j, r, h)["N"]
                    assert abs(p - x - n) < 1.0e-7
                    v.append([o - x, p - o, n])
                cells.append(v)
    dat = np.array(cells)
    assert (dat[:, :, 0] * dat[:, :, 2] > 0).all()
    np.testing.assert_allclose(
        [dat[:, :, 1].min(), dat[:, :, 1].max()], [0.0465087890625, 3.80291748046875]
    )
    f.txt(2, 6.3, "Model", 6.7, co=G)
    f.txt(15.7, 6.3, "History", 6.7, co=G)
    f.txt(31.5, 6.3, "Lead", 6.7, co=G)
    for z in range(8):
        y = 9.5 + 5.53 * (z + 0.5)
        f.txt(34.8, y, str([8, 16][z % 2]), 7.1, "center")
        if not z % 2:
            f.txt(20.35, y + 2.76, ["48", "192"][z // 2 % 2], 7.2, "center", bold=True)
        if not z % 4:
            f.txt(5.78, y + 8.30, ["AC", "MP"][z // 4], 7.5, "center", ink([AC, MP][z // 4]), True)
    for z in range(0, 9, 2):
        hline(f, 1.8 if z % 4 == 0 else 15.1, 39.2, 9.5 + 5.53 * z, hair if z % 4 else fog)
    for i, k in enumerate([r"$C(O)-C(X)$", r"$C(P)-C(O)$", r"$C(P)-C(X)$"]):
        x = [41, 87.4, 133.8][i]
        w = 32.1
        f.letter(x, 4.5, "abc"[i])
        f.title(x + 5.65, 4.7, k + "  (pp)")
        a = f.ax(x, 9.5, w, 5.53 * 8)
        v = dat[:, :, i]
        scalar = i == 1
        im = tiles(
            a,
            v,
            cmap=coverage_scale if scalar else diverge,
            vmin=0 if scalar else -45,
            vmax=4 if scalar else 45,
            interpolation="none",
            aspect="auto",
        )
        flat(a)
        a.set(yticks=[], xticks=[0, 1, 2], xticklabels=["4", "8", "16"], xlabel="Duration (steps)")
        for n in [0.5, 1.5]:
            a.axvline(n, c="white", lw=0.65)
        for n in range(7):
            a.axhline(n + 0.5, c="white", lw=1.6 if n == 3 else 0.98 if n % 2 else 0.52)
        for y, row in enumerate(v):
            for z, val in enumerate(row):
                at(a, z, y, (f"{val:.2f}" if scalar else mark(val, 1)), contrast(im.to_rgba(val)), 7.0)
        f.bar(
            im,
            x + w + 1.5,
            9.5,
            1.7,
            5.53 * 8,
            [0, 1, 2, 3, 4] if scalar else [-45, -20, 0, 20, 45],
            "vertical",
            6.55,
        )
    legend(
        f,
        [
            handle(X, "X   Baseline", "-", "o", "white", 3.35),
            handle(ink(W), "W   Shadow", (0, (3.2, 2)), lw=1.03),
            handle(P, "P   Own feedback", "-", "s", "white", 3.05),
        ],
        90,
        68,
        3,
        fontsize=7.25,
        columnspacing=1.8,
    )
    leg = []
    for m, name in enumerate(M):
        x = [12.6, 101.3][m]
        w = 73.2
        f.letter(x - 11.1, 72.8, "de"[m])
        f.title(x, 73, name + "   Coverage at lead 8")
        a = f.ax(x, 77, w, 29)
        a.set(
            xlim=(-0.22, 5.22),
            xticks=range(6),
            ylim=(10, 100),
            yticks=[20, 40, 60, 80, 100],
            xlabel=r"Gain coefficient, $\rho$",
        )
        if not m:
            a.set_ylabel("Coverage (%)")
        g = sorted(rows("n37_gains", method=name, history="S", h=8, ramp=8), key=lambda r: r["rho"])
        a.set_xticklabels([f"{r['rho']:.3f}" for r in g], fontsize=6.9)
        for i, c, ls, mk in [("X", X, "-", "o"), ("W", ink(W), (0, (3.2, 2)), None), ("P", P, "-", "s")]:
            vals = np.array([ci(r, i) for r in g])
            bandline(a, np.arange(6), vals, c, ls, mk, 3.4, True, 1.14)
        frame(a)
        zero(a, 90)
        at(a, 0.03, 84.2, "90% target", G, 6.65, "left")
        f.letter(x - 11.1, 125, "fg"[m])
        f.title(x, 125.2, name + "   Lead contrast by issue window")
        a = f.ax(x, 129.2, w, 29.1)
        a.set(
            xlim=(-0.16, 2.16),
            xticks=[0, 1, 2],
            xticklabels=["4", "8", "16"],
            ylim=(-62, 40),
            yticks=[-60, -40, -20, 0, 20, 40],
            xlabel="Ramp duration (steps)",
        )
        frame(a)
        zero(a)
        if not m:
            a.set_ylabel(r"$N_{16}-N_8$ (pp)")
        for j, c in enumerate([X, P]):
            for q, win in enumerate(["early", "common8"]):
                v = np.array([ci(ns("contrast", m, j, r, win=win), "D") for r in (4, 8, 16)])
                ls = ["-", (0, (3, 2))][q]
                mk = ["o", "s"][q]
                ms = [3.65, 3.2][q]
                a.plot(
                    range(3),
                    v[:, 0],
                    ls=ls,
                    marker=mk,
                    ms=ms,
                    lw=1.1,
                    color=c,
                    mfc="white" if q else c,
                    mew=0.72,
                    zorder=4,
                )
                a.errorbar(
                    range(3),
                    v[:, 0],
                    yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                    fmt="none",
                    ecolor=ink(c),
                    capsize=1.85,
                    elinewidth=0.77,
                    capthick=0.67,
                    zorder=3,
                )
                if not m:
                    lab = ["48 steps", "192 steps"][j] + ["   /   first $h$", "   /   first 8"][q]
                    leg.append(handle(c, lab, ls, mk, "white" if q else c, ms, 1.03))
        if not m:
            at(a, 1.89, 22.2, mark(ns("contrast", 0, 0, 16, win="common8")["D"], 2), X, 6.9, "right")
            at(a, 1.89, -15.4, mark(ns("contrast", 0, 0, 16, win="early")["D"], 2), X, 6.9, "right")
    legend(f, leg, 89, 119.9, 4, fontsize=6.9, handlelength=1.4, columnspacing=1.55)
    f.save("FigS3")


if __name__ == "__main__":
    draw()
