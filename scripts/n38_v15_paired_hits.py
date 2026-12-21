"""Paired hits at each lead. The middle row uses exact, area-proportional rectangles."""

from scripts.n38_v15_style import *

f = Sheet(150)
both, neither, lose, gain = ICE, GOLD, BLUE, RED
legend(
    f,
    [
        handle(X, "Baseline X", "-", lw=1.9),
        handle(P, "Own feedback P", "-", lw=1.9),
        handle(K, "No drift", (0, (3, 1.7)), lw=0.84),
        handle(G, r"Drift to $1.5A$", "-", lw=1.9),
    ],
    91.8,
    3.1,
    4,
    fontsize=7.55,
    columnspacing=1.9,
)


def counts(m, h, r):
    t = match("direct", method=m, h=h, arm="R", amp=r)
    n, won, lost = map(int, (t["total"], t["won"], t["lost"]))
    assert n == 5 * 160 * 64 * h
    e = cell(m, h, r)
    xx = round(n * e["X"])
    joint = np.array([xx - lost, lost, won, n - xx - won])
    assert joint.min() >= 0 and joint.sum() == n and abs(n * e["P"] - (xx - lost + won)) < 1e-4
    assert abs(100 * (won - lost) / n - e["N"]) < 1.0e-7
    return joint


for j, (m, _, _) in enumerate(methods):
    x = [12, 101][j]
    w = 73.6
    for z, (top, desc) in enumerate(
        [
            (9.0, "Mean interval width at lead 16"),
            (57.5, "Paired outcomes at lead 16"),
            (106.7, "Gains and losses across leads"),
        ]
    ):
        f.letter(x - 10.5, top, "abcdef"[2 * z + j])
        f.title(x, top + 0.15, m + "   " + desc)
    a = f.ax(x, 13.4, w, 30.6)
    a.set(
        xlim=(-16.2, 16.2),
        ylim=(0, 1.92),
        xticks=[-16, -8, 0, 8, 16],
        yticks=[0, 0.5, 1, 1.5],
        xlabel="Issue time from onset (steps)",
    )
    frame(a)
    thin_axis(a, [0.25, 0.75, 1.25, 1.75])
    a.set_yticklabels(["0", "0.5", "1.0", "1.5"])
    if j == 0:
        a.set_ylabel("Interval width (SD)")
    a.axvspan(0, 16, color=Shade, alpha=0.74, lw=0)
    for s in [0]:
        a.axvline(s, c=G, lw=0.64, ls=(0, (2.6, 2.4)))
    for p, c in [("X", X), ("P", P)]:
        for r in [1.5, 0.0]:
            a0 = traces(m, r)
            y = arr(a0, p + "W")
            np.testing.assert_allclose(y[16:32].mean(), cell(m, 16, r)[p + "early_W"], atol=1e-7)
            a.plot(
                arr(a0, "t") - 48,
                y,
                color=c if r else K,
                ls="-" if r else (0, (3.0, 2.5)),
                lw=2.25 if r else 0.86,
                zorder=2 if r else 3,
            )
    delta = cell(m, 16, 1.5)["Xearly_W"] - cell(m, 16, 0)["Xearly_W"]
    at(a, -15.1, 1.71, r"$\Delta$ width of X = " + mark(delta, 4) + " SD", ink(X), 7.1, "left")
    # Rectangle width is Pr(X status). Height is Pr(P status | X status).
    b = f.ax(x, 62, w, 33)
    b.set(xlim=(0, 1), ylim=(0, 1), yticks=[], xticks=[])
    flat(b)
    nums = counts(m, 16, 1.5)
    vals = nums / nums.sum()
    l = vals[:2].sum()
    r = 1 - l
    for start, width, idx, txt in [(0, l, 0, "X hit"), (l, r, 2, "X miss")]:
        for k in [0, 1]:
            i = idx + k
            height = vals[i] / width
            y = 0 if k else 1 - height
            label = ["Both", "X only", "P only", "Neither"][i]
            fc = [both, lose, gain, neither][i]
            co = K if i in (0, 3) else "white"
            b.add_patch(
                Rectangle((start, y), width, height, facecolor=fc, lw=0.75, ec="white", clip_on=False)
            )
            xc = start + width / 2
            at(
                b,
                xc,
                y + height / 2 + 0.072,
                label + "  " + format(100 * vals[i], ".1f") + "%",
                co,
                7.0 if idx == 2 else 7.55,
                weight="bold",
            )
            at(b, xc, y + height / 2 - 0.075, f"{nums[i]:,}", co, 7.2)
        at(b, start + width / 2, -0.103, txt + "   " + format(100 * width, ".1f") + "%", G, 7.15)
    c = f.ax(x, 111.8, w, 27.2)
    c.set(
        xlim=(-44, 44),
        ylim=(3.5, -0.5),
        yticks=range(4),
        yticklabels=[1, 4, 8, 16],
        xticks=[-40, -20, 0, 20, 40],
        xlabel="Share of site forecasts (%)",
    )
    c.set_xticklabels([40, 20, 0, 20, 40])
    if not j:
        c.set_ylabel("Lead (steps)")
    c.spines["left"].set_visible(False)
    c.tick_params(axis="y", length=0)
    for i, h in enumerate([1, 4, 8, 16]):
        for rr, offs in [(0, -0.166), (1.5, 0.166)]:
            n = counts(m, h, rr)
            for k, sign, c0 in [(1, -1, lose), (2, 1, gain)]:
                delta = sign * 100 * n[k] / n.sum()
                if rr:
                    gradrect(
                        c, 0, delta, i + offs - 0.125, i + offs + 0.125, c0, horizontal=True, low=0.22
                    )
                else:
                    c.barh(i + offs, delta, height=0.244, color="white", edgecolor=c0, lw=0.58)
    c.axvline(0, c=K, lw=0.57)
    at(c, -27, -0.53, "X only", lose, 7.45, weight="bold", clip_on=False)
    at(c, 27, -0.53, "P only", gain, 7.45, weight="bold", clip_on=False)
legend(
    f,
    [Patch(fc="white", ec=G, lw=0.62, label="No drift"), Patch(fc=G, label=r"$1.5A$")],
    89.5,
    102.15,
    2,
    fontsize=7.2,
)
f.save("PairedHits")
