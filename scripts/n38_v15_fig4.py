"""History changes the relative lead comparison. All dots are paired observations."""

from scripts.n38_v15_w25 import *


def marginals(f, x, y, w, h, L, B, u, v, c):
    # Fixed two-point bins. Each horizontal and vertical scale is shared across panels.
    ax = f.ax(x, y - 5.3, w, 4.8)
    ax.set_axis_off()
    ax.set(xlim=L, ylim=(0, 33))
    a = f.ax(x + w + 0.45, y, 4.7, h)
    a.set_axis_off()
    a.set(ylim=B, xlim=(0, 33))
    for z, b, hori in [(u, L, False), (v, B, True)]:
        s, e = np.histogram(z, bins=np.arange(b[0], b[1] + 0.1, 2))
        assert s.sum() == len(z)
        for i, n in enumerate(s):
            if hori:
                gradrect(a, 0, n, e[i], e[i + 1] - 0.12, c, True, 0.12, 0.87, False)
            else:
                gradrect(ax, e[i], e[i + 1] - 0.12, 0, n, c, False, 0.12, 0.87, False)
        assert s.max() <= 33


def density(a, v, ref, t, bw, side, c, percent):
    # Reflect at 0 and, for coverage, at 100. Only the outer trace represents density.
    def kern(delta):
        return np.mean(np.exp(-0.5 * (delta / bw) ** 2), axis=1) / (bw * np.sqrt(2 * np.pi))

    d = ref[:, None]
    p = kern(d - v) + kern(d + v)
    if percent:
        p += kern(d + v - 200)
    assert abs(np.trapezoid(p, ref) - 1) < 0.004
    base = t + side * 0.012
    edge = t + side * 0.409
    curve = base + (edge - base) * p / p.max()
    verts = np.vstack([[ref[0], base], np.column_stack([ref, curve]), [ref[-1], base]])
    patch = mpl.patches.Polygon(verts, closed=True, transform=a.transData)
    mesh = gradmesh(a, [ref[0], ref[-1]], [base, edge], np.array([[0.10, 0.10], [0.93, 0.93]]), c, z=0.8)
    mesh.set_clip_path(patch)
    a.plot(ref, np.where(p > p.max() * 0.003, curve, np.nan), lw=0.48, c=c, zorder=2)
    a.plot([v.mean()] * 2, [base, edge], lw=0.77, c=ink(c), zorder=3)


def draw():
    f = Sheet(161)
    for i, title in enumerate([r"Fixed $\theta$", r"Eight-step ramp to $1.5A$"]):
        k = [1.6, 91.8][i]
        f.title(k, 2.7, title)
        hline(f, k, k + 84.6, 5.65)
    f.txt(175.9, 2.7, r"$\Delta N=N_{16}-N_8$  (pp)", 7.35, "right", G)
    L = (-18, 54)
    B = (-66, 24)
    w = 31.5
    ht = 32.6
    for i, (z, m) in enumerate([(0, 0), (0, 1), (2, 0), (2, 1)]):
        x = [12, 51, 101.6, 140.6][i]
        y = 19.6
        label, c, mk = methods[m]
        c = BLUE if not m else ORANGE
        f.letter(x - (10.3 if not m else 1.2), 9.2, "abcd"[i])
        f.title(x + (5.1 if m else 0), 9.4, label)
        u, v = gap[z, :2, m]
        n = ((u > 0) & (v < 0)).sum()
        assert n == [158, 156, 150, 122][i]
        f.txt(x + w + 2.35, 9.4, f"{n}/160", 7.35, "right", ink(c), bold=True)
        a = f.ax(x, y, w, ht)
        a.set(xlim=L, ylim=B, xticks=[0, 20, 40], yticks=[-60, -40, -20, 0, 20])
        frame(a)
        a.tick_params(pad=1.6, length=1.9)
        if not m:
            a.set_ylabel(r"$\Delta N$, 192 steps (pp)", labelpad=1.45)
        else:
            a.tick_params(labelleft=False)
        a.set_xlabel(r"$\Delta N$, 48 steps (pp)", labelpad=1.7)
        a.add_patch(
            Rectangle((0, B[0]), L[1], -B[0], fc=mix(GOLD, "white", 0.815), ec="none", zorder=-2)
        )
        a.axvline(0, c=G, lw=0.52, zorder=0)
        a.axhline(0, c=G, lw=0.52, zorder=0)
        a.scatter(
            u, v, s=[6.6, 8.6][m], marker=mk, alpha=0.74, fc=c, ec="white", linewidths=0.24, zorder=2
        )
        marginals(f, x, y, w, ht, L, B, u, v, c)
    f.f.add_artist(
        Rectangle(
            (0.145, 1 - 66.1 / f.h),
            0.028,
            2.6 / f.h,
            fc=mix(GOLD, "white", 0.73),
            ec=GOLD,
            lw=0.45,
            transform=f.f.transFigure,
        )
    )
    f.txt(32, 64.95, r"$N_8<N_{16}$ at 48 steps and $N_8>N_{16}$ at 192 steps", 7.05, co=G)
    f.txt(154, 64.95, "Eight-step ramp  (e–g)", 7.05, "center", G)
    top = 79.8
    dy = 6.05
    bottom = top + dy * 12
    for i, (l, r, name) in enumerate(
        [
            (1.6, 79.1, "Onset coverage (%)"),
            (82.25, 126.4, "Paired difference (pp)"),
            (130, 176.5, "Onset width (SD)"),
        ]
    ):
        f.letter(l, 70.6, "efg"[i])
        f.title(l + 6.5, 70.7, name)
        for n in range(0, 13, 2):
            hline(
                f,
                (l + 15 if i == 0 and n % 4 == 2 else l),
                r,
                top + dy * n,
                fog if n % 4 == 0 else hair,
                0.55 if n % 4 == 0 else 0.36,
            )
    for x, name in [(1.6, "History"), (17.8, "Model"), (31.8, "Lead")]:
        f.txt(x, 76.4, name, 6.8, co=G)
    for base in [44, 134.0]:
        for j, c in enumerate([X, P]):
            f.txt(base + 9.0 * j, 76.4, "XP"[j], 7.05, "center", ink(c), True)
    for x in [68.75, 162.5]:
        f.txt(x, 76.4, "Families", 6.9, "center", G)
    f.txt(87.45, 76.4, "P − X", 7.0, "center", G)
    f.txt(110.7, 76.4, "95% CI", 6.9, "center", G)
    axes = [f.ax(x, top, w, dy * 12) for x, w in [(57.8, 21.3), (95.0, 31.4), (148.4, 28.1)]]
    for i, (a, r, ticks) in enumerate(
        zip(
            axes,
            [(20, 102), (-40, 10), (0, 3.1)],
            [[25, 50, 75, 100], [-40, -30, -20, -10, 0, 10], [0, 1, 2, 3]],
        )
    ):
        a.set(ylim=(11.5, -0.5), xlim=r, yticks=[], xticks=ticks)
        a.spines["left"].set_visible(False)
        a.tick_params(pad=2, length=2, labelsize=6.72)
        a.patch.set_alpha(0)
        if i == 1:
            a.axvline(0, c=G, ls=(0, (3, 2)), lw=0.52)
    for j, lab in enumerate(["48 steps", "192 steps", "Reset"]):
        f.txt(1.6, top + dy * (4 * j + 2), lab, 7.05, bold=True)
        for m, (name, c, mk) in enumerate(methods):
            k = j * 4 + 2 * m
            f.txt(19, top + (k + 1) * dy, name, 7.2, co=ink(c), bold=True)
            for l, h in enumerate([8, 16]):
                i = k + l
                y = top + (i + 0.5) * dy
                f.txt(35.0, y, str(h), 7.1, "center")
                for q, (arr0, b, a, ref, bw) in enumerate(
                    [
                        (cov, 44, axes[0], np.linspace(0, 100, 220), 2.1),
                        (wid, 134, axes[2], np.linspace(0, 3.1, 246), 0.051),
                    ]
                ):
                    a.axhline(i, color=hair, lw=0.33, zorder=0)
                    for v, (cid, cc) in enumerate([(1, X), (3, P)]):
                        data = arr0[2, j, m, l, :, cid]
                        assert data.min() >= a.get_xlim()[0] and data.max() <= a.get_xlim()[1]
                        f.txt(b + 9 * v, y, f"{data.mean():.{q + 1}f}", 7.05, "center", ink(cc))
                        density(a, data, ref, i, bw, 2 * v - 1, cc, q == 0)
                n, lo, hi = ci(eff(m, j, 8, h), "N")
                f.txt(93.0, y, mark(n, 2), 7.05, "right")
                a = axes[1]
                gradrect(a, 0, n, i - 0.233, i + 0.233, c, True, 0.025, 0.69, False)
                a.errorbar(
                    n,
                    i,
                    xerr=[[n - lo], [hi - n]],
                    fmt=mk,
                    color=ink(c),
                    mec=ink(c),
                    mew=0.48,
                    ms=3.2 + 0.5 * m,
                    mfc=c,
                    capsize=2.1,
                    elinewidth=0.83,
                    zorder=3,
                )
    f.save("Fig4")


if __name__ == "__main__":
    draw()
