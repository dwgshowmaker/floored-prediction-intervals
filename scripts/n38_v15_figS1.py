"""Observed drift/lead grid, signed decomposition with uncertainty and paired family plot."""

from scripts.n38_v15_style import *


def draw():
    f = Sheet(151)
    amps = [0, 0.5, 1, 1.5]
    hs = [1, 4, 8, 16]
    gain, feedback = STEEL, RED
    for j, (x, txt) in enumerate(
        [(12.5, "Offline coverage (%)"), (70.8, "Net effect, AC (pp)"), (124.5, "Net effect, MP (pp)")]
    ):
        f.letter(x - 11, 3.0, "abc"[j])
        f.title(x, 3.25, txt)
        a = f.ax(x, 7.7, 43, 31.3)
        q = np.array(
            [[cell("AC" if j < 2 else "MP", h, r)["N" if j else "O"] for r in amps] for h in hs]
        )
        if j == 0:
            q *= 100
            cm = coverage_scale
            vmin = 50
            vmax = 100
        else:
            cm = diverge
            vmin = -40
            vmax = 40
        im = tiles(a, q, vmin=vmin, vmax=vmax, cmap=cm, aspect="auto", interpolation="none")
        for k in [0.5, 1.5, 2.5]:
            a.axhline(k, c="white", lw=0.62)
            a.axvline(k, c="white", lw=0.62)
        flat(a)
        a.set(
            xticks=range(4),
            xticklabels=["0", "0.5", "1", "1.5"],
            yticks=range(4),
            yticklabels=hs,
            xlabel=r"Drift amplitude / $A$",
        )
        if not j:
            a.set_ylabel(r"Lead, $h$ (steps)")
        if j != 1:
            f.bar(
                im,
                x + 44.35,
                7.7,
                1.85,
                31.3,
                [50, 75, 100] if j == 0 else [-40, -20, 0, 20, 40],
                axis="vertical",
            )
        if j:
            assert np.array_equal(np.argwhere(q < 0), [[2, 3], [3, 3]])
            a.add_patch(Rectangle((2.505, 1.50), 0.985, 1.99, fill=False, ec=G, lw=0.7, clip_on=False))
        for ii in range(4):
            for jj in range(4):
                v = q[ii, jj]
                rgb = im.to_rgba(v)[:3]
                at(a, jj, ii, (mark(v) if j else f"{v:.1f}"), contrast(rgb), 7.35)
    # Bring G, Psi and their sum back to the same zero, for both methods.
    gradient_key(f, 57, 50.5, 6.8, 2.9, gain)
    gradient_key(f, 86, 50.5, 6.8, 2.9, feedback, True)
    f.txt(65.4, 51.95, r"Expansion $G$", 7.5)
    f.txt(94.4, 51.95, r"Feedback $\Psi$", 7.5)
    legend(f, [handle(K, r"Net $N$", "-", "o", "white", 3.8, 1.05)], 123.5, 51.95, 1, fontsize=7.5)
    for j, (m, co, mk) in enumerate(methods):
        x = [12.5, 101.5][j]
        w = 73
        f.letter(x - 11, 56.7, "de"[j])
        f.title(x, 56.8, m + "   Long-lead decomposition")
        a = f.ax(x, 60.8, w, 30.8)
        a.set(
            xlim=(-0.40, 3.4),
            xticks=range(4),
            xticklabels=["0", "0.5", "1", "1.5"],
            ylim=(-40, 27.5),
            yticks=[-40, -20, 0, 20],
            xlabel=r"Drift amplitude / $A$",
        )
        if not j:
            a.set_ylabel("Coverage change (pp)")
        thin_axis(a, [-30, -10, 10])
        a.axhline(0, color=K, lw=0.58, zorder=3)
        for term, c in [("G", gain), ("Psi", feedback)]:
            v = np.array([paired(m, -1, term, q) for q in amps])
            for i, val in enumerate(v[:, 0]):
                gradrect(a, i - 0.27, i + 0.27, 0.0, val, c, low=0.24, high=0.99)
            a.errorbar(
                np.arange(4),
                v[:, 0],
                yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                fmt="none",
                ecolor=mix(c, K, 0.48),
                lw=1.05,
                capsize=2,
                zorder=5,
            )
        v = np.array([paired(m, -1, "N", q) for q in amps])
        a.plot(range(4), v[:, 0], color=K, lw=1.1)
        for i, y in enumerate(v):
            whisk(a, i, y, open=True, size=4.0, zorder=7)
        at(a, 2.54, v[-1, 0] - 3, mark(v[-1, 0], 2), K, 7.15, "right")
    # Conditional differences for each simulated family; no smoothing, no fit.
    colors = [BLUE, ORANGE]
    legend(
        f,
        [
            handle(colors[0], r"Decrease in $\theta$", "None", "o", ms=3.6),
            handle(colors[1], r"Increase in $\theta$", "None", "^", ms=3.8),
        ],
        91.5,
        105,
        2,
        columnspacing=2.3,
        fontsize=7.5,
    )
    for j, (m, _, _) in enumerate(methods):
        x = [12.5, 101.5][j]
        w = 73
        f.letter(x - 11, 109, "fg"[j])
        f.title(x, 109.2, m + "   Paired trajectory families")
        a = f.ax(x, 113.4, w, 27.2)
        a.set(
            xticks=[0, 10, 20, 30],
            xlim=(-6.0, 36),
            ylim=(-50, 13),
            yticks=[-40, -20, 0],
            xlabel=r"Net effect without drift (pp)",
        )
        if not j:
            a.set_ylabel(r"Net effect at $1.5A$ (pp)")
        loss, sign = family(m, "K01")
        did, _ = family(m, "K02")
        y = -loss
        u = y - did
        a.add_patch(Rectangle((0, -50), 36, 50, fc=mix(GOLD, "white", 0.90), ec="none", zorder=-2))
        a.axhline(0, c=G, lw=0.60, zorder=0)
        a.axvline(0, c=G, lw=0.68, zorder=0)
        n = ((y < 0) & (u > 0)).sum()
        assert n == [149, 158][j]
        for d, mk, c in [(-1, "o", colors[0]), (1, "^", colors[1])]:
            idx = sign == d
            a.scatter(
                u[idx],
                y[idx],
                marker=mk,
                s=11.5 if d < 0 else 13.5,
                fc=c,
                alpha=0.79,
                edgecolor="white",
                lw=0.28,
                zorder=2,
            )
            a.scatter(u[idx], np.full(idx.sum(), -49), marker="|", s=7, linewidths=0.42, c=c, alpha=0.55)
            a.scatter(
                np.full(idx.sum(), 35.65), y[idx], marker="_", s=7, linewidths=0.42, c=c, alpha=0.55
            )
        at(a, 0.85, 8.35, f"{n}/160   sign reversals", K, 7.15, "left")
    f.save("FigS1")


if __name__ == "__main__":
    draw()
