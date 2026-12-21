"""Physical example, followed by aggregate paired coverage at a fixed lead."""

from scripts.n38_v15_style import *


def draw():
    f = Sheet(172)
    i = FIELD["issue"] < 192
    y = FIELD["issue"][i] - 48
    u0, u1 = FIELD["u0"][i], FIELD["u1"][i]
    du = u1 - u0
    assert abs(du).max() < 4 and max(abs(u0).max(), abs(u1).max()) < 3
    for j, (a0, letter, title, v, cm, lim) in enumerate(
        [
            (12, "a", r"Fixed $\theta$", u0, fieldscale, 3),
            (67.2, "b", r"Drifting $\theta$", u1, fieldscale, 3),
            (123.6, "c", r"Field separation", du, diverge.reversed(), 4),
        ]
    ):
        f.letter(a0 - (10.5 if j == 0 else 6.2), 3.05, letter)
        f.title(a0, 3.2, title)
        w = 45
        # The analytic ramp is sampled at the display times, not re-estimated.
        ax = f.ax(a0, 6.6, w, 10)
        ax.set(xlim=(-48, 143), xticks=[])
        ax.axvline(0, color=G, lw=0.53, ls=(0, (2.8, 2)))
        ax.spines["bottom"].set_visible(False)
        if j < 2:
            curve = 1.0 - 0.09 * j * (1.0 - np.cos(np.pi * np.clip(y / 8, 0, 1)))
            assert np.isclose(curve[-1], 1.0 if j == 0 else 0.82)
            ax.set(ylim=(0.78, 1.045), yticks=[0.82, 1], yticklabels=["0.82", "1.00"])
            ax.plot(y, curve, color=RED if j else BLUE, lw=1.12)
            if not j:
                ax.set_ylabel(r"$\theta$", labelpad=1.4)
        else:
            rms = np.sqrt((du**2).mean(1))
            assert np.all(rms[y <= 0] == 0) and rms.max() < 1.6
            ax.set(ylim=(-0.15, 1.75), yticks=[0, 1.5], yticklabels=["0", "1.5"])
            # Omit the flat, zero-area region from the gradient.
            k = y >= 0
            ribbon(ax, y[k], np.zeros(k.sum()), rms[k], RED, inner=0.04, outer=0.70)
            ax.plot(y, rms, c=ink(RED), lw=0.85)
            at(ax, 12, 1.37, r"RMS of $\Delta u$", K, 6.85, "left")
        ax.tick_params(pad=1.25, length=1.7, labelsize=6.65)
        a = f.ax(a0, 17.8, w, 30.3)
        im = a.imshow(
            v.T,
            origin="lower",
            extent=(y.min() - 0.5, y.max() + 0.5, -11 / 64, 22 - 11 / 64),
            aspect="auto",
            vmin=-lim,
            vmax=lim,
            cmap=cm,
            interpolation="bilinear",
            interpolation_stage="data",
        )
        box(a)
        a.contour(
            y,
            FIELD["x"],
            v.T,
            levels=[-1.5, 0, 1.5] if j < 2 else [-2, -1, 1, 2],
            colors=K,
            linewidths=0.34,
            linestyles="solid",
            alpha=0.5,
        )
        a.set_xlim(-48, 143)
        a.set(
            xticks=[-40, 0, 40, 80, 120],
            yticks=[0, 5.5, 11, 16.5],
            yticklabels=["0", "5.5", "11", "16.5"],
            xlabel=r"Time from onset (steps)",
        )
        if j == 0:
            a.set_ylabel(r"Position, $x$")
        else:
            a.tick_params(labelleft=False, left=False)
        a.tick_params(pad=1.7)
        a.axvline(0, c=K, lw=0.8, ls=(0, (2.8, 2.1)))
        if j > 0:
            x = a0 + w + 1.3
            cb = f.bar(im, x, 17.8, 1.85, 30.3, [-3, 0, 3] if j == 1 else [-4, 0, 4], axis="vertical")
            f.txt(x + 0.85, 15.3, r"$u$" if j == 1 else r"$\Delta u$", 7.55, "center")
    f.letter(1.5, 64, "d")
    f.title(12, 64.2, "Site coverage under drift")
    f.letter(91.2, 64, "e")
    f.title(102.8, 64.2, "Effect of the interval floor")
    a = f.ax(12, 74.7, 73, 32.5)
    b = f.ax(102.8, 74.7, 72.5, 32.5)
    t = np.arange(-16, 17)
    for ax in [a, b]:
        ax.set(
            xlim=(-16.25, 16.3),
            xticks=[-16, -8, 0, 8, 16],
            xlabel="Forecast issue time relative to onset (steps)",
        )
        frame(ax)
        ax.axvspan(0, 16, fc=Shade, alpha=0.72, zorder=-3)
        for x in (0,):
            ax.axvline(x, c=G, ls=(0, (2.5, 2)), lw=0.65, zorder=0.5)
    a.set(ylim=(20, 103), yticks=[20, 40, 60, 80, 100], ylabel="Site coverage (%)")
    b.set(ylim=(-32, 80), yticks=[-20, 0, 20, 40, 60], ylabel=r"Coverage difference, $P-X$ (pp)")
    T = 100 * F["timeline"]
    zero(a, 90)
    zero(b)
    at(a, -15.3, 85, "90% target", G, 6.8, "left")

    def line(ax, q, c, sty, marker=None):
        avg = q.mean(0)
        ax.fill_between(
            t,
            q.min(0),
            q.max(0),
            fc={BLUE: STEEL, ORANGE: GOLD, RED: RED}[c],
            alpha=0.28 if c != RED else 0.18,
            edgecolor="none",
        )
        ax.plot(
            t, avg, ls=sty, color=c, lw=1.42, marker=marker, markevery=4, ms=2.8, mew=0.7, mfc="white"
        )

    names = []
    for k, j, sty, desc, mk in [
        ("X", 3, "-", "Baseline", "o"),
        ("W", 6, (0, (4, 1.7)), "Shadow", None),
        ("P", 9, "-", "Own feedback", "s"),
    ]:
        q = T[1, :, :, j]
        line(a, q, col[k], sty, mk)
        names.append(handle(col[k], f"{k}  {desc}", sty, mk, "white", 3))
    legend(f, names, 48.4, 69.15, 3, columnspacing=1.08, fontsize=7)
    names = []
    for j, c, sty, desc in [(0, BLUE, (0, (4, 1.9)), "No drift"), (1, P, "-", r"Drift to $1.5A$")]:
        v = T[j, :, :, 9] - T[j, :, :, 3]
        line(b, v, c, sty)
        names.append(handle(c, desc, sty))
    legend(f, names, 139.2, 69.15, 2, fontsize=7)
    net = v.mean(0)
    b.plot([0, 3], net[[16, 19]], "o", color=P, mec="white", mew=0.75, ms=4.8, zorder=6)
    b.annotate(
        f"{net[16]:+.2f}",
        xy=(0, net[16]),
        xytext=(-3.2, 7.6),
        ha="right",
        color=ink(P),
        fontsize=7.25,
        arrowprops=dict(arrowstyle="-", lw=0.58, color=P, shrinkB=3),
    )
    b.annotate(
        mark(net[19], 2) + " at step 3",
        xy=(3, net[19]),
        xytext=(5.9, 9.35),
        ha="left",
        color=K,
        fontsize=7.2,
        arrowprops=dict(arrowstyle="-", lw=0.56, color=G, shrinkB=3),
    )
    # Distinguish the retrospective sign change from the first feedback at +16.
    b.axvline(3, color=ink(RED), lw=0.58, ls=(0, (1.5, 2.2)), ymin=0, ymax=0.85, zorder=0.5)
    b.plot([3, 3, 16, 16], [63.0, 66.2, 66.2, 63.0], color=G, lw=0.53)
    at(b, 9.5, 72, "13 steps", K, 7.0)
    at(b, 15.6, 58.3, "Verification at +16", K, 6.85, "right")
    b.set_xticks([-16, -8, 0, 3, 8, 16])
    # Width and the additional covered targets have the same issue clock as d,e.
    for i, (x, name) in enumerate(
        [(12, "Interval width"), (102.8, "Hits beyond the reference interval")]
    ):
        f.letter(x - 10.5, 121.8, "fg"[i])
        f.title(x, 122, name)
        a = f.ax(x, 130.6, 73 if not i else 72.5, 30.2)
        a.set(
            xlim=(-16.25, 16.3),
            xticks=[-16, -8, 0, 8, 16],
            xlabel="Forecast issue time relative to onset (steps)",
        )
        frame(a)
        a.axvspan(0, 16, fc=Shade, alpha=0.65, zorder=-3)
        a.axvline(0, c=G, ls=(0, (2.6, 2)), lw=0.59, zorder=0.4)
        if not i:
            a.set(
                ylim=(0, 1.66),
                yticks=[0, 0.4, 0.8, 1.2, 1.6],
                yticklabels=["0", "0.4", "0.8", "1.2", "1.6"],
                ylabel="Mean width (SD)",
            )
            for j, c, mk in [(4, X, "o"), (10, P, "s")]:
                q = F["timeline"]
                a.fill_between(t, q[1, :, :, j].min(0), q[1, :, :, j].max(0), fc=c, alpha=0.18, lw=0)
                a.plot(
                    t,
                    q[1, :, :, j].mean(0),
                    color=c,
                    lw=1.6,
                    marker=mk,
                    mfc="white",
                    mew=0.68,
                    ms=3.0,
                    markevery=4,
                    zorder=2,
                )
                a.plot(t, q[0, :, :, j].mean(0), c=K, ls=(0, (3.4, 3.0)), lw=0.63, zorder=2.1)
            legend(
                f,
                [
                    handle(X, "X  drift", "-", "o", "white", 3),
                    handle(P, "P  drift", "-", "s", "white", 3),
                    handle(K, r"Fixed $\theta$", (0, (3, 2.3)), lw=0.8),
                ],
                48.4,
                126.55,
                3,
                columnspacing=1.25,
                fontsize=7,
            )
        else:
            a.set(ylim=(-1.1, 41.4), yticks=[0, 10, 20, 30, 40], ylabel="Added coverage (pp)")
            gx, px = (T[1, :, :, j] - T[1, :, :, 0] for j in (6, 9))
            g, p = gx.mean(0), px.mean(0)
            assert np.all(g >= p - 1e-6) and np.all(px >= -1e-6)
            ribbon(a, t, p, g, W, inner=0.065, outer=0.57, z=0.65)
            ribbon(a, t, np.zeros(len(p)), p, P, inner=0.09, outer=0.7, z=0.7)
            a.plot(t, g, c=ink(W), lw=1.05)
            a.plot(t, p, c=ink(P), lw=1.13)
            legend(
                f,
                [handle(ink(W), r"$C(W)-C(O)$"), handle(ink(P), r"$C(P)-C(O)$")],
                139.1,
                126.55,
                2,
                columnspacing=1.6,
                fontsize=7,
            )
            at(a, 9.0, 18.4, "Feedback loss", ink(W), 7.15, weight="bold")
            at(a, 9.0, 13.6, r"$C(W)-C(P)$", ink(W), 7.05)
            a.axhline(0, c=G, lw=0.46)
    f.save("Fig1")


if __name__ == "__main__":
    draw()
