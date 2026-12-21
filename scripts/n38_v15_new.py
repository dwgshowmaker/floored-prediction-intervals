"""Figures 5, 6 and S5 plus two source plates, drawn from archived N38 summaries."""

import argparse
import os
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.font_manager import findfont
from src.n38_journal import (
    BLUE,
    STEEL,
    ICE,
    GOLD,
    ORANGE,
    RED,
    INK,
    GRAY,
    HAIR,
    FIELD,
    EFFECT,
    journal_style,
    Sheet,
    ribbon,
    gradrect,
)

W = 164.6
from scripts.n38_v15_export import save

DATA = Path(os.environ["N38_V15_DATA"]) / "current"
DASH = (0, (3, 1.9))
DOT = (0, (1.6, 2.0))
ACMP = [("AC", BLUE, "o", "-"), ("MP", ORANGE, "^", DASH)]
POL = [("X", BLUE, "o", "-"), ("W", ORANGE, "^", DASH), ("P", RED, "s", (0, (4.3, 1.6, 1.2, 1.6)))]
N = r"$\Delta N$"
Q = np.arange(1, 5)
QT = ["Q1", "Q2", "Q3", "Q4"]


def get(k):
    d = pd.read_csv(DATA / (k + ".csv"))
    assert (
        len(d)
        and not d.isna().any().any()
        and np.isfinite(d.select_dtypes(include="number")).all().all()
    ), k
    return d


def tone(c, scale=0.75):
    return np.array(to_rgb(c)) * scale


def wash(c, scale=0.25):
    return 1 - (1 - np.array(to_rgb(c))) * scale


def num(x, n=2, signed=True):
    return (f"{x:+.{n}f}" if signed else f"{x:.{n}f}").replace("-", "−")


def panel(f, x, y, label, title, left=None):
    f.letter(x, y - 0.1, label)
    f.title(x + 6 if left is None else left, y, title)


def rule(f, x, y, w, c="#a0a0a0", lw=0.4):
    f.f.add_artist(
        Line2D(
            [x / W, (x + w) / W],
            [1 - y / f.h] * 2,
            transform=f.f.transFigure,
            color=c,
            lw=lw,
            solid_capstyle="butt",
        )
    )


def frame(a):
    for edge in a.spines.values():
        edge.set(visible=True, linewidth=0.48, color=GRAY)
    a.tick_params(length=2.15, width=0.5)
    return a


def zero(a, v=0, axis="y"):
    (a.axhline if axis == "y" else a.axvline)(v, lw=0.5, color=GRAY, zorder=1.6)


def key(f, x, y, c, mk, ls, text, open_=True, length=5.3):
    """Line + true marker in figure coordinates. The key occupies its own line of type."""
    f.f.add_artist(
        Line2D(
            [x / W, (x + length / 2) / W, (x + length) / W],
            [1 - y / f.h] * 3,
            transform=f.f.transFigure,
            color=c,
            lw=1.16,
            ls=ls,
            marker=mk,
            markevery=[1],
            markersize=3.35 if mk != "^" else 3.85,
            mec=c,
            mfc="white" if open_ else c,
            mew=0.86,
        )
    )
    f.txt(x + length + 1.25, y, text, 7.3)


def err(a, d, x, k, c, scale=1, cap=1.85):
    vals = d[[k + "_lo", k, k + "_hi"]].to_numpy(float).T * scale
    lo, v, hi = vals
    assert np.all(lo <= v) and np.all(v <= hi), k
    a.errorbar(
        x,
        v,
        np.vstack([v - lo, hi - v]),
        fmt="none",
        ecolor=tone(c, 0.66),
        elinewidth=0.64,
        capsize=cap,
        capthick=0.65,
        zorder=3,
    )


def history_line(a, d, center=None):
    detail = center is not None
    for h in [center] if detail else [48, 192]:
        a.axvspan(h - 8.5, h + 7.5, color=wash(GOLD, 0.31 if detail else 0.50), lw=0, zorder=-1)
        a.axvline(h, ls=DOT, lw=0.58, color=GRAY, zorder=0.2)
    for m, c, mk, ls in ACMP:
        z = d[d.method == m].sort_values("H")
        if detail:
            z = z[abs(z.H - center) <= 16]
        x, y, lo, hi = z[["H", "DeltaN", "DeltaN_lo", "DeltaN_hi"]].to_numpy().T
        assert np.all(np.diff(x) > 0) and (lo <= y).all() and (y <= hi).all()
        assert len(x) == (33 if detail else 79)
        a.fill_between(x, lo, hi, color=c, alpha=0.17, lw=0, zorder=1)
        a.plot(x, y, c=c, ls=ls, lw=1.16 if detail else 1.0, zorder=2.1)
        if detail:
            show = np.arange(0, 33, 4)
        else:
            show = np.where(
                (abs(x - 48) > 16) & (abs(x - 192) > 16) | np.isin(x, [32, 48, 64, 176, 192, 208])
            )[0]
        a.plot(
            x[show],
            y[show],
            ls="none",
            marker=mk,
            ms=(3.15 if detail else 2.7) + 0.45 * (mk == "^"),
            mec=c,
            mew=0.77,
            mfc="white",
            zorder=3.2,
        )
        if detail:
            a.plot(
                center,
                y[16],
                c=c,
                marker=mk,
                ls="none",
                ms=4.6 + 0.6 * (mk == "^"),
                mfc=c,
                mec="white",
                mew=0.48,
                zorder=4,
            )
    if center != 192:
        zero(a)
    a.set_ylabel(N + " (pp)")


def history():
    scan, ini, r, paired, interaction = map(get, ["scan", "init", "shifts", "pairs", "interaction"])
    f = Sheet(180.2, W)
    panel(f, 0.7, 2.6, "a", "Lead order across 79 histories", 12)
    key(f, 70, 2.6, BLUE, "o", "-", "AC")
    key(f, 83.4, 2.6, ORANGE, "^", DASH, "MP")
    panel(f, 100.1, 2.6, "b", "Initialisations", 110)
    key(f, 134.6, 2.6, GRAY, "o", "none", "Short", False, 2.15)
    key(f, 150.5, 2.6, GRAY, "o", "none", "Long", True, 2.15)
    a = frame(f.ax(12, 7.2, 84, 29))
    history_line(a, scan)
    assert len(scan) == 158 and len(ini) == 16
    a.set(
        xlim=(5, 523),
        ylim=(-52, 32),
        xticks=[16, 48, 96, 144, 192, 256, 320, 384, 448, 512],
        yticks=[-40, -20, 0, 20],
        xlabel=r"Pre-onset history $H$ (steps)",
    )
    b = frame(f.ax(111, 7.2, 52.2, 29))
    b.set(
        xlim=(0.37, 8.63),
        ylim=a.get_ylim(),
        yticks=a.get_yticks(),
        xticks=range(1, 9),
        xlabel="Initialisation trajectory",
    )
    zero(b)
    for j, (m, c, mk, _) in enumerate(ACMP):
        u = ini[ini.method == m].sort_values("init")
        assert len(u) == 8 and ((u.short > 0) & (u.long < 0)).all()
        x = u.init.to_numpy() + [-0.146, 0.146][j]
        b.vlines(x, u.long, u.short, lw=0.85, color=wash(c, 0.66))
        for k in ["short", "long"]:
            err(b, u, x, k, c, cap=1.1)
            b.plot(
                x,
                u[k],
                ls="none",
                marker=mk,
                ms=3.0 + 0.52 * j,
                mfc=c if k == "short" else "white",
                mec=c,
                mew=0.76,
                zorder=4,
            )
    for j, (h, label, title) in enumerate([(48, "c", "Short histories"), (192, "d", "Long histories")]):
        left = [12, 96][j]
        panel(f, [0.7, 84.3][j], 50.1, label, title, left)
        f.txt(left + 66.5, 50.1, f"Phase window   {h - 8}–{h + 7}", 7.25, "right", GRAY)
        ch = frame(f.ax(left, 54.5, 66.5, 26.5))
        history_line(ch, scan, h)
        ch.set(
            xlim=(h - 16.8, h + 16.8),
            xticks=np.arange(h - 16, h + 17, 8),
            xlabel=r"Pre-onset history $H$ (steps)",
            ylim=[(-13, 29), (-50, -8)][j],
            yticks=[[-10, 0, 10, 20], [-50, -40, -30, -20, -10]][j],
        )
    # Every combination of histories shares the same 160 prefixes. Row and column
    # are clock settings, not independent draws from a superpopulation.
    with np.load(DATA / "phases.npz") as phases:
        short, long, values = (phases[k] for k in ("short", "long", "delta"))
    np.testing.assert_array_equal(np.r_[short, long], np.r_[40:56, 184:200])
    assert values.shape == (32, 160, 2, 2)
    ref = get("phase_reference").set_index("method")
    f.title(0.9, 94.3, "Family reversals on the ramp (%)")
    cm = mpl.colors.LinearSegmentedColormap.from_list(
        "share", [wash(ICE, 0.32), ICE, STEEL, BLUE, tone(BLUE, 0.75)], N=256
    )
    cb = f.ax(54, 92.6, 33.6, 2.15)
    s = np.linspace(50, 100, 5)
    cb.pcolormesh(s, [0, 1], np.stack([s, s]), vmin=50, vmax=100, cmap=cm, shading="gouraud")
    cb.set(xticks=[50, 75, 100], yticks=[])
    cb.tick_params(length=1.2, pad=1.05, labelsize=6.75)
    for edge in cb.spines.values():
        edge.set_visible(False)
    f.title(93.1, 94.3, "One random phase pair per family")
    for j, (m, c, mk, _) in enumerate(ACMP):
        sh, ln = values[:16, :, 1, j], values[16:, :, 1, j]
        np.testing.assert_allclose(
            values[:, :, 1, j].mean(1),
            scan[scan.method == m].set_index("H").loc[np.r_[short, long]].DeltaN,
        )
        pooled = (sh.mean(1)[None, :] > 1e-9) & (ln.mean(1)[:, None] < -1e-9)
        frac = ((sh[None, :, :] > 1e-9) & (ln[:, None, :] < -1e-9)).mean(2) * 100
        assert pooled.all() and 50 <= frac.min() <= frac.max() <= 100
        np.testing.assert_allclose(ref.loc[m], [256, pooled.sum(), frac.mean(), frac.min(), frac.max()])
        left = [12, 54][j]
        panel(f, [0.75, 48][j], 102, "ef"[j], m, left)
        f.txt(left + 33.6, 102, f"Mean  {frac.mean():.2f}%", 7.12, "right", GRAY)
        a = frame(f.ax(left, 105.65, 33.6, 32.65))
        a.pcolormesh(
            np.arange(39.5, 56),
            np.arange(183.5, 200),
            frac,
            vmin=50,
            vmax=100,
            cmap=cm,
            shading="flat",
            edgecolors="face",
            lw=0.21,
        )
        a.set(
            xlim=(39.5, 55.5),
            ylim=(183.5, 199.5),
            xticks=[40, 44, 48, 52, 55],
            yticks=[184, 188, 192, 196, 199],
            xlabel=r"Short $H$ (steps)",
        )
        a.tick_params(pad=1.7, labelsize=7.02, length=1.85)
        if j:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel(r"Long $H$ (steps)", labelpad=1.45)
        # A slim outline locates the specific pair used in the duration study.
        a.add_patch(Rectangle((47.5, 191.5), 1, 1, fill=False, lw=0.63, ec="white"))
    for i, branch in enumerate(["fixed", "ramp"]):
        top = 101.95 + i * 23.75
        panel(f, 93.05, top, "gh"[i], r"Fixed $\theta$" if not i else "Eight-step ramp")
        f.txt(163.15, top, N + " (pp)", 7.3, "right", GRAY)
        for x, lab in [(99, "Model"), (115, "Short"), (131.4, "Long"), (152, "Reversals")]:
            f.txt(x, top + 4.85, lab, 7.08, "center", GRAY)
        for j, (m, c, mk, _) in enumerate(ACMP):
            z = r[(r.method == m) & (r.branch == branch)].iloc[0]
            pp = paired[(paired.method == m) & (paired.branch == branch)].sort_values("family")
            np.testing.assert_array_equal(pp.family, np.arange(160))
            for col, ht, shift in [("short", "Hshort", 40), ("long", "Hlong", 184 - 16)]:
                np.testing.assert_allclose(
                    values[pp[ht].to_numpy(int) - shift, np.arange(160), i, j], pp[col], atol=1e-10
                )
            y = top + 10.35 + 6.3 * j
            f.txt(99, y, m, 7.5, "center", tone(c, 0.76) if j else c, True)
            f.txt(115, y, num(z.short), 7.35, "center")
            f.txt(131.4, y, num(z.long), 7.35, "center")
            f.txt(152, y, f"{int(z.families)}/160", 7.4, "center", bold=True)
        for delta in [7.15, 13.55, 19.85]:
            rule(f, 93, top + delta, 70.3, HAIR if delta == 13.55 else "#aaa")
    # The same phase draws on fixed and drifting trajectories identify the extra shift.
    panel(f, 0.7, 151.0, "i", "Change in " + N + " from short to long histories (pp)", 7.3)
    panel(f, 101.3, 151.0, "j", "Ramp minus fixed (pp)", 108)
    for left, width in [(0.9, 96.8), (101.1, 62.1)]:
        rule(f, left, 159.25, width)
        rule(f, left, 166.2, width, HAIR)
        rule(f, left, 173.2, width)
    for x, k in [(6, "Model"), (73, "Paired 95% CI"), (115, "Difference"), (145, "Paired 95% CI")]:
        f.txt(x, 156.6, k, 7.05, "center", GRAY)
    key(f, 17.4, 156.6, GRAY, "o", "none", "Fixed", True, 1.85)
    key(f, 37.2, 156.6, GRAY, "o", "none", "Ramp", False, 1.85)
    ci = f.ax(54, 159.25, 42.5, 13.95)
    ci.set(xlim=(-60, 0), ylim=(2, 0))
    ci.set_xticks([-60, -40, -20, 0])
    ci.set_yticks([])
    ci.spines["left"].set_visible(False)
    ci.spines["bottom"].set_visible(False)
    ci.tick_params(axis="x", pad=1.9, length=1.8)
    ci.axvline(0, ls=DOT, c=GRAY, lw=0.6, clip_on=False)
    for i, (m, c, mk, _) in enumerate(ACMP):
        y0 = 162.8 + 6.9 * i
        rec = interaction[interaction.method == m].iloc[0]
        assert abs(rec.ramp - rec.fixed - rec.interaction) < 1e-10
        f.txt(6, y0, m, 7.6, "center", tone(c, 0.76) if i else c, True)
        for j, k in enumerate(["fixed", "ramp"]):
            v, lo, hi = (rec[k + s] for s in ["", "_lo", "_hi"])
            y = i + 0.5 + [-0.193, 0.193][j]
            f.txt([23, 43][j], y0, num(v), 7.35, "center")
            gradrect(
                ci,
                0,
                v,
                y - 0.135,
                y + 0.135,
                c,
                horizontal=True,
                low=0.06,
                high=[0.29, 0.74][j],
                edge=False,
            )
            ci.errorbar(
                v,
                y,
                xerr=[[v - lo], [hi - v]],
                color=tone(c, 0.68),
                fmt=mk,
                mec=tone(c, 0.7),
                ms=2.75 + 0.5 * i,
                mfc=c if j else "white",
                capsize=1.15,
                elinewidth=0.64,
                mew=0.62,
                zorder=3,
            )
        f.txt(115, y0, num(rec.interaction), 7.45, "center")
        f.txt(
            145, y0, "[" + num(rec.interaction_lo) + ", " + num(rec.interaction_hi) + "]", 7.4, "center"
        )
    save(f, "Fig5")
    f = Sheet(54.75, W)
    for j, (x, title) in enumerate(
        [(1, "Fixed " + r"$\theta$"), (84.5, "Eight-step ramp to " + r"$1.5A$")]
    ):
        f.title(x, 3.3, title)
        rule(f, x, 6.25, 78.7)
    f.txt(163.2, 3.3, "Random phase", 7.4, "right", GRAY)
    f.txt(79.4, 3.3, r"$\Delta N=N_{16}-N_{8}$  (pp)", 7.35, "right", GRAY)
    # Identical scales, bins and count reference for all four matched populations.
    limits = (-20, 64), (-68, 16)
    edges = [np.arange(lo, hi + 1, 3) for lo, hi in limits]
    maxbin = [
        max(
            np.histogram(df[key0], bins=edges[j])[0].max()
            for _, df in paired.groupby(["branch", "method"])
        )
        for j, key0 in enumerate(["short", "long"])
    ]
    print("family marginal peak", maxbin)
    for i, (branch, m) in enumerate((b, m) for b in ["fixed", "ramp"] for m in ["AC", "MP"]):
        mm, c, mk, _ = ACMP[i % 2]
        assert mm == m
        pairs = paired[(paired.method == m) & (paired.branch == branch)]
        z = r[(r.method == m) & (r.branch == branch)].iloc[0]
        vx, vy = pairs.short.to_numpy(), pairs.long.to_numpy()
        cnt = int(((vx > 1e-9) & (vy < -1e-9)).sum())
        np.testing.assert_allclose(
            [vx.mean(), vy.mean(), (vy - vx).mean()], [z.short, z.long, z["shift"]], atol=1e-11
        )
        assert len(vx) == 160 and cnt == z.families
        x = [12, 48, 95.5, 131.5][i]
        w = 28.3
        y = 16.2
        panel(f, x - (11.2 if not i % 2 else 1), 9.75, "abcd"[i], m, x + (4.9 if i % 2 else 0))
        f.txt(x + w + 1.4, 9.8, f"{cnt}/160", 7.45, "right", tone(c, 0.76) if i % 2 else c, True)
        a = frame(f.ax(x, y, w, w))
        a.set(xlim=limits[0], ylim=limits[1], xticks=[0, 20, 40, 60], yticks=[-60, -40, -20, 0])
        a.add_patch(
            Rectangle((0, limits[1][0]), limits[0][1], -limits[1][0], fc=wash(GOLD, 0.182), lw=0)
        )
        zero(a)
        zero(a, axis="x")
        if not i % 2:
            a.set_ylabel(N + ", long (pp)")
        else:
            a.tick_params(labelleft=False)
        a.set_xlabel(N + ", short (pp)")
        a.scatter(
            vx,
            vy,
            marker=mk,
            s=6.25 if not i % 2 else 8.5,
            fc=c,
            ec="white",
            lw=0.23,
            alpha=0.8,
            zorder=3,
        )
        for j, (v, ax) in enumerate(
            [(vx, f.ax(x, y - 3.9, w, 3.45)), (vy, f.ax(x + w + 0.45, y, 3.45, w))]
        ):
            n, ed = np.histogram(v, bins=edges[j])
            assert n.sum() == 160
            ax.set(
                xlim=(0, maxbin[j] + 1) if j else limits[0], ylim=limits[1] if j else (0, maxbin[j] + 1)
            )
            ax.set_axis_off()
            for lo, hi, n0 in zip(ed, ed[1:], n):
                dims = (0, n0, lo, hi) if j else (lo, hi, 0, n0)
                gradrect(ax, *dims, c, horizontal=bool(j), low=0.13, high=0.95, edge=False)
    save(f, "Extra_phase_pairs")


def pareto():
    frontier, budget, scores, cross = map(get, ("frontier", "budget", "scores", "crossing"))
    assert len(frontier) == 144 and len(budget) == 48
    gains = np.array([0.015, 0.03, 0.05, 0.10, 0.20, 0.40])
    f = Sheet(182.8, W)
    for i, (k, c, mk, ls) in enumerate(POL):
        key(
            f,
            [5, 32, 59][i],
            2.45,
            c,
            mk,
            ls,
            ["X  Baseline", "W  Shadow", "P  Own feedback"][i],
            open_=k == "X",
        )
    f.f.add_artist(
        Line2D(
            np.array([94, 96.2, 96.2, 99.2]) / W,
            1 - np.array([3.15, 3.15, 1.7, 1.7]) / f.h,
            color="#848484",
            lw=0.7,
            transform=f.f.transFigure,
        )
    )
    f.txt(100.5, 2.45, "Discrete frontier", 7.25)
    key(f, 130.5, 2.45, GRAY, None, DOT, "90% target")
    # Same two leads and controller as the replay, selected without maximising a result.
    assert len(frontier[frontier.policy == "W"].query("pareto")) == 47
    cube = frontier.pivot(index=["method", "H", "h", "rho"], columns="policy", values="coverage")
    assert (cube.W > cube.P).all()
    for j, h in enumerate((8, 16)):
        cell = frontier[(frontier.method == "AC") & (frontier.H == 48) & (frontier.h == h)]
        x = (12, 96)[j]
        panel(f, [0.7, 84.3][j], 8.5, "ab"[j], f"AC, 48 steps, lead {h}", x)
        p = cell[cell.policy == "P"]
        f.txt(
            x + 66.25,
            8.5,
            f"P   {p.coverage.min():.2f}–{p.coverage.max():.2f}%",
            7.25,
            "right",
            tone(RED, 0.8),
        )
        a = frame(f.ax(x, 12.3, 66.4, 26.45))
        a.set(
            ylim=(12, 101),
            yticks=[20, 40, 60, 80, 100],
            xlabel="Onset width (SD)",
            ylabel="Coverage (%)",
            xlim=(0.08, 0.535) if not j else (0.18, 1.28),
            xticks=np.arange(0.1, 0.55, 0.1) if not j else np.arange(0.2, 1.25, 0.2),
        )
        a.axhline(90, color=GRAY, lw=0.57, ls=DOT)
        best = cell.loc[cell.pareto].sort_values("width")
        a.step(best.width, best.coverage, where="post", color="#999999", lw=0.62, zorder=1)
        for k, c, mk, ls in POL:
            u = cell[cell.policy == k].sort_values("rho")
            np.testing.assert_allclose(u.rho, gains)
            assert u.width.between(*a.get_xlim()).all() and u.coverage.between(*a.get_ylim()).all()
            a.plot(u.width, u.coverage, c=c, ls=ls, lw=1.15, zorder=2)
            a.scatter(
                u.width,
                u.coverage,
                s=np.linspace(6.0, 19, 6) * (1.37 if k == "W" else 0.72 if k == "P" else 1),
                marker=mk,
                fc="white" if k == "X" else c,
                ec=c if k == "X" else "white",
                lw=0.78 if k == "X" else 0.38,
                zorder=3 if k == "X" else 3.2 if k == "W" else 3.4,
            )
        a.text(
            0.96,
            0.102,
            r"$\rho$  0.015–0.400",
            size=7.02,
            ha="right",
            va="bottom",
            transform=a.transAxes,
            c=GRAY,
        )
    # Match on pre-onset mean width. Test the full CI of the relative width difference.
    np.testing.assert_allclose(budget.W - budget.Pstar, budget.deltaC, atol=1e-10)
    np.testing.assert_array_equal(budget.match, (budget.gap_pct_lo >= -2) & (budget.gap_pct_hi <= 2))
    assert budget.match.sum() == 37 and (budget.match & (budget.deltaC > 0)).sum() == 33
    f.title(0.9, 52.000, r"Onset coverage gap by W gain after pre-drift matching (pp)")
    f.f.add_artist(
        Rectangle(
            (94 / W, 1 - 53.330 / f.h),
            4.5 / W,
            2.66 / f.h,
            transform=f.f.transFigure,
            lw=0.33,
            ec="#989898",
            fc="#ececec",
            hatch="////",
        )
    )
    f.txt(100, 52.000, "Unmatched", 7.15)
    cbar = f.ax(123, 50.600, 38, 2.35)
    nodes = 48 * np.array([0, 0.19, 0.36, 0.50, 0.64, 0.81, 1]) - 24.0
    cbar.pcolormesh(
        nodes,
        [0, 1],
        np.stack([nodes, nodes]),
        cmap=EFFECT,
        vmin=-24,
        vmax=24,
        shading="gouraud",
        rasterized=False,
    )
    cbar.set(xticks=[-24, 0, 24], xticklabels=["−24", "0", "+24"], yticks=[])
    cbar.tick_params(axis="x", pad=1.1, length=1.2, labelsize=6.95)
    for edge in cbar.spines.values():
        edge.set_visible(False)
    for j, H in enumerate((48, 192)):
        left = [1, 84.9][j]
        block = budget[budget.H == H]
        matched = block[block.match]
        npos = int((matched.deltaC > 0).sum())
        assert (npos, len(matched)) == [(21, 21), (12, 16)][j]
        panel(f, left, 59.600, "cd"[j], rf"$H={H}$ steps", left + 6.8)
        f.txt(left + 77.6, 59.600, rf"$W-P^*>0$ in {npos}/{len(matched)} matches", 7.2, "right", GRAY)
        x0 = left + 13
        w = 65.5
        f.txt(left + 0.55, 65.05, "Fit", 7.1, co=GRAY)
        f.txt(left + 10.55, 65.05, r"$h$", 7.35, "right", GRAY)
        for g, rho in enumerate(gains):
            f.txt(x0 + w * (g + 0.5) / 6, 65.050, f"{rho:.3f}", 7.1, "center", GRAY)
        a = f.ax(x0, 67.450, w, 22.35)
        a.set(xlim=(0, 6), ylim=(4, 0))
        a.set_axis_off()
        for row, (m, h) in enumerate([("AC", 8), ("AC", 16), ("MP", 8), ("MP", 16)]):
            f.txt(left + 0.55, 67.450 + (row + 0.5) * 22.35 / 4, m, 7.25, bold=True)
            f.txt(left + 11, 67.450 + (row + 0.5) * 22.35 / 4, str(h), 7.25, "right")
            zz = block[(block.method == m) & (block.h == h)].sort_values("rhoW")
            np.testing.assert_allclose(zz.rhoW, gains)
            for g, r0 in enumerate(zz.itertuples()):
                v = r0.deltaC
                assert abs(v) < 24
                color = EFFECT(0.5 + v / 48.0) if r0.match else "#ededed"
                a.add_patch(Rectangle((g, row), 1, 1, fc=color, lw=0.52, ec="white"))
                if not r0.match:
                    a.add_patch(
                        Rectangle(
                            (g + 0.018, row + 0.044),
                            0.964,
                            0.912,
                            fc="none",
                            ec="#bcbcbc",
                            lw=0.3,
                            hatch="////",
                        )
                    )
                a.text(
                    g + 0.5,
                    row + 0.51,
                    num(v, 1),
                    ha="center",
                    va="center",
                    size=7.2,
                    c="white" if r0.match and v > 17.5 else INK,
                )
        rule(f, left, 67.450, 78.5)
        rule(f, left, 78.625, 78.5, "#9e9e9e", 0.43)
        rule(f, left, 89.800, 78.5)
    # Compare conditions that met the pre-onset tolerance. Plot each gain once,
    # at its actual point estimates. Different ranges are labelled in each panel.
    assert ((budget.deltaIS < 0) & budget.match).sum() == 29
    assert not ((budget.deltaIS < 0) & (budget.deltaC <= 0) & budget.match).any()
    for j, H in enumerate([48, 192]):
        u = budget[(budget.H == H) & budget.match]
        x = [13, 97][j]
        both = int(((u.deltaC > 0) & (u.deltaIS < 0)).sum())
        panel(f, [0.8, 84.5][j], 94.32, "ef"[j], f"Lower IS for W   {both}/{len(u)}", x)
        if not j:
            key(f, 57.8, 94.32, BLUE, "o", "none", "AC", False, 2)
            key(f, 67.9, 94.32, ORANGE, "^", "none", "MP", False, 2)
        else:
            key(f, 133.9, 94.32, GRAY, "o", "none", "Lead 8", True, 2)
            key(f, 149.4, 94.32, GRAY, "o", "none", "Lead 16", False, 2)
        a = frame(f.ax(x, 98.3, 65.05, 21.45))
        a.set(
            xlim=[(-1.75, 25.5), (-4.4, 5.6)][j],
            ylim=[(-0.215, 0.33), (-0.065, 0.085)][j],
            xticks=[[0, 5, 10, 15, 20, 25], [-4, -2, 0, 2, 4]][j],
            yticks=[[-0.2, 0, 0.2], [-0.05, 0, 0.05]][j],
            yticklabels=[["−0.2", "0", "0.2"], ["−0.05", "0", "0.05"]][j],
            xlabel=r"Coverage, $W-P^*$ (pp)",
            ylabel=r"$\Delta$IS (SD)",
        )
        a.add_patch(
            Rectangle(
                (0, a.get_ylim()[0]),
                a.get_xlim()[1],
                -a.get_ylim()[0],
                facecolor=wash(GOLD, 0.188),
                edgecolor="none",
                zorder=0,
            )
        )
        zero(a)
        zero(a, axis="x")
        assert u.deltaC.between(*a.get_xlim()).all() and u.deltaIS.between(*a.get_ylim()).all()
        for m, c, mk, _ in ACMP:
            for h in [8, 16]:
                b = u[(u.method == m) & (u.h == h)]
                a.scatter(
                    b.deltaC,
                    b.deltaIS,
                    marker=mk,
                    s=13.7 if m == "AC" else 18.2,
                    facecolors="none" if h == 8 else c,
                    edgecolors=tone(c, 0.87),
                    lw=0.7 if h == 8 else 0.44,
                    zorder=3,
                )
    # The penalty calculation uses the amplitude sample, independently of the width calibration.
    for j, m in enumerate(("AC", "MP")):
        left = [12, 96][j]
        head = [0.7, 84.3][j]
        panel(f, head, 131.48000, "gh"[j], m + "   Amplitude sample", left)
        c = cross[cross.method == m].set_index("h")
        p = c.loc["equal"]
        lam = p.lambda_star
        f.txt(left + 66.4, 131.48000, rf"$\lambda^*={lam:.2f}$", 7.9, "right")
        a = frame(f.ax(left, 135.8300, 66.4, 22.2))
        a.set(
            xlim=(8.7, 54),
            ylim=(0.5, 3.1),
            yticks=[0.5, 1, 1.5, 2, 2.5, 3],
            ylabel="Mean score (SD)",
            xticks=[],
        )
        a.axvspan(p.lambda_star_lo, p.lambda_star_hi, color=wash(GOLD, 0.34), lw=0)
        a.axvline(20, c=GRAY, lw=0.69, ls=DOT)
        data = scores[scores.method == m].set_index("policy")
        np.testing.assert_allclose(data.width + 20 * data.d, data.IS, atol=1e-12)
        score = data.width + lam * data.d
        np.testing.assert_allclose(score.W, score.P, atol=1e-11)
        for k, col, mk, ls in POL:
            row = data.loc[k]
            xs = np.array([10, 20, 30, 40, 50])
            ys = row.width + xs * row.d
            a.plot(xs, ys, color=col, lw=1.17, ls=ls)
            a.plot(
                xs[[0, 2, 4]],
                ys[[0, 2, 4]],
                linestyle="none",
                color=col,
                mec=col,
                marker=mk,
                ms=3.1 if k != "W" else 3.65,
                mfc="white" if k == "X" else col,
                mew=0.72,
                clip_on=False,
            )
            a.text(
                51.5,
                ys[-1],
                k,
                color=tone(col, 0.73) if k == "W" else col,
                size=7.15,
                va="center",
                weight="bold",
            )
        a.plot(lam, score.W, marker="o", color=GRAY, mec="white", mew=0.5, ms=3.6, zorder=4)
        # The lower strip uses the identical penalty axis, with separate lead-specific thresholds.
        b = f.ax(left, 159.2300, 66.4, 11.9)
        b.set(
            xlim=a.get_xlim(),
            xticks=[10, 20, 30, 40, 50],
            ylim=(2, 0),
            yticks=[0.5, 1.5],
            yticklabels=["8", "16"],
            xlabel=r"Miss penalty $\lambda$",
            ylabel="Lead",
        )
        b.spines["left"].set_visible(False)
        b.tick_params(axis="y", length=0)
        b.axvline(20, c=GRAY, lw=0.69, ls=DOT)
        for i, (_, col, mk, _) in enumerate(ACMP):
            row = c.loc[str((8, 16)[i])]
            u = row.lambda_star
            np.testing.assert_allclose(row.delta_w, u * row.saved_d, atol=1e-12)
            b.errorbar(
                u,
                i + 0.5,
                xerr=[[u - row.lambda_star_lo], [row.lambda_star_hi - u]],
                fmt=mk,
                mfc="white",
                mec=tone(col, 0.82),
                ms=3.3 + 0.5 * i,
                mew=0.77,
                color=tone(col, 0.85),
                capsize=1.7,
                elinewidth=0.76,
            )
            b.text(row.lambda_star_hi + 1.55, i + 0.5, f"{u:.2f}", size=7.15, va="center")
    save(f, "Fig6")

    f = Sheet(83.5, W)
    for i, (k, c, mk, ls) in enumerate(POL):
        key(
            f,
            [5, 32, 59][i],
            2.45,
            c,
            mk,
            ls,
            ["X  Baseline", "W  Shadow", "P  Own feedback"][i],
            open_=k == "X",
        )
    f.f.add_artist(
        Line2D(
            np.array([94, 96.2, 96.2, 99.2]) / W,
            1 - np.array([3.15, 3.15, 1.7, 1.7]) / f.h,
            color="#848484",
            lw=0.7,
            transform=f.f.transFigure,
        )
    )
    f.txt(100.5, 2.45, "Discrete frontier", 7.25)
    key(f, 130.5, 2.45, GRAY, None, DOT, "90% target")
    for i, method in enumerate(["AC", "MP"]):
        for j, (H, h) in enumerate(((48, 8), (48, 16), (192, 8), (192, 16))):
            cell = frontier[(frontier.method == method) & (frontier.H == H) & (frontier.h == h)]
            assert len(cell) == 18
            x = [12, 50.7, 89.4, 128.1][j]
            y = [13, 49.3][i]
            panel(f, x - 5.6, y - 4.5, "abcdefgh"[4 * i + j], method + rf"   $H={H}$, $h={h}$", x)
            a = frame(f.ax(x, y, 34.4, 22.6))
            a.set(
                ylim=(10, 100),
                yticks=[20, 40, 60, 80, 100],
                xlim=(0.08, 0.55) if h == 8 else (0.18, 1.66),
                xticks=[0.1, 0.3, 0.5] if h == 8 else [0.3, 0.9, 1.5],
            )
            if j == 0:
                a.set_ylabel("Coverage (%)")
            else:
                a.tick_params(labelleft=False)
            if i:
                a.set_xlabel("Onset width (SD)")
            a.axhline(90, color=GRAY, lw=0.57, ls=DOT)
            for row in cell.itertuples():
                better = (cell.width <= row.width) & (cell.coverage >= row.coverage)
                strict = (cell.width < row.width) | (cell.coverage > row.coverage)
                assert row.pareto == bool(not (better & strict).any())
            best = cell.loc[cell.pareto].sort_values("width")
            a.step(best.width, best.coverage, where="post", color="#999999", lw=0.61, zorder=1)
            for k, c, mk, ls in POL:
                u = cell[cell.policy == k].sort_values("rho")
                np.testing.assert_allclose(u.rho, gains)
                a.plot(u.width, u.coverage, c=c, ls=ls, lw=1.03, zorder=2)
                a.scatter(
                    u.width,
                    u.coverage,
                    s=np.linspace(4.0, 13.7, 6) * (1.39 if k == "W" else 0.79 if k == "P" else 1),
                    marker=mk,
                    fc="white" if k == "X" else c,
                    ec=c if k == "X" else "white",
                    lw=0.72 if k == "X" else 0.33,
                    zorder=3 if k == "X" else 3.2 if k == "W" else 3.4,
                )
                if k == "P":
                    # Actual extrema keep the variation visible even when the symbols overlap.
                    a.text(
                        0.965,
                        0.084,
                        f"P  {u.coverage.min():.2f}–{u.coverage.max():.2f}",
                        size=6.95,
                        ha="right",
                        va="bottom",
                        transform=a.transAxes,
                        c=tone(RED, 0.8),
                    )
    save(f, "Extra_frontiers")


def signed_profile(ax, v):
    """Insert linear zero crossings only at changes of sign between recorded sites."""
    x = list(range(len(v)))
    nodes = x + [i - v[i] / (v[i + 1] - v[i]) for i in x[:-1] if v[i] * v[i + 1] < 0]
    grid = np.sort(nodes)
    du = np.interp(grid, x, v)
    du[~np.isin(grid, x)] = 0
    for sign, col in [(1, RED), (-1, BLUE)]:
        val = sign * np.maximum(0, sign * du)
        # A vertical linear shading clipped by the linearly joined physical profile.
        patch = gradrect(ax, 0, len(v) - 1, 0, sign * 0.37, col, low=0.055, high=0.9, edge=False, z=0.5)
        mask = mpl.patches.Polygon(
            np.vstack(([grid[0], 0], np.c_[grid, val], [grid[-1], 0])),
            closed=True,
            transform=ax.transData,
        )
        patch.set_clip_path(mask)
        ax.plot(grid, np.where(sign * du >= 0, du, np.nan), c=col, lw=1.13)
    zero(ax)


def bars(ax, x, d, k, c, width=0.54, scale=1):
    for x0, val in zip(x, d[k] * scale):
        gradrect(ax, x0 - width / 2, x0 + width / 2, 0, val, c, low=0.17, high=0.97)
    err(ax, d, x, k, c, scale=scale)


def curvature():
    site, d, energy, grad, buf, test = map(
        get, ["sites", "curvature", "spectrum", "contrasts", "buffer", "pvalues"]
    )
    fd = d[(d.h == 16) & (d.window == "first")].sort_values("quartile")
    np.testing.assert_allclose(d.W - d.P, d.Wonly - d.Ponly, atol=1.0e-10)
    # Independent identity check against the 64-site example in Fig. 3d.
    with np.load(DATA.parent / "legacy" / "n37.npz") as archived:
        np.testing.assert_allclose(
            site.du, archived["targets"][3, 1] - archived["targets"][0, 1], atol=1.0e-10
        )
        np.testing.assert_array_equal(site[list("OXWP")].to_numpy().T, archived["mask"][3, 1])
    for k in ["W", "P"]:
        np.testing.assert_allclose(100 * (d[k] - d.O) / (100 - d.O), d["Rec" + k], atol=1.0e-10)
    np.testing.assert_array_equal(np.bincount(site.Q)[1:], [16] * 4)
    assert len(site) == 64 and ((1 - site[list("OXWP")]).sum().to_numpy() == [28, 23, 12, 28]).all()
    f = Sheet(173.8, W)
    panel(f, 0.7, 2.6, "a", "Displacement and misses", 12)
    f.txt(98, 2.6, r"Lead 16", 7.4, "right", GRAY)
    f.txt(64.0, 2.6, "Q1", 7.0, "right", GRAY)
    for j, shade in enumerate([wash(ICE, 0.5), ICE, STEEL, BLUE]):
        f.f.add_artist(
            Rectangle(
                ((65.1 + 2.65 * j) / W, 1 - 3.92 / f.h),
                2.65 / W,
                2.62 / f.h,
                fc=shade,
                ec="white",
                lw=0.32,
                transform=f.f.transFigure,
            )
        )
    f.txt(76.7, 2.6, "Q4", 7.0, co=GRAY)
    panel(f, 110, 2.6, "b", "Unstable modes 1–3", 121.4)
    x0, w0 = 12, 86
    a = frame(f.ax(x0, 7.2, w0, 20.8))
    signed_profile(a, site.du.to_numpy())
    for s in [16, 32, 48]:
        a.axvline(s, ls=DOT, lw=0.42, color="#bcbcbc", zorder=0.8)
    a.set(
        xlim=(-0.5, 63.5),
        ylim=(-0.39, 0.39),
        yticks=[-0.3, 0, 0.3],
        xticks=[],
        ylabel=r"$\Delta u$ (KS units)",
    )
    strip = f.ax(x0, 31.2, w0, 16.2)
    strip.set(xlim=a.get_xlim(), ylim=(5, 0), yticks=[], xticks=[0, 16, 32, 48, 63], xlabel="Site index")
    for edge in strip.spines.values():
        edge.set_visible(False)
    strip.tick_params(axis="x", length=1.85, pad=2.1)
    f.txt(104.1, 29.3, "Misses", 6.85, "center", GRAY)
    # Discrete quartiles of absolute curvature, then site-by-site miss masks in register.
    for i, q in enumerate(site.Q):
        strip.add_patch(
            Rectangle((i - 0.5, 0.025), 1, 0.85, fc=[wash(ICE, 0.5), ICE, STEEL, BLUE][q - 1], lw=0)
        )
    f.txt(10.6, 32.6, "Q", 7.5, "right", GRAY, True)
    for row, (policy, c) in enumerate(zip("OXWP", [STEEL, BLUE, ORANGE, RED]), 1):
        fc = tone(c, 0.71) if policy in "OW" else c
        f.txt(10.6, 31.2 + (row + 0.49) * 3.24, policy, 7.4, "right", fc, True)
        for idx, hit in enumerate(site[policy]):
            strip.add_patch(
                Rectangle((idx - 0.5, row + 0.04), 1, 0.89, fc="#eaeef0" if hit else c, lw=0)
            )
        f.txt(104.1, 31.2 + (row + 0.49) * 3.24, str(64 - site[policy].sum()), 7.2, "center", fc, True)
    key(f, 122, 8.5, BLUE, "o", "-", r"$\theta$ falls", length=4.75)
    key(f, 143, 8.5, ORANGE, "^", DASH, r"$\theta$ rises", length=4.75)
    ax = frame(f.ax(121.4, 13, 41.5, 34.4))
    for i, (_, c, mk, ls) in enumerate(ACMP):
        v = energy[energy.branch == (-8, 8)[i]].sort_values("h")
        np.testing.assert_allclose(v.unstable + v.damped + v.dc, 1)
        xx = v.h.to_numpy() + [-0.22, 0.22][i]
        err(ax, v, xx, "unstable_pct", c, cap=1.4)
        ax.plot(
            xx,
            v.unstable_pct,
            color=c,
            ls=ls,
            marker=mk,
            mfc="white",
            ms=3.1 + 0.28 * i,
            mew=0.78,
            zorder=4,
        )
    ax.set(
        xlim=(0.1, 17.25),
        ylim=(21, 52),
        xticks=[1, 4, 8, 16],
        yticks=[25, 30, 35, 40, 45, 50],
        ylabel="Displacement energy (%)",
        xlabel="Lead (steps)",
    )
    loc = [12, 66.5, 121.4]
    labels = [0.7, 55, 110]
    widths = [41.5, 41.5, 41.5]
    f.title(0.9, 61.3, "First issue at lead 16")
    f.txt(163.1, 61.3, "AC, 48-step history, both ramp directions", 7.4, "right", GRAY)
    rule(f, 0.9, 64.1, 162.3)
    panel(f, 0.7, 67.8, "c", "Target displacement", 12)
    panel(f, 55, 67.8, "d", "Exits from O", 66.5)
    panel(f, 110, 67.8, "e", "Recovery of O misses", 121.4)
    axes = [f.ax(x, 72.5, 41.5, 23.0) for x in loc]
    for ax in axes:
        ax.set(xlim=(0.45, 4.55), xticks=Q, xticklabels=QT)
    ax = axes[0]
    ax.set(ylabel=r"Mean $|\Delta u|$ (KS units)", ylim=(0, 0.368), yticks=[0, 0.1, 0.2, 0.3])
    bars(ax, Q, fd, "shift", BLUE, width=0.53)
    for x, mu, hi in zip(Q, fd["shift"], fd["shift_hi"]):
        ax.text(x, hi + 0.013, f"{mu:.3f}", ha="center", va="bottom", size=7.04)
    ax = axes[1]
    ax.set(ylabel="Site forecasts (%)", ylim=(0, 65), yticks=[0, 20, 40, 60])
    # The second event is nested within exits. Coincident bars share a zero.
    assert (fd.exitO >= fd.exitToWonly).all() and (fd.Wonly >= fd.exitToWonly).all()
    for x, mu in zip(Q, fd.exitO):
        ax.bar(x, mu, width=0.64, color=wash(STEEL, 0.48), ec=STEEL, lw=0.45, zorder=0.2)
    err(ax, fd, Q, "exitO", STEEL)
    bars(ax, Q, fd, "exitToWonly", ORANGE, width=0.64)
    for x, mu, hi in zip(Q, fd.exitO, fd.exitO_hi):
        ax.text(x, hi + 1.24, f"{mu:.2f}", ha="center", va="bottom", size=7.02)
    ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, fc=wash(STEEL, 0.48), ec=STEEL, lw=0.42, label="All exits"),
            Rectangle((0, 0), 1, 1, fc=ORANGE, label="To W only"),
        ],
        loc="upper left",
        handlelength=1.12,
        borderaxespad=0.26,
        labelspacing=0.28,
        fontsize=6.9,
    )
    ax = axes[2]
    ax.set(ylabel="Recovered (%)", ylim=(0, 62), yticks=[0, 20, 40, 60])
    for j, (k, c) in enumerate([("RecW", ORANGE), ("RecP", RED)]):
        bars(ax, Q + [-0.173, 0.173][j], fd, k, c, width=0.306)
        if j:
            ax.bar(
                Q + 0.173,
                fd[k],
                width=0.306,
                color="none",
                edgecolor=tone(c, 0.76),
                lw=0.42,
                hatch="////",
            )
    ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, fc=ORANGE, label="W"),
            Rectangle((0, 0), 1, 1, fc=wash(RED, 0.56), ec=tone(RED), hatch="////", lw=0.38, label="P"),
        ],
        loc="upper right",
        ncol=2,
        handlelength=1.05,
        borderaxespad=0.32,
        columnspacing=1.05,
    )
    counts = fd.Ponly.to_numpy() * (5 * 160 * 2 * 16) / 100
    np.testing.assert_allclose(counts, [1, 0, 1, 0])
    np.testing.assert_allclose(fd.loss, fd.Wonly - fd.Ponly, atol=1e-9)
    np.testing.assert_allclose(
        [np.diff(fd.Wonly.iloc[[0, -1]])[0], np.diff(fd.loss.iloc[[0, -1]])[0]], [6.86328125, 6.8671875]
    )
    # Each row follows one quartile from the field to the matched endpoint experiment.
    panel(f, 0.7, 104.5, "f", "Exclusive hits and width", 7)
    f.txt(90.2, 104.5, "25,600 forecasts per quartile", 7.05, "right", GRAY)
    panel(f, 93.8, 104.5, "g", "Extra hits beyond P (%)", 100)
    step, top = 5.2, 112.7
    cols = [4.55, 19, 38.4, 60, 81.1]
    for x, head in zip(
        cols, ["Rank", "W only (%)", "P only (n)", "Exit to W only (%)", r"$\Delta w$ (SD)"]
    ):
        f.txt(x, 110.1, head, 7.05, "center", GRAY)
    for x, c, mk, name in [(97.3, ORANGE, "^", "Observed"), (121.8, BLUE, "o", "Uniform extension")]:
        key(f, x, 110.1, c, mk, "none", name, length=3.8)
    for i in range(5):
        rule(f, 1, top + i * step, 89.3, "#a0a0a0" if i in (0, 4) else HAIR)
    for i, r in enumerate(fd.itertuples()):
        for j, (x, v) in enumerate(
            zip(
                cols,
                [QT[i], f"{r.Wonly:.2f}", str(round(counts[i])), f"{r.exitToWonly:.2f}", f"{r.gap:.3f}"],
            )
        ):
            f.txt(
                x,
                top + (i + 0.5) * step,
                v,
                7.3,
                "center",
                co=tone(RED, 0.78) if j == 2 else INK,
                bold=(j == 0),
            )
    rr = buf[buf.group.isin(QT)].sort_values("group")
    np.testing.assert_allclose(rr.Wonly, fd.Wonly, atol=1.0e-10)
    assert np.ptp(rr.uniformExtra) < 1e-11
    comb = f.ax(96.5, top, 65.9, step * 4)
    comb.set(xlim=(0, 50), ylim=(4, 0), xticks=range(0, 51, 10), yticks=[])
    comb.spines["left"].set_visible(False)
    comb.spines["bottom"].set_color(GRAY)
    for i in range(5):
        comb.axhline(i, c="#a0a0a0" if i in (0, 4) else HAIR, lw=0.38)
    for i, row in enumerate(rr.itertuples()):
        y = i + 0.5
        comb.plot([row.Wonly, row.uniformOnly], [y, y], lw=0.72, c="#959595")
        for k, c, mk in [("Wonly", ORANGE, "^"), ("uniformOnly", BLUE, "o")]:
            p, lo, hi = [getattr(row, k + s) for s in ("", "_lo", "_hi")]
            comb.errorbar(
                p,
                y,
                xerr=[[p - lo], [hi - p]],
                fmt=mk,
                c=tone(c, 0.84),
                ms=3.2 + 0.45 * (mk == "^"),
                mew=0.75,
                mfc="white",
                capsize=1.55,
                elinewidth=0.65,
                zorder=3,
            )
    panel(f, 0.7, 140.8, "h", "Onset coverage gap", 12)
    panel(f, 55, 140.8, "i", "Onset width gap", 66.5)
    panel(f, 110, 140.8, "j", "Gap in Q4 minus Q1", 120.8)
    key(f, 45, 146, BLUE, "o", "-", "Lead 8")
    key(f, 67.5, 146, ORANGE, "^", DASH, "Lead 16")
    for i, (k, yt, ylim, yl) in enumerate(
        [
            ("loss", [20, 30, 40], (16, 47), "W − P (pp)"),
            ("gap", [0.2, 0.4, 0.6, 0.8], (0, 0.94), "W − P (SD)"),
        ]
    ):
        ax = frame(f.ax(loc[i], 150, widths[i], 18.2))
        ax.set(xticks=Q, xticklabels=QT, xlim=(0.68, 4.32), yticks=yt, ylim=ylim, ylabel=yl)
        for j, (_, c, mk, ls) in enumerate(ACMP):
            df = d[(d.window == "early") & (d.h == (8, 16)[j])].sort_values("quartile")
            x = Q + (j - 0.5) * 0.075
            err(ax, df, x, k, c, cap=1.65)
            ax.plot(x, df[k], c=c, ls=ls, marker=mk, ms=3.05 + 0.43 * j, mew=0.77, mfc="white", zorder=4)
    ax = f.ax(121.4, 146.4, 41.5, 21.8)
    ax.set(
        xticks=[0, 1],
        xticklabels=["First issue", "Full onset"],
        xlim=(-0.52, 1.52),
        ylim=(-12, 29),
        yticks=[-10, 0, 10, 20],
        ylabel="Contrast (pp)",
    )
    zero(ax)
    for j, (_, c, mk, _) in enumerate(ACMP):
        h = (8, 16)[j]
        dd = (
            grad[(grad.H == 48) & (grad.method == "AC") & (grad.h == h)]
            .set_index("window")
            .loc[["first", "early"]]
        )
        t = test[test.h == h].set_index("window").loc[["first", "early"]]
        np.testing.assert_allclose(t.estimate, dd.Q4minusQ1, atol=1e-12)
        for i, window in enumerate(dd.index):
            loss = d[(d.h == h) & (d.window == window)].sort_values("quartile").loss.to_numpy()
            np.testing.assert_allclose(loss[-1] - loss[0], dd.Q4minusQ1.iloc[i], atol=1e-12)
            x = i + [-0.171, 0.171][j]
            mu, lo, hi = dd.loc[window, ["Q4minusQ1", "Q4minusQ1_lo", "Q4minusQ1_hi"]]
            gradrect(ax, x - 0.139, x + 0.139, 0, mu, c, low=0.19, high=0.88)
            ax.errorbar(
                x,
                mu,
                yerr=[[mu - lo], [hi - mu]],
                fmt=mk,
                c=tone(c, 0.7),
                ms=2.8 + 0.4 * j,
                capthick=0.6,
                mew=0.65,
                capsize=1.6,
                elinewidth=0.65,
                mfc="white",
                zorder=4,
            )
            ax.text(
                x,
                hi + 1.0 if mu >= 0 else lo - 1.05,
                num(mu),
                ha="center",
                va="bottom" if mu >= 0 else "top",
                c=tone(c, 0.70) if j else BLUE,
                size=6.85,
            )
    save(f, "FigS5_curvature_mechanism")
