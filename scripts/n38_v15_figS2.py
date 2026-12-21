"""Two paired experiments. X and P stay paired within each family."""

from scripts.n38_v15_style import *

keys = ["R", "wide", "BL", "tuned"]
terms = [r"Range $\pm A$", r"Range $\pm 1.5A$", "Gain 0.400", "Gain 0.015"]
f = Sheet(133)
f.title(1.5, 2.7, "Calibration range, amplitude sample")
f.title(91.3, 2.7, "Gain after 192 steps")
for x in (1.8, 91.6):
    f.f.add_artist(
        Line2D(
            [x / f.w, (x + 84.2) / f.w],
            [1 - 5.8 / f.h] * 2,
            color=fog,
            lw=0.5,
            transform=f.f.transFigure,
        )
    )
legend(
    f,
    [handle(AC, "AC", "none", "o", ms=3.3), handle(MP, "MP", "none", "^", ms=3.6)],
    155,
    2.7,
    2,
    handlelength=1.0,
    columnspacing=1.1,
)
for z, k in enumerate(keys):
    x = [11.6, 53, 101.6, 143][z]
    sz = 32.5
    f.letter(x - 8.6, 9.75, "abcd"[z])
    f.title(x, 9.75, terms[z])
    a = f.ax(x, 13.8, sz, sz)
    a.set(xlim=(-2, 102), ylim=(-2, 102), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    frame(a)
    a.plot([0, 100], [0, 100], c=G, lw=0.57, ls=(0, (3.6, 2.7)), zorder=0)
    a.axhline(90, lw=0.6, color=G, ls=(0, (1, 2.6)), zorder=0)
    if z % 2 == 0:
        a.set_ylabel("Coverage of P (%)")
    else:
        a.tick_params(labelleft=False)
    # Leave the data cloud free of summary symbols. Counts occupy an empty corner.
    at(a, 74.0, 26.2, r"$P > X$", G, 6.85)
    for j, (m, c, shape) in enumerate(methods):
        xcov = F[k][j, :, 1]
        pcov = F[k][j, :, 3]
        assert xcov.size == 160 and pcov.min() > 33 and np.all(xcov != pcov)
        a.scatter(
            xcov,
            pcov,
            c=c,
            s=3.65 + j * 1.55,
            alpha=0.65,
            marker=shape,
            edgecolor="white",
            lw=0.12,
            zorder=2,
        )
        count = int((pcov > xcov).sum())
        assert count == ((11, 1), (156, 146), (4, 4), (160, 157))[z][j]
        y0 = 16.0 - 10.25 * j
        at(a, 54, y0, m, ink(c), 6.45, "left", weight="bold")
        at(a, 98, y0, f"{count}/160", ink(c), 6.65, "right")
    a.tick_params(pad=1.9, length=2.1)
    a.set_xlabel("Coverage of X (%)")

# Matching rows of means and family spreads in panels e and g.
f.letter(1.5, 60.65, "e")
f.title(8.4, 60.65, "Onset coverage (%)")
f.letter(78.5, 60.65, "f")
f.title(85.2, 60.65, "Paired difference (pp)")
f.letter(126.3, 60.65, "g")
f.title(133.1, 60.65, "Pre-change width (SD)")
top = 68.7
dy = 6.54
for xx, ww in [(1.6, 73.5), (78, 44.3), (126, 50)]:
    for y0 in [0, 2, 4, 6, 8]:
        yy = 1 - (top + y0 * dy) / f.h
        f.f.add_artist(
            Line2D(
                [xx / f.w, (xx + ww) / f.w],
                [yy] * 2,
                color=hair if y0 in [2, 6] else fog,
                lw=0.39 if y0 in [2, 6] else 0.52,
                transform=f.f.transFigure,
                zorder=-1,
            )
        )
f.txt(1.7, 65.8, "Setting", 6.9, co=G)
for xx in [26.6, 130.2]:
    for i, cc in enumerate([X, P]):
        f.txt(xx + 9.35 * i, 65.8, "XP"[i], 7.2, "center", ink(cc), bold=True)
f.txt(83.7, 65.8, "P − X", 7.1, "center", G)
f.txt(106.2, 65.8, "95% CI", 6.9, "center", G)
for xx in (58.15, 159.65):
    f.txt(xx, 65.8, "Distributions", 6.9, "center", G)
axs = [f.ax(x, top, w, 8 * dy) for x, w in [(41.9, 32.5), (90.2, 31.8), (143.75, 31.85)]]
for i, a in enumerate(axs):
    limits = [(0, 103), (-31, 31), (0, 1.4)][i]
    ticks = [[0, 25, 50, 75, 100], [-30, -15, 0, 15, 30], [0, 0.4, 0.8, 1.2]][i]
    a.set(ylim=(7.5, -0.5), xlim=limits, yticks=[], xticks=ticks)
    a.spines["left"].set_visible(False)
    a.tick_params(length=1.9, pad=2.1, labelsize=6.55)
    a.patch.set_alpha(0)
    if i == 1:
        a.axvline(0, c=G, lw=0.62, ls=(0, (3, 2)))
    if i == 2:
        a.set_xticklabels(["0", "0.4", "0.8", "1.2"])


# A pointwise, fixed-bandwidth density for each method and policy.
def curve(v, stride, n):
    v = np.asarray(v)
    bw = 2.5 if n == 1 else 0.04

    def smooth(delta):
        return np.mean(np.exp(-0.5 * (delta / bw) ** 2), axis=1) / bw / np.sqrt(2 * np.pi)

    # Reflect at coverage boundaries and at zero for physical widths.
    D = stride[:, None]
    q = smooth(D - v) + smooth(D + v)
    if n == 1:
        q += smooth(D + v - 200)
    return q


def ranges(a, sample, y, base, n):
    for j, (c, idx) in enumerate([(X, 1), (P, 3)]):
        v = sample[:, idx]
        mu = v.mean()
        f.txt(base + 9.35 * j, top + (y + 0.5) * dy, f"{mu:.{n}f}", 7.1, "center", ink(c))
        ref = np.linspace(0, 100 if n == 1 else 1.4, 301)
        assert v.min() >= 0 and v.max() <= ref[-1]
        q = curve(v, ref, n)
        sign = 2 * j - 1
        # Common units, per-curve peak normalization. Only the profile outlines
        # carry density information. An axial gradient is clipped to the path.
        area = np.trapezoid(q, ref)
        assert abs(area - 1) < 0.003
        loc = y + sign * 0.020
        far = loc + sign * 0.373
        level = loc + (far - loc) * q / q.max()
        if not j:
            a.plot([0, ref[-1]], [y, y], c=hair, lw=0.34, zorder=0.1)
        path = mpl.patches.Polygon(
            np.vstack([[ref[0], loc], np.column_stack([ref, level]), [ref[-1], loc]]),
            closed=True,
            transform=a.transData,
        )
        fill = gradmesh(
            a, [ref[0], ref[-1]], [loc, far], np.array([[0.12, 0.12], [0.90, 0.90]]), c, z=0.5
        )
        fill.set_clip_path(path)
        a.plot(ref, np.where(q > q.max() * 0.004, level, np.nan), c=c, lw=0.55, zorder=1.4)
        if q[-1] > 0.05 * q.max():
            a.plot([ref[-1], ref[-1]], [loc, level[-1]], c=c, lw=0.48)
        a.plot([mu, mu], [loc, far], color=ink(c), lw=0.9, zorder=1.6)


for z, k in enumerate(keys):
    f.txt(1.7, top + (2 * z + 1) * dy, [r"$\pm A$", r"$\pm 1.5A$", "0.400", "0.015"][z], 7.45, bold=True)
    for j, (m, c, s) in enumerate(methods):
        y = 2 * z + j
        f.txt(14.5, top + (y + 0.5) * dy, m + ("†" if y == 7 else ""), 7.45, co=ink(c), bold=True)
        ranges(axs[0], F[k][j], y, 26.6, 1)
        ranges(axs[2], F[k + "width"][j], y, 130.2, 2)
        n, l, u = paired(m, -1, arm=k)
        f.txt(89.1, top + (y + 0.5) * dy, mark(n, 2), 7.1, "right")
        gradrect(
            axs[1],
            0,
            n,
            y - 0.213,
            y + 0.213,
            c,
            horizontal=True,
            low=0.04,
            high=0.60,
            edge=False,
            z=0.18,
        )
        axs[1].errorbar(
            n,
            y,
            xerr=[[n - l], [u - n]],
            fmt=s,
            color=ink(c),
            ms=3.3 if j == 0 else 3.7,
            mfc=c if y != 7 else "white",
            mew=0.65,
            capsize=2.35,
            elinewidth=0.84,
            lw=0,
            zorder=2,
        )
f.txt(1.8, 130.1, "†  At gain 0.015, MP failed the pre-change coverage check at lead 8.", 7.2, co=G)
f.save("FigS2")
