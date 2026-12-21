"""Data checks and shared journal-scale drawing conventions. All distances in mm."""

from pathlib import Path
import os, csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.font_manager import findfont
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib import transforms

D = Path(os.environ["N38_V15_DATA"]) / "legacy"
from scripts.n38_v15_export import save as export

with np.load(D / "families.npz") as z:
    F = {k: z[k] for k in z}
with np.load(D / "field.npz") as z:
    FIELD = {k: z[k] for k in z}


def convert(s):
    try:
        return float(s)
    except ValueError:
        return s


def getdata(name):
    with (D / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return [{k: convert(v) for k, v in r.items()} for r in csv.DictReader(f)]


data = {p.stem: getdata(p.stem) for p in D.glob("*.csv")}


def rows(name, **kw):
    return [r for r in data[name] if all(r[k] == v for k, v in kw.items())]


def match(name, **kw):
    (r,) = rows(name, **kw)
    return r


def arr(rs, k):
    return np.array([r[k] for r in rs])


def cell(m, h, a=1.5, arm="R"):
    return match("cells", method=m, amp=a, h=h, arm=arm)


def paired(m, h, term="N", a=1.5, arm="R"):
    r = match("paired", method=m, h=h, metric=term, amp=a, arm=arm)
    return np.array([r[k] for k in ["pp", "lo", "hi"]])


def traces(m, amp):
    return sorted(rows("timeline", amp=amp, method=m), key=lambda r: r["t"])


def family(m, k):
    rs = sorted(rows("track_signs", method=m, id=k), key=lambda r: r["track"])
    np.testing.assert_array_equal(arr(rs, "track"), np.arange(160))
    return arr(rs, "pp"), arr(rs, "sign")


def validate():
    assert FIELD["max_abs_check"] < 1e-9 and FIELD["sign"] == -1
    np.testing.assert_array_equal(FIELD["u0"][:49], FIELD["u1"][:49])
    for j, m in enumerate(("AC", "MP")):
        v = F["switch"][j]
        np.testing.assert_allclose(v[:, [0, 3]], F["R"][j][:, [2, 3]])
        for i, name in enumerate(["C00", "C10", "C01", "C11"]):
            np.testing.assert_allclose(
                v[:, i].mean(),
                np.mean([100 * match("bridge", arm="R", amp=1.5, h=h, method=m)[name] for h in (8, 16)]),
                atol=1.0e-7,
            )
        for k in ["R", "wide", "BL", "tuned"]:
            a = F[k][j]
            for l, p in enumerate("OXWP"):
                np.testing.assert_allclose(
                    a[:, l].mean(), np.mean([100 * cell(m, h, 1.5, k)[p] for h in (8, 16)]), atol=1.0e-7
                )
            np.testing.assert_allclose((a[:, 3] - a[:, 1]).mean(), paired(m, -1, arm=k)[0], atol=1.0e-7)
            for b, t in [(1, "X"), (3, "P")]:
                np.testing.assert_allclose(
                    F[k + "width"][j, :, b].mean(),
                    np.mean([cell(m, h, 1.5, k)[t + "pre_W"] for h in (8, 16)]),
                    atol=1e-7,
                )
        a, sg = family(m, "K01")
        b, sg2 = family(m, "K02")
        np.testing.assert_array_equal(sg, sg2)
        np.testing.assert_allclose(-a, F["R"][j, :, 3] - F["R"][j, :, 1], atol=1.0e-7)
        np.testing.assert_allclose((-a - b).mean(), paired(m, -1, a=0)[0], atol=1.0e-7)
        for h in (1, 4, 8, 16):
            r = match("direct", method=m, h=h, arm="R", amp=1.5)
            np.testing.assert_allclose(
                (r["won"] - r["lost"]) * 100 / r["total"], cell(m, h)["N"], atol=1.0e-7
            )
            for a in (0, 0.5, 1, 1.5):
                c = cell(m, h, a)
                np.testing.assert_allclose(c["N"], c["G"] + c["Psi"], atol=1.0e-7)
    for i, amp in enumerate([0, 1.5]):
        t = traces("AC", amp)
        for j, p in enumerate("OXWP"):
            for l, k in enumerate(["C", "W"]):
                np.testing.assert_allclose(
                    F["timeline"][i, :, :, 3 * j + l].mean(0), arr(t, p + k), atol=1e-6
                )
    assert np.where(arr(traces("AC", 1.5), "PC") - arr(traces("AC", 1.5), "XC") < 0)[0][0] == 19


validate()

# The six swatches printed on the supplied reference, in their original order.
BLUE, STEEL, ICE, GOLD, ORANGE, RED = ("#3767A8", "#7F9DC3", "#C7E5F2", "#FAC97B", "#FB8D5F", "#D0574F")
K = "#151515"
G = "#505050"
fog = "#B8B8B8"
hair = "#DEDEDE"


def mix(c, d, t):
    return mpl.colors.to_hex(
        (1 - t) * np.array(mpl.colors.to_rgb(c)) + t * np.array(mpl.colors.to_rgb(d))
    )


def ink(c):
    return mix(c, K, {ORANGE: 0.40, GOLD: 0.50, STEEL: 0.35, RED: 0.13}.get(c, 0))


def contrast(c):
    rgb = np.array(c[:3])
    y = np.dot(
        np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4), [0.2126, 0.7152, 0.0722]
    )
    return K if y > 0.20 else "white"


X, W, P, O = BLUE, ORANGE, RED, GOLD
AC, MP = STEEL, ORANGE
POS, NEG = BLUE, RED
Shade = mix(GOLD, "white", 0.73)
methods = [("AC", AC, "o"), ("MP", MP, "^")]
col = {"X": X, "W": W, "P": P, "O": O}
# A neutral zero and fixed endpoints keep the physical and signed scales centred.
fieldscale = CM.from_list(
    "field",
    [(0, BLUE), (0.22, STEEL), (0.41, ICE), (0.50, "white"), (0.64, GOLD), (0.82, ORANGE), (1, RED)],
    N=257,
)
diverge = CM.from_list(
    "diff",
    [(0, RED), (0.19, ORANGE), (0.36, GOLD), (0.50, "white"), (0.64, ICE), (0.81, STEEL), (1, BLUE)],
    N=257,
)
coverage_scale = CM.from_list("occ", [mix(ICE, "white", 0.60), ICE, STEEL, BLUE], N=256)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.6,
        "text.color": K,
        "axes.labelcolor": K,
        "axes.labelsize": 8.1,
        "axes.labelpad": 2.4,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.labelsize": 7.25,
        "ytick.labelsize": 7.25,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.4,
        "axes.linewidth": 0.58,
        "axes.edgecolor": K,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "legend.labelspacing": 0.4,
        "legend.columnspacing": 1.3,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "lines.solid_capstyle": "round",
        "lines.linewidth": 1.22,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "it",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "dynacal-figures-v2",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "path.simplify": False,
        "axes.unicode_minus": True,
    }
)


class Sheet:
    def __init__(self, h):
        self.h = h
        self.w = 178
        scale = 164.6 / 178
        self.f = plt.figure(figsize=(self.w * scale / 25.4, h * scale / 25.4))

    def ax(self, x, y, w, h):
        return self.f.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def txt(self, x, y, s, sz=7.6, align="left", co=K, bold=False, **o):
        return self.f.text(
            x / self.w,
            1 - y / self.h,
            s,
            ha=align,
            va="center",
            size=sz,
            color=co,
            weight="bold" if bold else "normal",
            **o,
        )

    def letter(self, x, y, s):
        return self.txt(x, y, s, 10.75, bold=True)

    def title(self, x, y, s):
        return self.txt(x, y, s, 8.35, bold=True)

    def bar(self, im, x, y, w, h, ticks, axis="horizontal", sz=6.85):
        a = self.ax(x, y, w, h)
        cb = self.f.colorbar(im, cax=a, orientation=axis, ticks=ticks)
        cb.outline.set_linewidth(0.38)
        cb.ax.tick_params(width=0.45, length=1.7, pad=1.6, labelsize=sz)
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
            cb.solids.set_edgecolor("face")
            cb.solids.set_linewidth(0.06)
        return cb

    def save(self, name):
        export(self, name)


def tiles(a, values, cmap, vmin, vmax, **kw):
    n, m = values.shape
    assert np.isfinite(values).all() and vmin <= values.min() and vmax >= values.max()
    im = a.pcolormesh(
        np.arange(m + 1) - 0.5,
        np.arange(n + 1) - 0.5,
        values,
        shading="flat",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        rasterized=False,
        edgecolors="face",
        linewidth=0.09,
    )
    a.set(xlim=(-0.5, m - 0.5), ylim=(n - 0.5, -0.5))
    return im


def handle(c, txt, ls="-", marker=None, fill=None, ms=4, lw=1.3):
    return Line2D(
        [],
        [],
        color=c,
        marker=marker,
        markersize=ms,
        lw=lw,
        ls=ls,
        label=txt,
        mec=c,
        mew=0.85,
        mfc=c if fill is None else fill,
    )


def mark(v, n=1):
    return f"{v:+.{n}f}".replace("-", "−")


def at(a, x, y, s, c=K, fs=7.2, ha="center", **kw):
    return a.text(x, y, s, ha=ha, va="center", color=c, size=fs, **kw)


def box(ax):
    for p in ax.spines.values():
        p.set_visible(True)
        p.set_linewidth(0.46)


def zero(a, val=0):
    a.axhline(val, lw=0.62, c=G, ls=(0, (3.2, 2.2)), zorder=0.4)


def flat(a):
    a.tick_params(length=0)
    for p in a.spines.values():
        p.set_visible(False)


def legend(f, handles, x, y, cols, **kw):
    return f.f.legend(
        handles=handles, bbox_to_anchor=(x / f.w, 1 - y / f.h), loc="center", ncol=cols, **kw
    )


def whisk(a, x, v, c=K, m="o", size=4, open=False, **kw):
    mid, l, h = v
    a.errorbar(
        x,
        mid,
        yerr=[[mid - l], [h - mid]],
        fmt=m,
        color=c,
        ms=size,
        mfc="white" if open else c,
        mew=0.8,
        capsize=2,
        elinewidth=0.85,
        lw=0,
        **kw,
    )


# Smooth vector interpolation. PDF uses native triangle shading and SVG uses
# linear gradients. Positions in these fills never alter the estimated edges.
def gradmesh(ax, xx, yy, strength, tone, z=1):
    cm = CM.from_list("paper_to_ink", ["white", tone], N=1024)
    return ax.pcolormesh(
        xx,
        yy,
        strength,
        cmap=cm,
        vmin=0,
        vmax=1,
        shading="gouraud",
        edgecolors="none",
        antialiased=False,
        zorder=z,
        rasterized=False,
    )


def gradrect(ax, x0, x1, y0, y1, tone, horizontal=False, low=0.25, high=0.99, edge=True, z=1):
    if abs(x1 - x0) < 1.0e-12 or abs(y1 - y0) < 1.0e-12:
        return
    s = np.array([[low, low], [high, high]])
    gradmesh(ax, [x0, x1], [y0, y1], s.T if horizontal else s, tone, z)
    if edge:
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="none",
                edgecolor=mix(tone, "white", 0.12),
                lw=0.42,
                zorder=z + 0.04,
            )
        )


def ribbon(ax, x, lo, hi, tone, inner=0.05, outer=0.67, z=1, mid=None):
    lo, hi = np.broadcast_arrays(np.asarray(lo), np.asarray(hi), np.asarray(x))[:2]
    assert np.all(lo <= hi + 1e-9)
    if mid is None:
        ys = [lo, hi]
        levels = [inner, outer]
    else:
        assert np.all((lo <= mid + 1e-9) & (mid <= hi + 1e-9))
        # Ease the gradient through the centre to avoid a false sharp line.
        ys = [lo, 0.5 * (lo + mid), mid, 0.5 * (hi + mid), hi]
        levels = [outer, inner + 0.31 * (outer - inner), inner, inner + 0.31 * (outer - inner), outer]
    y = np.array(ys)
    xx = np.broadcast_to(x, y.shape)
    mesh = gradmesh(ax, xx, y, np.broadcast_to(np.asarray(levels)[:, None], y.shape), tone, z)
    mesh._band = (np.array(x), y, levels, z)
    return mesh


def gradient_key(f, x, y, w, h, tone, reverse=False):
    k = f.ax(x, y, w, h)
    k.set(xlim=(0, 1), ylim=(0, 1))
    k.set_axis_off()
    gradrect(k, 0.02, 0.98, 0.97 if reverse else 0.03, 0.03 if reverse else 0.97, tone)


def frame(a):
    for side in ("left", "bottom", "right", "top"):
        s = a.spines[side]
        s.set_visible(True)
        s.set_linewidth(0.48)
        s.set_color(G)
    a.tick_params(direction="out", width=0.48, length=2.15)


def thin_axis(a, ticks=None):
    if ticks is not None:
        a.set_yticks(ticks, minor=True)
    a.tick_params(which="minor", length=1.4, width=0.42, color=G)
