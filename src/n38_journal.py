"""Reusable components adapted from the user's 05/09 figure source.

No project data, file discovery or rcParams mutation on import. Choose a
backend before importing this module when running headless. All Sheet
coordinates are in mm from the upper left. Use the style context through save.
"""

from contextlib import contextmanager
from pathlib import Path
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle, Polygon

BLUE, STEEL, ICE, GOLD, ORANGE, RED = ("#3767A8", "#7F9DC3", "#C7E5F2", "#FAC97B", "#FB8D5F", "#D0574F")
INK, GRAY, HAIR = "#151515", "#505050", "#DEDEDE"
FIELD = LinearSegmentedColormap.from_list(
    "field",
    [(0, BLUE), (0.22, STEEL), (0.41, ICE), (0.5, "white"), (0.64, GOLD), (0.82, ORANGE), (1, RED)],
    N=257,
)
EFFECT = LinearSegmentedColormap.from_list(
    "effect",
    [(0, RED), (0.19, ORANGE), (0.36, GOLD), (0.5, "white"), (0.64, ICE), (0.81, STEEL), (1, BLUE)],
    N=257,
)


@contextmanager
def journal_style(font=None):
    available = {f.name for f in fontManager.ttflist}
    family = font or next(
        (s for s in ("Arial", "Liberation Sans", "DejaVu Sans") if s in available), "DejaVu Sans"
    )
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 7.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 8.1,
        "axes.labelpad": 2.4,
        "axes.linewidth": 0.58,
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "legend.borderpad": 0,
        "legend.columnspacing": 1.3,
        "legend.handletextpad": 0.5,
        "lines.solid_capstyle": "round",
        "lines.linewidth": 1.22,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "sci-paper-figures-v1",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": None,
        "path.simplify": False,
    }
    for axis in ("xtick", "ytick"):
        for key, val in (
            ("color", INK),
            ("labelsize", 7.25),
            ("major.width", 0.55),
            ("major.size", 2.5),
            ("major.pad", 2.4),
        ):
            style[f"{axis}.{key}"] = val
    with mpl.rc_context(style):
        yield


class Sheet:
    def __init__(self, height, width=178):
        self.w, self.h = float(width), float(height)
        if min(self.w, self.h) <= 0:
            raise ValueError("Use positive dimensions in mm")
        self.f = plt.figure(figsize=(self.w / 25.4, self.h / 25.4), layout="none")

    def ax(self, x, y, w, h):
        if x < 0 or y < 0 or min(w, h) <= 0 or x + w > self.w + 1e-8 or y + h > self.h + 1e-8:
            raise ValueError("Axis rectangle outside sheet")
        return self.f.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def txt(self, x, y, s, sz=7.6, align="left", co=INK, bold=False, **kwargs):
        return self.f.text(
            x / self.w,
            1 - y / self.h,
            s,
            ha=align,
            va="center",
            size=sz,
            color=co,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    def letter(self, x, y, s):
        return self.txt(x, y, s, 10.75, bold=True)

    def title(self, x, y, s):
        return self.txt(x, y, s, 8.35, bold=True)

    def save(self, stem, *, png_dpi=350, overwrite=False):
        """Pass an output path without an extension. Preserve the exact sheet size."""
        paths = [Path(str(stem) + "." + ext) for ext in ("pdf", "svg", "png")]
        if not overwrite and any(p.exists() for p in paths):
            raise FileExistsError("Choose a fresh stem or explicitly set overwrite=True")
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        self.f.savefig(paths[0], dpi=600, metadata={"CreationDate": None, "ModDate": None})
        self.f.savefig(paths[1], dpi=450, metadata={"Date": None})
        self.f.savefig(paths[2], dpi=png_dpi)
        plt.close(self.f)
        return paths


def _mesh(ax, x, y, strength, color, z):
    cmap = LinearSegmentedColormap.from_list("paper_to_ink", ["white", color], N=1024)
    return ax.pcolormesh(
        x,
        y,
        strength,
        cmap=cmap,
        vmin=0,
        vmax=1,
        shading="gouraud",
        edgecolors="none",
        antialiased=False,
        zorder=z,
        rasterized=False,
    )


def gradrect(ax, x0, x1, y0, y1, color, *, horizontal=False, low=0.20, high=0.95, edge=True, z=1):
    """Fade at the starting edge, saturate at the estimate. Handles signed bars."""
    if not np.all(np.isfinite([x0, x1, y0, y1])) or not 0 <= low <= high <= 1:
        raise ValueError("Invalid rectangle or gradient strength")
    if x0 == x1 or y0 == y1:
        return None
    s = np.array([[low, low], [high, high]])
    patch = _mesh(ax, [x0, x1], [y0, y1], s.T if horizontal else s, color, z)
    if edge:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=color, lw=0.4, zorder=z + 0.04))
    return patch


def ribbon(ax, x, lo, hi, color, *, mid=None, inner=0.07, outer=0.68, z=1):
    """True boundaries only. For two-sided fade, supply mid=(lo+hi)/2."""
    x, lo, hi = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, lo, hi)))
    if x.ndim != 1 or len(x) < 2 or not np.isfinite([x, lo, hi]).all():
        raise ValueError("Use finite 1-D arrays. Split missing spans explicitly")
    if np.any(np.diff(x) <= 0) or np.any(lo > hi) or not 0 <= inner <= outer <= 1:
        raise ValueError("Check x order, interval bounds or gradient limits")
    ys, levels = [lo, hi], [inner, outer]
    if mid is not None:
        mid = np.broadcast_to(np.asarray(mid, float), x.shape)
        if not np.isfinite(mid).all() or np.any((mid < lo) | (mid > hi)):
            raise ValueError("Midline lies outside interval")
        soft = inner + 0.31 * (outer - inner)
        ys = [lo, 0.5 * (lo + mid), mid, 0.5 * (hi + mid), hi]
        levels = [outer, soft, inner, soft, outer]
    y = np.asarray(ys)
    return _mesh(
        ax, np.broadcast_to(x, y.shape), y, np.broadcast_to(np.array(levels)[:, None], y.shape), color, z
    )


def density_half(ax, samples, grid, baseline, height, bandwidth, color, *, bounds=(None, None)):
    """Fixed-bandwidth reflected Gaussian profile with a mean mark. Each peak scaled independently.

    Use signed height for direction. For bounded data set true bounds and extend
    grid to those limits. Compare location and spread, not the profile heights.
    """
    v, g = np.asarray(samples, float), np.asarray(grid, float)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all():
        raise ValueError("Provide at least two finite observations")
    if g.ndim != 1 or len(g) < 3 or not np.isfinite(g).all() or np.any(np.diff(g) <= 0):
        raise ValueError("Expected increasing finite grid")
    if not np.isfinite([baseline, height, bandwidth]).all() or bandwidth <= 0 or height == 0:
        raise ValueError("Invalid bandwidth, height or baseline")
    if v.min() < g[0] or v.max() > g[-1]:
        raise ValueError("Grid clips observations")
    lo, hi = bounds
    if (lo is not None and not np.isclose(lo, g[0])) or (hi is not None and not np.isclose(hi, g[-1])):
        raise ValueError("Use the actual boundary as the grid endpoint")
    q = np.zeros_like(g)
    for center in [v] + [2 * b - v for b in bounds if b is not None]:
        for i in range(0, len(v), 1024):
            dist = (g[:, None] - center[None, i : i + 1024]) / bandwidth
            q += np.exp(-0.5 * dist**2).sum(axis=1)
    if not q.max() > 0:
        raise ValueError("Use a finer grid or check bandwidth")
    y = baseline + height * q / q.max()
    path = Polygon(
        np.vstack(([g[0], baseline], np.column_stack((g, y)), [g[-1], baseline])),
        closed=True,
        transform=ax.transData,
    )
    fill = gradrect(ax, g[0], g[-1], baseline, baseline + height, color, low=0.1, high=0.92, edge=False)
    fill.set_clip_path(path)
    ax.plot(g, np.where(q > 0.003 * q.max(), y, np.nan), c=color, lw=0.55)
    ax.plot([v.mean()] * 2, [baseline, baseline + height], c=color, lw=0.85)
    return float(v.mean())
