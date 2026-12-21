"""One scheduled interval trace, verification clock and feedback histories."""

from scripts.n38_v15_w25 import *


def draw():
    f = Sheet(171)
    sample = sorted([r for r in rows("trajectory", amp=1.5) if 32 <= r["t"] <= 72], key=lambda r: r["t"])
    t = arr(sample, "t") - 48
    e = arr(sample, "error")
    for j, (label, c, txt) in enumerate(
        [("X", X, "Baseline"), ("W", W, "Shadow"), ("P", P, "Self-updated")]
    ):
        x0 = [11.6, 67.9, 124][j]
        f.letter(x0 - (10.2 if j == 0 else 5.2), 3.3, "abc"[j])
        f.title(x0, 3.5, txt + "  " + label)
        a = f.ax(x0, 8, 51.4, 32.9)
        if j != 1:
            lo, hi = [arr(sample, label + l) for l in "LU"]
        else:
            lo = np.minimum(arr(sample, "XL"), arr(sample, "OL"))
            hi = np.maximum(arr(sample, "XU"), arr(sample, "OU"))
        assert lo.min() > -1.12 and hi.max() < 1.5
        hit = (lo <= e) & (hi >= e)
        print(label, "trace hits in onset", hit[(t >= 0) & (t < 16)].sum())
        a.axvspan(0, 16, fc=Shade, alpha=0.68, lw=0)
        for x in [0, 16]:
            a.axvline(x, c=G, lw=0.58, ls=(0, (2, 2)), zorder=2.2)
        a.set(xlim=(-16.6, 24.5), ylim=(-1.12, 1.53), yticks=[-1, 0, 1], xticks=[-16, -8, 0, 8, 16, 24])
        if not j:
            a.set_ylabel(r"Offset from centre (SD)")
        else:
            a.tick_params(labelleft=False)
        frame(a)
        thin_axis(a, [-0.5, 0.5])
        ribbon(a, t, lo, hi, c, inner=0.105, outer=0.66, z=1.1, mid=0.5 * (lo + hi))
        a.axhline(0, c=G, ls=(0, (1.2, 2.2)), lw=0.46, alpha=0.72, zorder=1.25)
        nh = int(hit[(t >= 0) & (t < 16)].sum())
        assert nh == [8, 9, 9][j]
        at(a, 8, 1.26, f"{nh}/16 hits", K, 7.1)
        for v in [lo, hi]:
            a.plot(t, v, c=c, lw=1.0)
        a.plot(t, e, color=K, lw=0.75)
        a.scatter(t[hit], e[hit], color=K, edgecolors="none", marker="o", s=5.5, zorder=5)
        a.scatter(
            t[~hit], e[~hit], color="white", edgecolors=K, linewidths=0.65, marker="o", s=10.0, zorder=6
        )
        at(
            a,
            -14.6,
            1.26,
            (("X" if label == "W" else label) + " feedback"),
            ink(c),
            7,
            "left",
            weight="bold",
        )
        if j == 1:
            a.set_xlabel("Forecast issue time relative to onset (steps)")
    legend(
        f,
        [handle(K, "Hit", "None", "o", ms=2.6), handle(K, "Miss", "None", "o", "white", 3.25)],
        164.9,
        3.5,
        2,
        handlelength=0.7,
        fontsize=7,
    )
    f.letter(1.4, 57.2, "d")
    f.title(11.6, 57.4, "Verification at lead 16")
    f.letter(88.2, 57.2, "e")
    f.title(99, 57.4, "Feedback histories at long leads")
    legend(
        f,
        [handle(c, m, "None", mk, ms=3.7) for m, c, mk in methods],
        164,
        57.4,
        2,
        handlelength=0.7,
        columnspacing=1.0,
        fontsize=7.3,
    )
    # Rows are individual issuances, each with observed lag h=16.
    a = f.ax(11.6, 64.5, 70, 39.5)
    a.set(
        xlim=(-22, 17.2),
        ylim=(-0.85, 21.5),
        xticks=[-20, -16, -8, 0, 8, 16],
        yticks=[],
        xlabel="Time relative to onset (steps)",
    )
    a.spines["left"].set_visible(False)
    a.axvspan(0, 16, fc=Shade, alpha=0.67, lw=0)
    for x in [0, 16]:
        a.axvline(x, c=G, lw=0.6, ls=(0, (2.6, 2.2)))
    prior, bridge, new = BLUE, ORANGE, RED
    for s in range(-20, 1):
        c = prior if s <= -16 else (bridge if s < 0 else new)
        h = 16
        a.plot([s, s + h], [-s, -s], color=c, alpha=0.85, lw=1.1 if s in (-16, 0) else 0.63)
        a.plot([s], [-s], marker="o", mfc="white", ms=2.9, mew=0.78, mec=c)
        a.plot([s + h], [-s], marker="o", ms=3.05, color=c, mew=0)
    at(a, 2, 18.5, "By onset", prior, 7.3, "left", weight="bold")
    at(a, -21.2, 5.5, "Bridging", ink(bridge), 7.3, "left", weight="bold")
    at(a, -21.2, 0.03, "At onset", ink(new), 7.3, "left", weight="bold")
    legend(
        f,
        [handle(K, "Issue", "None", "o", "white", 3), handle(K, "Verification", "None", "o", ms=3)],
        44.2,
        61.9,
        2,
        handlelength=0.8,
        fontsize=7,
    )
    b = f.ax(99, 64.5, 76.6, 39.5)
    b.set(
        xlim=(-0.55, 3.55),
        ylim=(25, 102),
        yticks=[50, 70, 90],
        xticks=range(4),
        xticklabels=["Neither", "Bridging", "By onset", "Both"],
        ylabel="Site coverage (%)",
        xlabel="Groups using their own miss indicators",
    )
    zero(b, 90)
    at(b, -0.617, 29.6, "Mean", G, 6.4, "right", clip_on=False)
    b.axhline(35, c=hair, lw=0.5, zorder=0)
    b.axvline(1.5, color=fog, lw=0.65, ls=(0, (2, 2)), zorder=0.5)
    for n0, idx in enumerate([0, 2, 1, 3]):
        for j, (label, c, mk) in enumerate(methods):
            x = n0 + (-1 if j == 0 else 1) * 0.196
            v = F["switch"][j, :, idx]
            # Exact observations, grouped in 2.5 percentage-point bins for
            # horizontal placement only. Vertical positions are unmodified.
            bins = np.floor(v / 2.5)
            delta = np.empty_like(v)
            for h in np.unique(bins):
                where = np.where(bins == h)[0]
                # fixed offset order removes any value-dependent sorting
                delta[where] = (
                    (np.arange(len(where)) - (len(where) - 1) / 2) / max(25, len(where)) * 0.335
                )
            b.scatter(x + delta, v, s=3.0, color=c, lw=0, alpha=0.66, zorder=2)
            at(b, x, 29.6, f"{v.mean():.1f}", ink(c), 6.45, weight="bold")
            q1, q3 = np.quantile(v, [0.25, 0.75])
            b.plot([x, x], [q1, q3], lw=1.23, c=mix(c, K, 0.63), zorder=3)
            b.plot(
                x,
                v.mean(),
                marker=mk,
                markersize=4.1 + j * 0.5,
                mew=0.68,
                mfc="white",
                mec=mix(c, K, 0.56),
                zorder=4,
            )
            b.plot(x, v.mean(), marker=mk, markersize=1.8, mew=0, mfc=ink(c), zorder=5)
    for x, s in zip(range(4), ["00", "01", "10", "11"]):
        b.text(
            x,
            1.075,
            r"$C_{" + s + "}$",
            transform=b.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=7.4,
        )
    # Matched issue-by-issue replays, independent trajectory sample.
    f.letter(1.4, 119.7, "f")
    f.title(11.6, 119.9, "Feedback replays at lead 16, H = 48")
    f.letter(88.2, 119.7, "g")
    f.title(99, 119.9, "Switching pending indicators last")
    S = sorted(rows("n37_exploratory_ac16"), key=lambda v: v["t"])
    t = arr(S, "t")
    a = f.ax(11.6, 129, 70, 30.8)
    b = f.ax(99, 129, 76.6, 30.8)
    a.set(ylim=(-30, 40), yticks=[-20, 0, 20, 40], ylabel="Difference from X (pp)")
    b.set(ylim=(-1.6, 26), yticks=[0, 5, 10, 15, 20], ylabel=r"Loss $C_{10}-C_{11}$ (pp)")
    for ax in (a, b):
        frame(ax)
        ax.set(
            xlim=(-0.3, 15.3), xticks=[0, 3, 6, 8, 10, 12, 15], xlabel="Issue time from onset (steps)"
        )
        zero(ax)
        ax.axvline(3, c=G, ls=(0, (2, 2)), lw=0.55, zorder=0.3, ymax=(0.245 if ax is b else 1))
        ax.axvline(8, c=G, ls=(0, (2, 2)), lw=0.55, zorder=0.3)
    names = []
    for lab, key, cc, ls in [
        ("00", "G", ink(W), (0, (4, 2))),
        ("01", "bridgeOnlyMinusX", G, (0, (1.4, 1.65))),
        ("10", "preOnlyMinusX", X, "-"),
        ("11", "N", P, "-"),
    ]:
        v = np.array([ci(s, key) for s in S])
        names.append(handle(cc, r"$C_{" + lab + "}$", ls, lw=1.04))
        bandline(a, t, v, cc, ls=ls, lw=1.15 if lab == "11" else 0.97)
    legend(f, names, 46.5, 124.7, 4, columnspacing=1.0, handlelength=1.3, fontsize=7.0)
    v = -np.array([ci(s, "bridgeLast") for s in S])[:, [0, 2, 1]]
    np.testing.assert_allclose(v[:, 0], arr(S, "preOnlyMinusX") - arr(S, "N"))
    assert np.all(v[:, 0] >= -1e-6)
    b.set_xlim(-0.48, 15.48)
    for xx, (mean, lo, hi) in zip(t, v):
        gradrect(b, xx - 0.35, xx + 0.35, 0, mean, RED, low=0.15, high=0.95, edge=True, z=1.0)
        b.errorbar(
            xx,
            mean,
            yerr=[[mean - lo], [hi - mean]],
            fmt="none",
            ecolor=ink(RED),
            elinewidth=0.77,
            capsize=1.5,
            capthick=0.68,
            zorder=3,
        )
    for k, d in [(3, 0.0), (8, 0.0)]:
        at(
            b,
            k - d,
            v[k, 2] + 2.85,
            f"{v[k, 0]:.2f}",
            ink(RED),
            7.1,
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.38),
        )
    # Never magnify the long-history contrast. Same issue clock and pp scale.
    histories = []
    for code in ["S", "L"]:
        obs = sorted(rows("cost", history=code), key=lambda r: r["t"])
        np.testing.assert_array_equal(arr(obs, "t"), t)
        histories.append(arr(obs, "C10") - arr(obs, "C11"))
    sh, lng = histories
    np.testing.assert_allclose(v[:, 0], sh, atol=1e-8)
    np.testing.assert_allclose([sh.mean(), lng.mean()], [12.16845703125, 0.051025390625])
    assert lng.min() >= 0 and lng.max() < 0.115
    b.plot(
        t,
        lng,
        color=BLUE,
        ls=(0, (3.2, 1.8)),
        lw=1.03,
        marker="s",
        ms=2.4,
        mew=0.67,
        mfc="white",
        zorder=5,
    )
    gradient_key(f, 112.65, 123.25, 4.9, 2.75, RED)
    f.txt(99, 124.65, "Mean", 7.12, co=G)
    f.txt(118.85, 124.65, f"48 steps  {sh.mean():.2f} pp", 7.12, co=ink(RED))
    legend(
        f,
        [handle(BLUE, f"192 steps  {lng.mean():.2f} pp", (0, (3, 1.6)), "s", "white", 2.65, 1.0)],
        159.2,
        124.65,
        1,
        fontsize=7.12,
        handlelength=2.2,
        labelcolor=BLUE,
    )
    # Report the near-zero series at three observed times on a common pp scale.
    at(b, 0.07, 22.85, "Issue", G, 6.7, "left")
    at(b, 4.54, 22.85, "192 steps", G, 6.7, "right", bbox=dict(fc="white", ec="none", pad=0.4))
    b.plot([0.03, 4.58], [21.48, 21.48], color=fog, lw=0.42)
    for row, k in enumerate([3, 8, 12]):
        at(b, 0.15, 19.56 - 3.27 * row, "+" + str(k), G, 6.85, "left")
        at(
            b,
            4.42,
            19.56 - 3.27 * row,
            f"{lng[k]:.3f}",
            BLUE,
            6.95,
            "right",
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    f.save("Fig2")


if __name__ == "__main__":
    draw()
