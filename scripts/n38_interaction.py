"""Distinguish shifts on fixed trajectories from the extra shift under drift."""

from scripts.n38_history import *


def run():
    a = load(0)
    random = []
    for offset in rng()["phase"]:
        k = rng()["phase"].index(offset)
        w = np.random.default_rng(offset).choice(windows[k], 160)
        random.append(np.stack([a["R" + str(h)][:, i] for i, h in enumerate(w)], 1))
    rows = []
    summary = []
    allpairs = []
    for label, pair in [
        ("R", [a["R48"], a["R192"]]),
        ("B", [a["B48"], a["B192"]]),
        ("average", phase(a)),
        ("random", random),
    ]:
        q0, q1 = pair
        for i, method in enumerate(methods):
            d0 = dif(q0)[..., i]
            d1 = dif(q1)[..., i]
            change = boot(d1 - d0)
            fixed = change[:, 0]
            ramp = change[:, 1]
            z = measures(
                dict(mode=label, method=method), dict(fixed=fixed, ramp=ramp, interaction=ramp - fixed)
            )
            rows.append(z)
            for window, arr in zip(["short", "long"], pair):
                v = boot(arr[:, :, :, i].mean(3))
                b = met(v)
                z = dict(mode=label, method=method, window=window)
                summary.append(
                    measures(
                        z, dict(**{k: y[:, 1] for k, y in b.items()}, Q=b["N"][:, 1] - b["N"][:, 0])
                    )
                )
    for m, method in enumerate(methods):
        x, y = [np.stack([dif(a["R" + str(h)])[:, :, 1, m].mean(0) for h in w]) for w in windows]
        means = x.mean(1)[:, None], y.mean(1)[None]
        allpairs.append(
            dict(
                method=method,
                phase_pairs=256,
                pooled_flips=int(((means[0] > 0) & (means[1] < 0)).sum()),
                expected_family_reversal_pct=100 * ((x[:, None] > 0) & (y[None] < 0)).mean(),
                min_family_reversal_pct=100 * ((x[:, None] > 0) & (y[None] < 0)).mean(-1).min(),
                max_family_reversal_pct=100 * ((x[:, None] > 0) & (y[None] < 0)).mean(-1).max(),
            )
        )
    rates = []
    for branch, tag in enumerate(["fixed", "ramp"]):
        for m, method in enumerate(methods):
            for rule, grid in [("R", Hs), ("B", [48, 192, 256, 512])]:
                by_h = np.stack([dif(a[rule + str(h)])[:, :, branch, m].mean(0) for h in grid])
                for j, h in enumerate(grid):
                    for k in range(j + 1, len(grid)):
                        short, long = by_h[j], by_h[k]
                        rates.append(
                            dict(
                                branch=tag,
                                method=method,
                                rule=rule,
                                Hshort=h,
                                Hlong=grid[k],
                                short=short.mean(),
                                long=long.mean(),
                                shift=(long - short).mean(),
                                reversal_pct=100 * ((short > 0) & (long < 0)).mean(),
                                negative_shift_pct=100 * (long < short).mean(),
                            )
                        )
    write("wp1_reversal_all_H", rates)
    write("wp1_drift_interaction", rows)
    write("wp1_phase_equal", summary)
    write("wp1_all_phase_pairs", allpairs)


if __name__ == "__main__":
    run()
