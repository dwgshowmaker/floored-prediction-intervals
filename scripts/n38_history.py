"""History scan, phase averaging, complete-family reversal frequencies and balanced ANOVA."""

from scripts.n38_stats import *
import itertools


def load(ii):
    a = {}
    for i, p in blocks():
        path = R / f"scan_{ii}_{i}_{p}.npz"
        assert path.exists(), path
        with np.load(path) as d:
            for key in d.files:
                if key not in a:
                    a[key] = np.empty((5, 160, 2, 2, 2, 21))
                z = np.moveaxis(d[key], 3, 0)
                a[key][p, i : i + 16, 0] = z[:, 0]
                a[key][p, i : i + 16, 1] = (z[:, 1] + z[:, 2]) / 2
    return a


def arrays(a):
    d = met(a)
    d.update(
        recentX=a[..., 12] * 100, recentP=a[..., 13] * 100, wX=a[..., 5], wW=a[..., 6], wP=a[..., 7]
    )
    d["Q"] = d["N"] - d["N"][..., :1, :, :]
    return d


def dif(a):
    n = met(a)["N"]
    return n[..., 1] - n[..., 0]


def grouping(a):
    for i, b in enumerate(["fixed", "ramp"]):
        for j, m in enumerate(methods):
            yield i, j, dict(branch=b, method=m)


def rows(a, meta, interval=True):
    d = arrays(boot(a) if interval else a.mean((0, 1))[None])
    for i, j, labels in grouping(a):
        for l, h in enumerate(hs):
            z = dict(**meta, **labels, h=h)
            v = {k: y[:, i, j, l] for k, y in d.items()}
            v.update(
                DeltaN=d["N"][:, i, j, 1] - d["N"][:, i, j, 0],
                Q8=d["Q"][:, i, j, 0],
                Q16=d["Q"][:, i, j, 1],
            )
            yield measures(z, v) if interval else dict(z, **{k: w[0] for k, w in v.items()})


def shifts(a, b, meta, tests):
    u, v = map(dif, (a, b))
    for i, j, labels in grouping(a):
        x, y = u[:, :, i, j], v[:, :, i, j]
        ds = boot(np.stack([x, y, y - x], 2))
        z = measures(
            dict(**labels, **meta),
            dict(
                short=ds[:, 0],
                long=ds[:, 1],
                shift=ds[:, 2],
                reversal_pct=familyrate(lambda a, b: (a > 1e-9) & (b < -1e-9), x, y),
                negative_shift_pct=familyrate(lambda a, b: b < a - 1e-9, x, y),
            ),
        )
        z["families"] = round(z["reversal_pct"] * 1.6)
        z["bootstrap_reversal_pct"] = 100 * ((ds[1:, 0] > 0) & (ds[1:, 1] < 0)).mean()
        if i == 1 and meta["comparison"] == "random":
            tests.append(dict(method=labels["method"], shift=z["shift"], p=test(ds[:, 2])))
        yield z


def phase(a):
    return [np.mean([a["R" + str(h)] for h in window], axis=0) for window in windows]


def phase_detail(a):
    rows0 = []
    harm = []
    random = []
    choices = []
    for l, w in enumerate(windows):
        center = [48, 192][l]
        extra = range(center - 16, center + 17)
        sample = np.random.default_rng(rng()["phase"][l]).choice(w, 160)
        choices.extend(dict(family=i, center=center, H=h) for i, h in enumerate(sample))
        random.append(np.stack([a["R" + str(h)][:, i] for i, h in enumerate(sample)], 1))
        for i, j, labels in grouping(a):
            means = []
            for h in extra:
                y = a["R" + str(h)].mean((0, 1))
                v = met(y)
                means.append(
                    {
                        **{k + str(hh): z[i, j, b] for k, z in v.items() for b, hh in enumerate(hs)},
                        "DeltaN": dif(y)[i, j],
                        "recentX8": 100 * y[i, j, 0, 12],
                        "recentX16": 100 * y[i, j, 1, 12],
                    }
                )
            for name, y in pd.DataFrame(means).items():
                f = y.to_numpy()
                s = f[8:24]
                t = np.arange(-16, 17)
                F = lambda freq: np.column_stack(
                    [np.sin(t * 2 * np.pi / freq), np.cos(t * 2 * np.pi / freq)]
                )
                lin = np.column_stack([np.ones_like(t), t])
                X = np.column_stack([lin, F(8), F(16), F(32)])
                beta = np.linalg.lstsq(X, f, rcond=None)[0]
                z = dict(center=center, **labels, metric=name)
                rows0.append(
                    dict(
                        **z,
                        mean=s.mean(),
                        minimum=s.min(),
                        maximum=s.max(),
                        span=np.ptp(s),
                        half_range=np.ptp(s) / 2,
                        amplitude16=abs(np.fft.rfft(s)[1]) / 8,
                        amplitude8=abs(np.fft.rfft(s)[2]) / 8,
                        negative_phases=int((s < 0).sum()),
                    )
                )
                harm.append(
                    dict(
                        **z,
                        trend=beta[1],
                        A8=np.linalg.norm(beta[2:4]),
                        A16=np.linalg.norm(beta[4:6]),
                        A32=np.linalg.norm(beta[6:8]),
                        residual_rms=np.mean((f - X @ beta) ** 2) ** 0.5,
                    )
                )
    write("wp1_phase_summary", rows0)
    write("wp1_harmonics", harm)
    write("wp1_random_offsets", choices)
    return random


def partition(a):
    # Orthogonal functional ANOVA, equal weight on each observed cell, interactions retained.
    assert a.shape == (8, 5, 160)
    pieces = {(): a.mean()}
    out = {}
    for k in range(1, 4):
        for ix in itertools.combinations(range(3), k):
            v = a.mean(tuple(j for j in range(3) if j not in ix), keepdims=True)
            for prev, z in pieces.items():
                if set(prev) <= set(ix):
                    v = v - z
            pieces[ix] = v
            out["_".join(["init", "fit", "family"][i] for i in ix)] = np.mean(v**2)
    assert abs(sum(out.values()) - a.var()) < 1e-8
    return dict(total_var=a.var(), **{k: 100 * v / a.var() for k, v in out.items()})


def initseries(a, b):
    for i, j, meta in grouping(a):
        for label, arr in [("short", a), ("long", b)]:
            x = met(arr[:, :, i, j])
            for name in ("N", "Psi", "G"):
                for k, h in enumerate([8, 16, "equal"]):
                    yield (
                        dict(**meta, window=label, metric=name, h=h),
                        x[name][:, :, k] if k < 2 else x[name].mean(-1),
                    )
            yield dict(**meta, window=label, metric="DeltaN", h="16-8"), dif(arr)[:, :, i, j]
        yield dict(**meta, window="long-short", metric="shift", h="16-8"), (dif(b) - dif(a))[:, :, i, j]


def run(check=False):
    a = load(0)
    scan = []
    tests = []
    sh = []
    ph = []
    sr = []
    if not check:
        for k, v in a.items():
            scan.extend(
                rows(
                    v,
                    dict(
                        rule=k[0],
                        H=int(k[1:]),
                        recent_count8=min(8, int(k[1:]) - 7),
                        recent_count16=min(16, int(k[1:]) - 15),
                    ),
                )
            )
        write("wp1_history_scan", scan)
        ran = phase_detail(a)
        for mode, pair in [
            ("anchors", [a["R48"], a["R192"]]),
            ("average", phase(a)),
            ("random", ran),
            ("B_anchors", [a["B48"], a["B192"]]),
        ]:
            sh.extend(shifts(*pair, dict(comparison=mode), tests))
            for label, x in zip(["short", "long"], pair):
                for z in rows(x, dict(comparison=mode, window=label)):
                    w = met(x)["N"][
                        :, :, int(z["branch"] == "ramp"), methods.index(z["method"]), hs.index(z["h"])
                    ]
                    value(z, "negative_family_pct", familyrate(lambda u: u < -1e-9, w))
                    z["bootstrap_negative_pct"] = 100 * (boot(w)[1:] < 0).mean()
                    ph.append(z)
        for offset in range(-16, 17):
            sr.extend(
                shifts(
                    a["R" + str(48 + offset)],
                    a["R" + str(192 + offset)],
                    dict(comparison="paired_offset", offset=offset),
                    tests,
                )
            )
        write("wp1_reversal", sh)
        write("wp1_reversal_offsets", sr)
        write("wp1_phase_bootstrap", ph)
        df = pd.DataFrame(tests)
        df["holm"] = holm(df.p)
        write("wp1_tests", df)
    del a
    vv = {}
    raw = []
    rr = []
    init = []
    for ii in range(1, 9):
        a = load(ii)
        for mode, pair in [("anchors", [a["R48"], a["R192"]]), ("average", phase(a))]:
            rr.extend(shifts(*pair, dict(comparison=mode, init=ii), tests))
            for label, x in zip(["short", "long"], pair):
                init.extend(rows(x, dict(init=ii, comparison=mode, window=label)))
            for meta, z in initseries(*pair):
                key = tuple(dict(comparison=mode, **meta).items())
                vv.setdefault(key, []).append(z)
                raw.append(dict(key, init=ii, estimate=z.mean()))
        del a
    va = []
    ranges = []
    for key, vals in vv.items():
        v = np.stack(vals)
        m = v.mean((1, 2))
        va.append(dict(key, **partition(v)))
        ranges.append(
            dict(
                key,
                average=m.mean(),
                minimum=m.min(),
                maximum=m.max(),
                sd=m.std(ddof=1),
                negative=int((m < 0).sum()),
                **measures({}, dict(conditional=boot(v.mean(0)))),
            )
        )
    write("wp1_init_trajectories", init)
    write("wp1_init_shifts", rr)
    write("wp1_variance", va)
    write("wp1_init_ranges", ranges)


if __name__ == "__main__":
    run()
