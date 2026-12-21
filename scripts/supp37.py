"""W25 descriptive diagnostics only. Never fit, select or simulate here."""

from pathlib import Path
import numpy as np
import pandas as pd
from scripts.stats37 import draws, with_intervals, HISTORIES, METHODS, BRANCHES, LEADS, POLICIES
from scripts.stats37 import RUN as r, OUT as o, ROOT, yaml

c = yaml.safe_load((ROOT / "configs/nova37.yaml").read_bytes())

tau = c["tau"]
g = {"sub": 5}


def wave(ramp, steps=32):
    # Keep N36's absolute microstep clock even when computing a short suffix.
    t = (tau * g["sub"] + np.arange(steps * g["sub"]) + 0.5) / g["sub"] - tau
    if not ramp:
        return np.zeros_like(t)
    return np.sign(ramp) * c["amp"] / 2 * (1 - np.cos(np.pi * np.clip(t / abs(ramp), 0, 1)))


def load():
    # All physical quantities in unstandardized KS units. One set per family.
    u = np.empty((160, 64))
    y = np.empty((7, 160, 4, 64))
    hit = np.empty((7, 3, 2, 4, 5, 160, 4), dtype="<u8")
    left = np.empty_like(hit)
    gain = np.empty((6, 3, 2, 2, 2, 5, 160, 4, 3))
    logs = []
    for i in range(0, 160, 16):
        z = slice(i, i + 16)
        for p in range(5):
            f = r / f"b{i:03d}_p{p}.npz"
            with np.load(f) as data:
                if p == 0:
                    u[z] = data["field"]
                    y[:, z] = data["targets"]
                    sim = data["stamp"][0]
                assert sim == data["stamp"][0]
                logs.append([i, p, f.stat().st_size, float(data["seconds"]), *data["stamp"]])
                hit[:, :, :, :, p, z] = data["bits"]
                left[:, :, :, :, p, z] = data["left"]
                gain[:, :, :, :, :, p, z] = data["gains"]
    assert not (hit & left).any()
    log = pd.DataFrame(
        logs, columns="first panel bytes seconds physical_and_noise prediction_and_target".split()
    )
    assert log.physical_and_noise.nunique() == 10 and log.prediction_and_target.nunique() == 50
    return u, y, hit, left, gain, log


def exposure():
    rows = []
    for rmp in BRANCHES:
        for h in LEADS:
            for t in range(h):
                v = wave(rmp)[5 * t : 5 * (t + h)]
                rows.append(
                    [
                        rmp,
                        h,
                        t,
                        np.mean(v),
                        np.mean(np.abs(v) > 1),
                        np.abs(v).max(),
                        np.sum(wave(rmp)[: 5 * (t + h)]) / 5,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns="branch h t mean_signed_A fraction_outside peak_A cumulative_to_target_A_steps".split(),
    )


def curvature(u):
    k = 2 * np.pi * np.fft.rfftfreq(64, 22 / 64)
    a = np.abs(np.fft.irfft(-(k**2) * np.fft.rfft(u)))
    rank = np.argsort(np.argsort(a, axis=1, kind="stable"), axis=1)
    groups = [np.ones_like(a, dtype=bool)] + [rank // 16 == q for q in range(4)]
    assert all((q.sum(1) == 16).all() for q in groups[1:])
    return a, groups


def unpack(v):
    return np.unpackbits(
        np.ascontiguousarray(v).view("u1").reshape(*v.shape, 8), axis=-1, bitorder="little"
    ).astype(bool)


def transitions(u, y, hit, left, joint):
    """Only the issue at onset. No fixed-endpoint comparison at later issues."""
    curv, groups = curvature(u)
    crossings = []
    displacement = []
    ci = []
    for j, h in enumerate(LEADS):
        # family x site, never replicated across the model panels in the physical table
        delta = y[:, :, j] - y[:1, :, j]
        for g, mask in enumerate(groups):
            for b, ramp in enumerate(BRANCHES[1:], 1):
                z = delta[b][mask]
                displacement.append(
                    [
                        h,
                        ramp,
                        g,
                        len(z),
                        curv[mask].mean(),
                        z.mean(),
                        abs(z).mean(),
                        np.sqrt(np.square(z).mean()),
                        np.mean(z > 0),
                    ]
                )
        for k, history in enumerate(HISTORIES):
            for m, method in enumerate(METHODS):
                a = unpack(hit[:, k, m, j])
                low = unpack(left[:, k, m, j])
                high = ~(a | low)
                for b, ramp in enumerate(BRANCHES[1:], 1):
                    events = [a[0], a[b], a[0] & low[b], a[0] & high[b], low[0] & a[b], high[0] & a[b]]
                    # A fixed endpoint crossing must agree with the sign of the physical displacement.
                    pos = delta[b][None, :, None, :] > 0
                    neg = delta[b][None, :, None, :] < 0
                    assert not ((events[2] | events[5]) & ~neg).any()
                    assert not ((events[3] | events[4]) & ~pos).any()
                    for g, mask in enumerate(groups):
                        v = np.stack(
                            [
                                (z * mask[None, :, None, :]).sum(-1) * 100 / (64 if g == 0 else 16)
                                for z in events
                            ]
                        )
                        old, new, xl, xu, el, eu = v
                        assert np.array_equal(new - old, el + eu - xl - xu)
                        sums = v.mean((1, 2))
                        for t, method_arm in enumerate(POLICIES):
                            crossings.append(
                                [
                                    method,
                                    history,
                                    h,
                                    ramp,
                                    g,
                                    method_arm,
                                    *sums[:, t],
                                    sums[1, t] - sums[0, t],
                                ]
                            )
                        if h >= 8 and history != "D":
                            key = dict(method=method, history=history, h=h, branch=ramp, quartile=g)
                            net = new - old
                            ci.append(
                                (
                                    key,
                                    dict(
                                        dN=net[..., 3] - net[..., 1],
                                        dP=net[..., 3],
                                        dX=net[..., 1],
                                        dW=net[..., 2],
                                        dO=net[..., 0],
                                    ),
                                )
                            )
    columns = "method history h branch quartile policy initial forced exitLeft exitRight enterLeft enterRight change"
    phys = "h branch quartile sites absCurvature meanShift meanAbsShift rmsShift fractionPositive"
    return dict(
        crossings=pd.DataFrame(crossings, columns=columns.split()),
        displacement=pd.DataFrame(displacement, columns=phys.split()),
        first_change=with_intervals(ci, joint),
    )


def gain_tables(gain, joint):
    rows = []
    for j, h in enumerate([8, 16]):
        for k, history in enumerate(["S", "L"]):
            for m, method in enumerate(METHODS):
                for a, rho in enumerate(c["gain_diagnostic"]):
                    subset = gain[a, :, k, m, j]
                    for ramp, sign, z in [
                        (0, 0, subset[0]),
                        (8, -1, subset[1]),
                        (8, 1, subset[2]),
                        (8, 0, subset[1:].mean(0)),
                    ]:
                        key = dict(method=method, history=history, h=h, ramp=ramp, sign=sign, rho=rho)
                        vals = {}
                        for t, pol in enumerate(POLICIES):
                            cv, w, dist = np.moveaxis(z[:, :, t], -1, 0)
                            vals[pol] = 100 * cv
                            vals[pol + "width"] = w
                            vals[pol + "score"] = w + 20 * dist
                        vals.update(
                            N=vals["P"] - vals["X"], G=vals["W"] - vals["X"], Psi=vals["P"] - vals["W"]
                        )
                        rows.append((key, vals))
    return with_intervals(rows, joint)


def cross_check(tables):
    # Independent links to the sealed main statistics.
    line = (
        pd.read_csv(o / "timeline.csv")
        .query("t==0")
        .set_index(["method", "history", "h", "ramp", "sign"])
    )
    a = tables["crossings"].query("quartile==0")
    for x in a.itertuples():
        for ramp, sign, val in [(0, 0, x.initial), (abs(x.branch), int(np.sign(x.branch)), x.forced)]:
            z = line.loc[(x.method, x.history, x.h, ramp, sign)]
            assert abs(val - z[x.policy]) < 1e-10
    cols = ["method", "history", "h", "ramp", "sign"]
    base = pd.read_csv(o / "absolute.csv").query('window=="early"').set_index(cols + ["policy"])
    b = tables["gains"].query("rho==0.4")
    for x in b.itertuples():
        for pol in POLICIES:
            z = base.loc[(x.method, x.history, x.h, x.ramp, x.sign, pol)]
            assert abs(x._asdict()[pol] - z.coverage) < 1e-10
            assert abs(x._asdict()[pol + "width"] - z.width) < 1e-10
            assert abs(x._asdict()[pol + "score"] - z.score) < 1e-10
    return dict(transition_anchor_checks=len(a) * 2, gain_anchor_checks=len(b) * 12)


def main():
    u, y, hit, left, gain, logs = load()
    p, f = draws(c)
    joint = (p[:, :, None] * f[:, None, :]).reshape(len(p), -1)
    result = transitions(u, y, hit, left, joint)
    result.update(gains=gain_tables(gain, joint), exposure=exposure())
    check = cross_check(result)
    check.update(rows={k: len(table) for k, table in result.items()}, scope="descriptive only")
    for k, table in result.items():
        table.to_csv(o / f"{k}.csv", index=False)
    print(check)


if __name__ == "__main__":
    main()
