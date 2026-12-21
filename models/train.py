"""N18 CUDA training and held-out selection. Explicit invocation only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
import torch
from torch import nn
from torch.nn import functional as F

from .mixed import compute
from .sampling import streams, raw, norms, windows, physical, normal, normalized
from .network import model
from .inference import predict, config, load_network

K = ndtri(0.95)


def export(net, path):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def source(c, name, p, role):
    ids, obs = streams(c, name, p, role)
    g = c["systems"][name]
    full = raw(name, g, ids, (g["L"] + max(g["H"])) * c["origins"])
    assert np.isfinite(full).all() and abs(full).max() < 200
    return full, obs


def params(y):
    return y[:, 0], F.softplus(y[:, 1]) + 1e-4


def loss(raw, y, method):
    m, s = params(raw)
    if method == "Q":
        return (0.05 * s + 0.5 * F.relu((m - y).abs() - s)).mean()
    l = s.log() + 0.5 * ((m - y) / s).square()
    return (l * s.detach() if method == "B" else l).mean()


def device(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def unpack(pred, arm):
    m, s = pred[:, 0], np.logaddexp(0, pred[:, 1]) + 1e-4
    return m, s if arm == "Q" else K * s


def scores(m, w, y, gauss=False):
    e = y.astype(float) - m
    u = np.abs(e)
    z = dict(
        mae=u,
        mse=e**2,
        coverage=(u <= w).astype(float),
        width=2 * w,
        score=2 * w + 20 * np.maximum(u - w, 0),
    )
    if gauss:
        s = w / K
        t = e / s
        z.update(
            nll=0.5 * t**2 + np.log(s) + 0.5 * np.log(2 * np.pi),
            crps=s
            * (
                t * (2 * ndtr(t) - 1)
                + np.sqrt(2 / np.pi) * np.exp(-0.5 * t**2)
                - 1 / np.sqrt(np.pi)
            ),
        )
    return z


def inverse(logz, tau=0.12, steps=16):
    # case x switch x lead x site. Use the active branch for implicit differentiation.
    with torch.no_grad():
        lo = torch.full_like(logz[0, 0, :, 0], -16.0)
        hi = -lo
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            hit = torch.sigmoid((mid[:, None] - logz) / tau).mean(-1).amin(1).mean(0)
            lo, hi = torch.where(hit < 0.90, mid, lo), torch.where(hit < 0.90, hi, mid)
        a = 0.5 * (lo + hi)
        prob = torch.sigmoid((a[:, None] - logz) / tau)
        worst = prob.mean(-1).argmin(1, keepdim=True).unsqueeze(-1).expand(-1, 1, -1, logz.size(-1))
        p = prob.gather(1, worst)
        weight = p * (1 - p)
        weight = weight / weight.sum((0, 1, 3), keepdim=True).clamp_min(1e-12)
    shift = (weight * logz.gather(1, worst)).sum((0, 1, 3))
    return a + (shift - shift.detach())


def objective(pred, e, arm, tau=0.12, active=1):
    w = F.softplus(pred) + 0.0001
    left, right = w[:, 0, None], w[:, 1, None]
    width = w.sum(1).mean((0, 2))
    penalty = (F.relu(-e - left) + F.relu(e - right)).mean(-1)
    if arm == "M":
        return 0.025 * width.mean() + 0.5 * penalty.amax(1).mean()
    base = 0.025 * width.mean() + 0.5 * penalty.mean()
    if arm == "R":
        return base
    assert arm == "U"
    z = torch.maximum(-e / left, e / right)
    a = inverse(z.clamp_min(1e-7).log(), tau)
    direct = 0.025 * (width * a.exp()).mean()
    return base + active * 0.75 * (direct - base)


def labels(c, name, p, role, data, stats, d):
    x, y, u = windows(c, name, data, stats, role == "train")
    path = d / f"{name}_{p}_{role}_labels.npy"
    if not path.exists():
        g = c["systems"][name]
        mu, sd = [np.ravel(stats[a])[0] for a in ("mean", "sd")]
        v = np.stack(
            [y if t == 0 else (physical(name, g, u, t) - mu) / sd for t in c["support"]], 1
        )
        assert np.isfinite(v).all()
        np.save(path, v.astype("f"))
    return x, y, np.load(path, allow_pickle=False)


def timed(c, name, p, s, tag, x, y):
    init = c["root"] + 700000 + p * 1000 + s
    torch.manual_seed(init)
    net = model(name).cuda()
    initial = {k: v.detach().clone() for k, v in net.state_dict().items()}
    rate = device(c["lr"])
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.01, fused=True, capturable=True
    )
    stream = torch.Generator(device="cuda").manual_seed(init + 50000)
    order = torch.randint(len(x), (16000, c["batch"]), generator=stream, device="cuda")
    X, Y = x[:48].clone(), y[:48].clone()

    def update(arm):
        opt.zero_grad(set_to_none=True)
        raw = net(X)
        loss = compute(raw, Y, "H")[0] if arm == "H" else objective(raw, Y, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return loss, norm

    graphs = {}
    for arm in ["R", "H"] if tag == "H" else [tag]:
        for _ in range(6):
            update(arm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = update(arm)
        for _ in range(6):
            graph.replay()
        graphs[arm] = (graph, out)
    net.load_state_dict(initial)
    for state in opt.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                value.zero_()
    sec = c["seconds"]
    count = 0
    warm = 0
    elapsed = 0.0
    torch.cuda.synchronize()
    start = time.perf_counter()
    while elapsed < sec:
        arm = "R" if tag == "H" and elapsed < c["warm_fraction"] * sec else tag
        graph, out = graphs[arm]
        rate.fill_(c["lr"] * (0.525 + 0.475 * math.cos(math.pi * elapsed / sec)))
        for _ in range(1 if elapsed > sec - 0.03 else c["block"]):
            ix = order[count]
            torch.index_select(x, 0, ix, out=X)
            torch.index_select(y, 0, ix, out=Y)
            graph.replay()
            count += 1
        if arm != tag:
            warm = count
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    assert int(next(iter(opt.state.values()))["step"]) == count
    assert all(torch.isfinite(v).all() for v in net.parameters())
    return net, dict(
        arm=tag,
        init=init,
        steps=count,
        warm=warm,
        seconds=elapsed,
        last=float(out[0].detach()),
        gradient=float(out[1]),
        prefix=hashlib.sha256(order[:500].cpu().numpy().tobytes()).hexdigest(),
        batches=hashlib.sha256(order[:count].cpu().numpy().tobytes()).hexdigest(),
    )


def fit(c, name, p, seed, arm, train, val, r):
    run = f"{name}_{p}_{seed}_{arm}"
    init = c["root"] + 700000 + p * 1000 + seed
    torch.manual_seed(init)
    net = model(name).cuda()

    x, y = map(device, train)
    t = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    lr = device(c["lr"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True)
    indices = torch.randint(
        len(x),
        (c["steps"], c["batch"]),
        generator=torch.Generator(device="cuda").manual_seed(init + 50000),
        device="cuda",
    )
    X, Y = x[: c["batch"]].clone(), y[: c["batch"]].clone()
    history = []

    def step():
        opt.zero_grad(set_to_none=True)
        raw = net(X)
        l = loss(raw, Y, arm)
        l.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return l, norm

    for i, ix in enumerate(indices):
        rate = c["lr"] * (0.525 + 0.475 * math.cos(math.pi * i / (len(indices) - 1)))
        lr.fill_(rate)
        torch.index_select(x, 0, ix, out=X)
        torch.index_select(y, 0, ix, out=Y)
        if i < 6:
            out = step()
        else:
            if i == 6:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = step()
            graph.replay()
        if not i or (i + 1) % 200 == 0 or i + 1 == len(indices):
            pred = predict(net, val[0])
            m, w = unpack(pred, arm)
            row = dict(
                step=i + 1,
                lr=rate,
                loss=float(out[0].detach()),
                gradient=float(out[1]),
                halfwidth=w.mean((0, 2)).tolist(),
            )
            row.update(
                {k: v.mean((0, 2)).tolist() for k, v in scores(m, w, val[1], arm != "Q").items()}
            )
            history.append(json.dumps(row, allow_nan=False))
    (r / (run + ".jsonl")).write_text("\n".join(history) + "\n")

    export(net, r / (run + ".npz"))
    return net, dict(
        run=run,
        seconds=time.perf_counter() - t,
        windows=len(x),
        batch_hash=hashlib.sha256(indices.cpu().numpy().tobytes()).hexdigest(),
    )


def train(c, d, r):
    rows = []
    bases = []
    normalizations = {}
    for h, (name, g) in enumerate(c["systems"].items()):
        for p in range(5):
            tr = source(c, name, p, "train")
            stats = norms(name, tr[0])
            normalizations[f"{name}_{p}"] = stats
            x, y, t = labels(c, name, p, "train", tr, stats, d)
            vx, vy, _ = labels(c, name, p, "valid", source(c, name, p, "valid"), stats, d)
            for j, s in enumerate(c["seeds"]):
                k = f"{name}_{p}_{s}"
                base, rec = fit(c, name, p, s, "B", (x, y), (vx, vy), r)
                bases.append(rec)
                a, b = device(x), device(t - predict(base, x)[:, :1].astype("f"))
                turn = (h + p * 2 + j) % 3
                order = c["arms"][turn:] + c["arms"][:turn]
                for attempt in range(2):
                    group = []
                    for i, tag in enumerate(order):
                        net, info = timed(c, name, p, s, tag, a, b)
                        group.append(
                            dict(
                                key=k,
                                system=name,
                                panel=p,
                                seed=s,
                                trial=attempt,
                                position=i,
                                **info,
                            )
                        )
                        export(net, r / (k + "_" + tag + ".npz"))
                    elapsed = np.array([z["seconds"] for z in group])
                    passed = (
                        max(abs(elapsed - c["seconds"]).max(), np.ptp(elapsed))
                        <= c["operating_limit"] * c["seconds"]
                    )
                    assert len(set(z["prefix"] for z in group)) == 1
                    for z in group:
                        rows.append(dict(**z, valid=passed, kept=passed or attempt == 1))
                    print(
                        k,
                        attempt,
                        order,
                        elapsed.round(5),
                        [z["steps"] for z in group],
                        passed,
                        flush=True,
                    )
                    pd.DataFrame(rows).to_csv(r / "clock.csv", index=False)
                    if passed:
                        break

    pd.DataFrame(bases).to_csv(r / "bases.csv", index=False)
    (r / "normalization.json").write_text(json.dumps(normalizations, indent=2), encoding="utf-8")
    return normalizations, pd.DataFrame(rows)


def required(n, m, c):
    return ((n + 1) * m * int(round(c * 100)) + 99) // 100


def quantile(z, n, levels):
    # Input shape [h, scenario if applicable, examples]. Each trajectory has the same mass.
    assert z.shape[-1] % n == 0
    ix = [required(n, z.shape[-1] // n, q) - 1 for q in levels]
    if max(ix) >= z.shape[-1]:
        out = np.full((len(ix), *z.shape[:-1]), np.inf)
        for j, i in enumerate(ix):
            if i < z.shape[-1]:
                out[j] = np.partition(z, i, axis=-1)[..., i]
        return out
    return np.moveaxis(np.partition(z, ix, axis=-1)[..., ix], -1, 0)


def threshold(z, n):
    f = quantile(z.transpose(2, 1, 0, 3).reshape(4, z.shape[1], -1), n, [0.9])[0].max(1)
    a = np.sort(z, axis=3).max(1)
    t = quantile(a.transpose(1, 0, 2).reshape(4, -1), n, [0.9])[0]
    assert np.all(t >= f - 1e-10)
    return np.stack([f, t])


def radius(v):
    return np.logaddexp(0, v) + 1e-4


def ensemble(pair, mode):
    return (pair[0]["B"][:, 0] + pair[1]["B"][:, 0]) * 0.5, (
        radius(pair[0][mode[0]]) + radius(pair[1][mode[1]])
    ) * 0.5


def select(c, r, stats, timings):
    # The held-out stream uses panel 7, with 64 trajectories rather than 32.
    params = dict(c, valid=c["selection"])
    rows = []
    pairs = []
    for name, g in c["systems"].items():
        data = source(params, name, 7, "valid")
        u = windows(params, name, data, dict(mean=0.0, sd=1.0))[2]
        targets = np.stack(
            [physical(name, g, u, t) for t in np.linspace(-1.25, 1.25, c["fitgrid"])], axis=1
        )
        for p in range(c["sets"]):
            k = f"{name}_{p}"
            windows_x = windows(params, name, data, stats[k])[0]
            y = normal(targets, {"stats": stats[k]})
            pair = []
            for seed in c["seeds"]:
                pair.append(
                    {
                        arm: predict(
                            load_network(r / f"{k}_{seed}_{arm}.npz", name, "cuda"), windows_x
                        )
                        for arm in ["B"] + c["arms"]
                    }
                )
            vals = []
            for arm in c["menus"]:
                m, w = ensemble(pair, arm)
                q = threshold(normalized(y, m, w), c["selection"])[1]
                width = (w.sum(1).mean((0, 2)) * q).mean()
                vals.append(width)
                rows.append(dict(key=k, model=arm, width=width))
            mode = c["menus"][int(np.argmin(vals))]
            for seed, arm in zip(c["seeds"], mode, strict=True):
                key = f"{k}_{seed}"
                (row,) = timings[
                    (timings.key == key) & (timings.arm == arm) & timings.kept
                ].itertuples()
                pairs.append(
                    dict(
                        system=name,
                        panel=p,
                        seed=seed,
                        objective={"R": "mean", "M": "max"}[arm],
                        centre=f"{key}_B.npz",
                        radius=f"{key}_{arm}.npz",
                        init=row.init,
                        radius_updates=row.steps,
                        elapsed_seconds=row.seconds,
                        valid_timing=row.valid,
                    )
                )
    pd.DataFrame(rows).to_csv(r / "candidates.csv", index=False)
    pd.DataFrame(pairs).to_csv(r / "pairs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA training requires a CUDA-enabled PyTorch installation and NVIDIA GPU")
    c = config("training")
    args.output.mkdir(exist_ok=False, parents=True)
    data = args.output / "labels"
    weights = args.output / "model_weights"
    data.mkdir()
    weights.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        stats, timings = train(c, data, weights)
        select(c, weights, stats, timings)
