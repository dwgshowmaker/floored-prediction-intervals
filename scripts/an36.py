from scripts.locations import RUNS, ROOT, folder
import numpy as np, pandas as pd, yaml, json

r = RUNS / "N36"
o = folder("N36")
c = yaml.safe_load((ROOT / "configs/nova36.yaml").read_bytes())
hs = c["h"]
phases = ["all", "pre", "last", "bridge", "early", "transition", "post"]


def holm(p):
    rank = np.argsort(p)
    out = np.empty(len(p))
    out[rank] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[rank] * np.arange(len(p), 0, -1)))
    return out


def interval(v):
    return np.percentile(v, [2.5, 97.5])


def masks(h):
    t = np.arange(192)
    return [
        t >= 0,
        t + h <= 48,
        (t + h > 32) & (t + h <= 48),
        (t < 48) & (t + h > 48),
        (t >= 48) & (t < 48 + h),
        (t >= 48 + h) & (t < 80),
        t >= 80,
    ]


def wave(a, offset):
    t = (np.arange((208 + offset) * 5) + 0.5) / 5
    v = a / 2 * (1 - np.cos(np.pi * np.clip((t - 48 - offset) / 8, 0, 1)))
    if not a:
        assert not v.any()
    return v


def exposure():
    rows = []
    for a in c["amplitude"]:
        z = wave(a, 0)
        for h in hs:
            for s in range(48, 48 + h):
                v = z[5 * s : 5 * (s + h)]
                rows.append(
                    [a, h, s, v.mean(), v.max(), (v > 1).mean(), int(v.max() > 1), z[: 5 * s].sum() / 5]
                )
    return pd.DataFrame(rows, columns="amp h s mean peak beyond ever integral".split())


def pick(vals):
    def rank(z):
        d = max(abs(z[1] - 0.9), abs(z[2] - 0.9))
        return (not (0.88 <= z[1] <= 0.92 and 0.88 <= z[2] <= 0.92), round(d, 12), round(z[3], 12), z[0])

    a = min(vals, key=rank)
    return dict(rho=float(a[0]), feasible=bool(not rank(a)[0]))


def spec(k):
    lag = int(k[1:]) if k[0] in "if" else 0
    return (
        "B" if k in ["BL", "BS", "tuned"] else k if k in c["rules"] else "R",
        lag,
        lag if k[0] == "f" else 0,
    )


def floor(cal, k, j):
    return (
        cal[k][j]
        if k in ["narrow", "wide", "pool", "site"]
        else cal["origin"][j] * {"z0": 0, "z50": 0.5, "z75": 0.75}.get(k, 1)
    )


def same(a, b):
    if not np.array_equal(a, b):
        raise AssertionError("prefix/queue mismatch")


def blocks(role):
    off = 0 if role == "regular" else 144
    for i in range(0, c["n"][role], 16):
        for p in range(5):
            f = r / f"{role}_{off}_{i}_{p}.npz"
            yield f, i, p


def select():
    a = np.concatenate([np.load(f)["0_candidate"] for f, i, p in blocks("dev")])
    d = pd.DataFrame(a, columns="m h rho C IS".split()).groupby(["m", "rho", "h"], as_index=False).mean()
    rows = []
    choice = {}
    for j, m in enumerate(["AC", "MP"]):
        vals = []
        for rho, z in d[d.m == j].groupby("rho"):
            v = [rho, *z.C, z.IS.mean()]
            vals.append(v)
            rows.append([m, *v])
        choice[m] = pick(vals)
    pd.DataFrame(rows, columns="method rho C8 C16 IS".split()).to_csv(o / "selection.csv", index=False)
    (o / "choice.json").write_text(json.dumps(choice))
    # Independent enumeration checks the candidate table, eligibility and minimax order.
    for j, m in enumerate(["AC", "MP"]):
        rank = []
        for rho in c["candidates"]:
            sets = [a[(a[:, 0] == j) & (a[:, 1] == h) & (a[:, 2] == rho)] for h in [8, 16]]
            assert all(len(t) == 20 for t in sets)
            v, w = [sum(t[:, 3]) / 20 for t in sets]
            rank.append(
                (
                    min(v, w) < 0.88 or max(v, w) > 0.92,
                    round(max(abs(v - 0.9), abs(w - 0.9)), 12),
                    round(sum(t[:, 4].sum() for t in sets) / 40, 12),
                    rho,
                )
            )
        ok, _, _, k = sorted(rank)[0]
        assert k == choice[m]["rho"] and bool(not ok) == choice[m]["feasible"]


def weights():
    rng = np.random.default_rng(c["bootstrap_key"])
    return [rng.multinomial(k, [1 / k] * k, c["reps"]) / k for k in (5, 160, 160)]


def prob(v, b, pos):
    return (1 + np.sum(b - v >= v if pos else abs(b - v) >= abs(v))) / (len(b) + 1)


def eligible(lo, hi):
    return 0.88 <= lo <= hi <= 0.92


def load(role, library):
    files = list(blocks(role))
    sign = np.zeros(160)
    data = {}
    traces = {}
    cost = []
    for file, i, p in files:
        with np.load(file) as a:
            if p == 0:
                sign[i : i + 16] = a["sign"]
            else:
                same(sign[i : i + 16], a["sign"])
            cost.append(
                [
                    role,
                    i,
                    p,
                    file.stat().st_size,
                    a["elapsed"].item(),
                    sum(a[k][0] for k in a if k.endswith("cost")),
                ]
            )
            for k in a.files:
                if k.count("_") != 2:
                    continue
                amp, arm, field = k.split("_")
                key = (int(amp) / 2, arm)
                dic = data.setdefault(key, {})
                v = a[k]
                if field in ("queue", "trace"):
                    traces[(role, k)] = v
                    continue
                if field in ("sums", "post", "first", "paths"):
                    if field not in dic:
                        dic[field] = np.empty((8, 5, 160, *v.shape[2:]), v.dtype)
                    dic[field][:, p, i : i + 16] = v
                elif field == "run":
                    if field not in dic:
                        dic[field] = np.zeros_like(v)
                    dic[field][:, [0, 2]] += v[:, [0, 2]]
                    dic[field][:, 1] = np.maximum(dic[field][:, 1], v[:, 1])
                else:
                    if field not in dic:
                        dic[field] = np.zeros(v.shape)
                    dic[field] += v
    for (amp, k), b in data.items():
        for j, h in enumerate(hs):
            for l, m in enumerate(["AC", "MP"]):
                idx = 2 * j + l
                library[role, amp, k, m, h] = {f: v[idx] for f, v in b.items()}
    return sign, cost


def computeK(get):
    net = lambda k, a=1.5: get(k, a, 3) - get(k, a, 1)
    psi = lambda k, a=1.5: get(k, a, 3) - get(k, a, 2)
    return [
        -net("R"),
        net("R") - net("R", 0),
        psi("R") - psi("R", 0),
        net("f16") - net("f16", 0) - net("R") + net("R", 0),
        psi("V") - psi("M"),
        get("B", 1.5, 3) - get("V", 1.5, 3),
        -net("B"),
        net("L0") - net("S0"),
        -net("tuned"),
        psi("wide") - psi("R"),
    ]


def stats(lib, sign):
    p, b, w = weights()

    def boot(x, l):
        return (((w if l == "warm" else b) @ x.T) * p).sum(1)

    el = []
    tests = []
    direction = []
    tracks = []
    bud = []
    pairs = []
    for m in ["AC", "MP"]:
        eligible_all = json.loads((o / "choice.json").read_bytes())[m]["feasible"]
        for h in [8, 16]:
            v = lib["warm", 0, "tuned", m, h]["sums"][:, :, 2, 1, 0] / 16
            lo, hi = interval(boot(v, "warm"))
            eligible_all &= eligible(lo, hi)
            el.append([m, h, v.mean(), lo, hi, eligible(lo, hi)])

        def get(k, a, arm):
            l = "warm" if k in c["warm"] else "regular"
            return np.mean([100 * lib[l, a, k, m, h]["sums"][:, :, 4, arm, 0] / h for h in (8, 16)], 0)

        for j, x in enumerate(computeK(get), 1):
            l = "warm" if j in [8, 9] else "regular"
            code = "K%02d" % j
            pos = j in c["positive"]
            v = x.mean()
            ds = boot(x, l)
            a = x.mean(1)
            t = x.mean(0)
            raw = prob(v, ds, pos)
            loo = (a.sum() - a) / 4
            valid = (j != 9 or eligible_all) and np.ptp(ds) > 1e-12
            votes = int(np.sum(a * (1 if pos else np.sign(v)) > 0))
            tests.append(
                [
                    m,
                    code,
                    v,
                    *interval(ds),
                    raw,
                    raw if valid else 1.0,
                    votes,
                    abs(v) >= 1,
                    valid,
                    *a,
                    *loo,
                    *interval(p @ a),
                    *interval((w if l == "warm" else b) @ t),
                ]
            )
            for s in [0, -1, 1]:
                z = t if not s else t[sign[l] == s]
                direction.append([m, code, s, len(z), z.mean(), sum(z < 0), sum(z == 0), sum(z > 0)])
            tracks.extend([[m, code, i, int(sign[l][i]), z] for i, z in enumerate(t)])
        for l, amp, k in sorted(set(v[:3] for v in lib)):
            comparisons = [(k, 3, k, 1), (k, 2, k, 1)]
            if l == "regular" and k != "R":
                comparisons.append((k, 3, "R", 3))
            if k in ["V", "B", "L0", "tuned", "D0"]:
                comparisons.append((k, 3, dict(V="M", B="V", L0="S0", tuned="BL", D0="S0")[k], 3))
            for j in [*hs, 0, -1]:
                leads = [j] if j > 0 else hs if j == 0 else [8, 16]

                def mat(name, i, stage, col):
                    return np.mean(
                        [
                            lib[l, amp, name, m, h]["sums"][:, :, stage, i, col] / masks(h)[stage].sum()
                            for h in leads
                        ],
                        0,
                    )

                for name, i, ref, u in comparisons:
                    x = mat(name, i, 1, 1)
                    y = mat(ref, u, 1, 1)
                    assert y.mean() > 0
                    dv = 100 * (boot(x, l) / boot(y, l) - 1)
                    lo, hi = interval(dv)
                    bud.append(
                        [
                            l,
                            amp,
                            m,
                            j,
                            name,
                            "OXWP"[i],
                            ref,
                            "OXWP"[u],
                            100 * (x.mean() / y.mean() - 1),
                            lo,
                            hi,
                            lo >= -2 and hi <= 2,
                        ]
                    )
                z = mat(k, 3, 4, 0)
                x = mat(k, 1, 4, 0)
                ww = mat(k, 2, 4, 0)
                for tag, d in [("N", z - x), ("G", ww - x), ("Psi", z - ww)]:
                    pairs.append([l, amp, m, k, j, tag, d.mean() * 100, *interval(boot(d * 100, l))])
    tab = pd.DataFrame(
        tests,
        columns="method id pp lo hi raw input votes practical valid p0 p1 p2 p3 p4 omit0 omit1 omit2 omit3 omit4 panelLo panelHi trackLo trackHi".split(),
    )
    tab["holm"] = holm(tab.input.values)
    tab["passed"] = (tab.holm <= 0.05) & (tab.votes >= 4) & tab.valid
    tab["reason"] = np.select(
        [~tab.valid, tab.holm > 0.05, tab.votes < 4], ["ineligible/degenerate", "Holm", "panels"], "pass"
    )
    assert len(tab) == 20
    return dict(
        tests=tab,
        panels=tab.iloc[:, [0, 1, *range(10, 15), 20, 21]],
        leave_one=tab.iloc[:, [0, 1, *range(15, 20)]],
        eligibility=pd.DataFrame(el, columns="method h mean lo hi eligible".split()),
        direction=pd.DataFrame(direction, columns="method id sign n mean neg zero pos".split()),
        track_signs=pd.DataFrame(tracks, columns="method id track sign pp".split()),
        budget=pd.DataFrame(
            bud, columns="library amp method h arm policy ref comparator pct lo hi within".split()
        ),
        paired=pd.DataFrame(pairs, columns="library amp method arm h metric pp lo hi".split()),
    )


if __name__ == "__main__":
    select()
    lib = {}
    sign = {}
    cost = []
    for role in ["regular", "warm"]:
        sign[role], v = load(role, lib)
        cost.extend(v)
    tables = stats(lib, sign)
    for k, v in tables.items():
        v.to_csv(o / (k + ".csv"), index=False)
