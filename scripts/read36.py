"""Descriptive readout only. Counts read in sealed order, no tuning."""

from scripts.an36 import *
from collections import defaultdict


def div(a, b):
    return a / b if b else np.nan


K = "library amp arm method h"


def main():
    lib = {}
    out = defaultdict(list)
    sign = {}
    for role in ["regular", "warm"]:
        sign[role], _ = load(role, lib)
    p, b, w = weights()

    def ci(v):
        return list(interval((((b if role == "regular" else w) @ v.T) * p).sum(1)))

    fields = "L U active reverse clip pL pR iL iR sat rawL rawU missL missR eta kappa gL gR skipL skipR sumB rounding nearZero point eqO nearO pLafter pRafter inverted Dbias project negPL negPR negIL negIR finalNearZero".split()

    def F(key, cols):
        out[key] = pd.DataFrame(out[key], columns=cols.split())

    state = []
    absrows = []
    joint = []
    cond = []
    lines = []
    tr = []
    for (role, amp, k, m, h), d in lib.items():
        base = [role, amp, k, m, h]
        q = np.array(
            [floor(dict(np.load(RUNS / f"N30/ks_{i}_cal.npz")), k, hs.index(h)) for i in range(5)]
        )

        def vec(col, a, s="early", idx=0):
            j = phases.index(s)
            return col["sums"][:, :, j, a, idx] / masks(h)[j].sum()

        def val(*args):
            return vec(d, *args).mean()

        def terms(col):
            O, X, W, P = [vec(col, i) for i in range(4)]
            return np.array([100 * (W - X), 100 * (P - W), 100 * (P - X), 100 * (O - X), 100 * (P - O)])

        effect = terms(d)
        ref = lib[role, 0, k, m, h]
        delta = effect - terms(ref)
        np.testing.assert_allclose(delta[0] + delta[1], delta[2], atol=1e-11)
        for term, v, z in zip(["G", "Psi", "N", "O-X", "P-O"], effect, delta):
            if k != "z0" or "O" not in term:
                out["decomposition"].append(base + [term, v.mean(), *ci(v), z.mean(), *ci(z)])
        row = dict(zip(K.split(), base))
        row.update(
            q=q.mean(),
            X=val(1),
            P=val(3),
            W=val(2),
            O=val(0) if k != "z0" else np.nan,
            G=effect[0].mean(),
            Psi=effect[1].mean(),
            N=effect[2].mean(),
            driftN=delta[2].mean(),
            driftG=delta[0].mean(),
            driftPsi=delta[1].mean(),
        )
        for a, label in enumerate("OXWP"):
            if label == "O" and k == "z0":
                continue
            v = dict(**dict(zip(K.split(), base)), policy=label, q=q.mean())
            for j, stage in enumerate(phases):
                den = masks(h)[j].sum()
                if not den:
                    continue
                C, W, Z, L = d["sums"][:, :, j, a].mean((0, 1)) / den
                for key, y in zip(["C", "W", "IS", "left", "right"], [C, W, W + 20 * Z, L, 1 - C - L]):
                    v[stage + "_" + key] = y
                if a in [1, 3]:
                    bidx = 0 if a == 1 else 1
                    st = d["state"][j, bidx] / (50 * den)
                    if k == "z0":
                        st[24:26] = np.nan
                    state.append(base + [label, stage, *st])
                    if stage == "early":
                        for field in [
                            "reverse",
                            "eqO",
                            "skipL",
                            "skipR",
                            "project",
                            "Dbias",
                            "pL",
                            "iL",
                            "pR",
                            "iR",
                            "active",
                        ]:
                            row[label + field] = st[fields.index(field)]
            for f, z in zip(["worst", "low", "recovery", "fail"], d["post"][:, :, a].mean((0, 1))):
                v[f] = z
            first = d["first"][:, :, a]
            v["entered"] = (first >= 0).mean()
            v["firstMean"] = first[first >= 0].mean() if v["entered"] else np.nan
            absrows.append(v)
            for key in [
                "pre_W",
                "pre_C",
                "last_C",
                "last_W",
                "early_W",
                "early_IS",
                "post_W",
                "all_IS",
                "worst",
                "recovery",
                "fail",
                "entered",
            ]:
                row[label + key] = v[key]
            growth = vec(d, a, "early", 1) - vec(d, a, "last", 1)
            add = growth - vec(ref, a, "early", 1) + vec(ref, a, "last", 1)
            out["growth"].append(
                base
                + [label, growth.mean(), div(growth.mean() * 100, v["last_W"]), add.mean(), *ci(add)]
            )
        row["meanLongestO"] = d["run"][0] / (800 * 64) if k != "z0" else np.nan
        row["maxRunO"] = d["run"][1] if k != "z0" else np.nan
        row["run16"] = d["run"][2] / (800 * 64) if k != "z0" else np.nan
        out["cells"].append(row)
        for stage, tab in zip(phases, d["joint"]):
            z = tab.reshape(4, 2, 2)
            joint.append(base + [stage, *tab])
            if not tab.sum():
                continue
            n0 = tab.sum()
            lost = z[1].sum()
            win = z[2].sum()
            R = z[:, 1].sum()
            E = z[:, :, 1].sum()
            lr = z[1, 1].sum()
            le = z[1, :, 1].sum()
            lre = z[1, 1, 1]
            re = z[:, 1, 1].sum()
            cc = [
                lost / n0,
                win / n0,
                lr / n0,
                le / n0,
                lre / n0,
                (lost - lr) / n0,
                (E - re) / n0,
                div(lr, lost),
                div(lr, R),
                div(le, lost),
                div(le, E),
                div(lre, lost),
                div(lre, re),
            ]
            if k == "z0":
                for idx in [3, 4, 6, 9, 10, 11, 12]:
                    cc[idx] = np.nan
            cond.append(base + [stage, n0, *cc])
        if "paths" in d:
            A, T, U, V, neg = d["paths"].mean((0, 1))
            out["bridge"].append(
                base
                + [
                    A,
                    T,
                    U,
                    V,
                    *[
                        100 * y
                        for y in [
                            T - A,
                            U - A,
                            V - U,
                            V - T,
                            V - T - U + A,
                            (T - A + V - U) / 2,
                            (U - A + V - T) / 2,
                        ]
                    ],
                    *(d["tail"] / 50),
                ]
            )
        if "line" in d:
            for t, v in enumerate(d["line"] / 50, 32):
                lines.append(base + [t, *v])
            for policy, z in zip(["X", "P"], d["quant"] / 50):
                for quant, u0 in zip([5, 50, 95], z):
                    out["quantiles"].append(base + [policy, quant, *u0])
        if k in ["R", "i8", "i16", "f8", "f16"]:
            rule, delay, dl = spec(k)
            for t in range(192):
                v = [t - h - delay, t - h - dl]
                out["clocks"].append(
                    base
                    + [
                        t,
                        *[max(-1, i) for i in v],
                        *[i + h if i >= 0 else -1 for i in v],
                        *[max(0, i + 1) for i in v],
                        h + dl,
                        48 + h + delay,
                        h + delay,
                        max(0, min(48 - h, v[0]) + 1),
                        max(0, min(47, v[0]) - 48 + h),
                    ]
                )
        for p0, Q in enumerate(q):
            out["scale"].append(base + [p0, Q])
        if k == "R" and amp in [0, 1.5] and h == 16 and m == "AC":
            with np.load(r / "regular_0_0_0.npz") as a:
                tag = str(int(2 * amp)) + "_R_"
                xx = a[tag + "trace"][6]
                X, P = a[tag + "queue"][6]
                for t, (v, _, e, l, u) in enumerate(xx):
                    tr.append(
                        [
                            amp,
                            t,
                            e,
                            -q[0] * l,
                            q[0] * u,
                            *[b * (l if b < 0 else u) for b in [X[t, 0], X[t, 1], P[t, 0], P[t, 1]]],
                        ]
                    )
    F("decomposition", K + " term pp lo hi driftPP driftLo driftHi")
    F("growth", K + " policy diff relPct driftDiff lo hi")
    F(
        "bridge",
        K
        + " C00 C10 C01 C11 stable bridge stableGivenBridge bridgeGivenStable interaction avgStable avgBridge Z50 Z90 Z95 Z99",
    )
    F("scale", K + " panel q")
    F(
        "clocks",
        K
        + " t lastBitIssue lastScoreIssue lastBitTarget lastScoreTarget nBits nScores extrapolation firstPost pendingAtEnd stable bridge",
    )
    F("quantiles", K + " policy percentile pL pR iL iR eta kappa sumB")
    out["trajectory"] = pd.DataFrame(tr, columns="amp t error OL OU XL XU PL PU".split())
    out["state"] = pd.DataFrame(state, columns=(K + " policy stage").split() + fields)
    out["absolute"] = pd.DataFrame(absrows)
    out["joint_events"] = pd.DataFrame(
        joint,
        columns=(K + " stage").split()
        + [
            f"{ev}_r{i}e{j}"
            for ev in ["neither", "lost", "won", "both"]
            for i in range(2)
            for j in range(2)
        ],
    )
    out["conditional"] = pd.DataFrame(
        cond,
        columns=(
            K
            + " stage denominator L J LR LE LRE LnotR EnotR RgivenL LgivenR EgivenL LgivenE REgivenL LgivenRE"
        ).split(),
    )
    out["timeline"] = pd.DataFrame(
        lines,
        columns=(K + " t").split()
        + [m + v for m in "OXWP" for v in ["C", "W", "dist"]]
        + [m + v for m in "XP" for v in "rev pL pR iL iR eta kappa skipL skipR sumB eqO Dbias".split()],
    )
    out["exposure"] = exposure()
    z = out["cells"] = pd.DataFrame(out["cells"])
    for key, arms0 in dict(
        amplitude=["R"],
        delay=["R", "i8", "i16", "f8", "f16"],
        floor=["R", "pool", "site", "wide", "narrow", "z0", "z50", "z75"],
        warmup=c["warm"],
        repair=c["rules"],
    ).items():
        out[key] = z[z.arm.isin(arms0)]
    out["placebo"] = out["absolute"].query('amp==0 and arm=="R"')
    keys = ["library", "amp", "method", "h"]
    for i, j in [
        ("M", "R"),
        ("V", "M"),
        ("B", "V"),
        ("D0", "S0"),
        ("L0", "D0"),
        ("L0", "S0"),
        ("BL", "BS"),
        ("i8", "R"),
        ("i16", "R"),
        ("f8", "R"),
        ("f16", "R"),
        ("f8", "i8"),
        ("f16", "i16"),
        ("wide", "R"),
    ]:
        x, y = [z[z.arm == k].drop(columns="arm").set_index(keys) for k in (i, j)]
        a = x - y.loc[x.index]
        a["comparison"] = i + "-" + j
        out["differences"].append(a.reset_index())
    out["differences"] = pd.concat(out["differences"])
    for k, v in out.items():
        v.to_csv(o / (k + ".csv"), index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
