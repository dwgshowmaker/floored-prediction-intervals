"""One KS trajectory family and fit from the original N36 or N37 stream."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from controllers import casts, ctrl, dyn, metrics
from models import protocol36 as amplitude
from models import protocol37 as duration
from models.inference import Frozen

LEADS = (1, 4, 8, 16)


def predictions(history, params, scores, dl=0):
    ac = [a[..., 0] for a in dyn(history, LEADS, scores, 1)]
    if dl:
        clock = np.maximum(0, np.arange(scores.shape[1]) - dl)
        ac = [x[:, clock] for x in ac]
    mp = casts(history, [h + dl for h in LEADS], scores, params)[1]
    return ac, mp


def window(
    history, scores, predictor, err, left, right, h, q, tau, rho, lag=0, dl=0, reset=0
):
    def update(floor):
        return ctrl(
            history, scores, predictor, h, floor, "R", lag, dl, reset, rho, tau=tau
        )

    X, P = update(0), update(q)
    # N37 D starts with no controller before the reset. Only evaluate valid issues.
    if reset:
        valid = slice(tau, tau + h)
        return metrics(
            X[:, valid],
            P[:, valid],
            q,
            scores[:, valid],
            left[:, valid],
            right[:, valid],
            err[:, valid],
            predictor[:, valid],
        )[..., :3].mean(1)
    # W is the hull of X and O, evaluated without writing its hits back.
    return metrics(X, P, q, scores, left, right, err, predictor)[
        :, tau : tau + h, :, :3
    ].mean(1)


def compare(measured, reference, **identifiers):
    for policy, x, y in zip("OXWP", measured, reference):
        row = dict(**identifiers, policy=policy)
        for label, value, want in zip(("coverage", "width", "distance"), x, y):
            row[label] = value
            row[label + "_frozen"] = want
            row[label + "_absolute_difference"] = abs(value - want)
        row["same_hit_count"] = bool(x[0] == y[0])
        row["interval_score"] = x[1] + 20 * x[2]
        row["frozen_interval_score"] = y[1] + 20 * y[2]
        yield row


def n36(models, root, p, family, hist, pars, cal):
    c = amplitude.c
    block, loc = divmod(family, c["block"])
    path = root / "N36" / f"regular_0_{block * c['block']}_{p}.npz"
    full, noise, signs = amplitude.physical("regular", family, 1, 0)
    with np.load(path, allow_pickle=False) as archive:
        if signs[0] != archive["sign"][loc]:
            raise ValueError("N36 direction does not match the original family.")
        for amp, fields in full.items():
            _, x, e, l, u = amplitude.inputs(models, fields, noise, p, False)
            key = int(2 * amp)
            normal = predictions(hist, pars, x)
            for dl in (0, 8, 16) if key in (0, 3) else (0,):
                ds = normal if dl == 0 else predictions(hist, pars, x, dl)
                for arm in (
                    ("R", "i8", "i16")
                    if dl == 0 and key in (0, 3)
                    else (("R",) if dl == 0 else (f"f{dl}",))
                ):
                    lag = 0 if arm == "R" else int(arm[1:])
                    frozen = archive[f"{key}_{arm}_sums"]
                    for j in (2, 3):
                        h = LEADS[j]
                        for m, predictor in enumerate(("AC", "MP")):
                            result = window(
                                hist[:, j],
                                x[:, :, j],
                                ds[m][j],
                                e[:, :, j],
                                l[:, :, j],
                                u[:, :, j],
                                h,
                                cal[j],
                                48,
                                c["rho"],
                                lag,
                                dl,
                            )
                            expected = frozen[j * 2 + m, loc, 4, :, :3] / h
                            yield from compare(
                                result[0],
                                expected,
                                amplitude=amp,
                                direction=int(signs[0]),
                                arm=arm,
                                lag=lag,
                                score_delay=dl,
                                h=h,
                                predictor=predictor,
                                rho=c["rho"],
                            )


def n37(models, root, p, family, hist, pars, cal):
    c = duration.c
    block, loc = divmod(family, c["block"])
    path = root / "N37" / f"b{block * c['block']:03d}_p{p}.npz"
    raw, noise = duration.physical("n", family, 1)
    scores, err, left, right, _ = duration.inputs(models, raw, noise, p)
    lag = c["tau"] - c["short"]
    with np.load(path, allow_pickle=False) as archive:
        hits, width, dist, gains = [
            archive[k] for k in ("hits", "width", "dist", "gains")
        ]
        for start, settings in [(lag, [(0, 0)]), (0, [(1, 0), (2, lag)])]:
            # Each of the seven branches has a single family in this demonstration.
            x, e, l, u = [a[:, 0, start:] for a in (scores, err, left, right)]
            ds = predictions(hist, pars, x)
            for k, reset in settings:
                for j in (2, 3):
                    h = LEADS[j]
                    for m, predictor in enumerate(("AC", "MP")):
                        for gain_id, rho in enumerate(c["gain_diagnostic"]):
                            primary = rho == c["rho"]
                            if not primary and k == 2:
                                continue
                            pick = list(range(7)) if primary else [0, 3, 4]
                            result = window(
                                hist[:, j],
                                x[pick, :, j],
                                ds[m][j][pick],
                                e[pick, :, j],
                                l[pick, :, j],
                                u[pick, :, j],
                                h,
                                cal[j],
                                c["tau"] - start,
                                rho,
                                reset=reset,
                            )
                            for pos, b in enumerate(pick):
                                if primary:
                                    idx = (b, k, m, j, loc, slice(0, h), slice(0, 4))
                                    expected = np.stack(
                                        [hits[idx] / 64, width[idx], dist[idx]], axis=-1
                                    ).mean(0)
                                else:
                                    expected = gains[gain_id, pos, k, m, j - 2, loc]
                                yield from compare(
                                    result[pos],
                                    expected,
                                    signed_duration=c["branches"][b],
                                    history=c["history"][k],
                                    h=h,
                                    predictor=predictor,
                                    rho=rho,
                                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--study", choices=["N36", "N37"], default="N36")
    cli.add_argument("--panel", type=int, choices=range(5), default=0)
    cli.add_argument("--family", type=int, default=0)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = cli.parse_args()
    if not 0 <= a.family < 160:
        cli.error("Family must be 0 through 159.")
    torch.set_num_threads(2)
    models = Frozen(a.assets, a.device)
    root = a.assets / "simulation_data"
    with np.load(root / "N34" / f"ks{a.panel}.npz", allow_pickle=False) as state:
        hist = state["False"]
        pars = [state[f"False{j}"] for j in range(4)]
    with np.load(
        root / "N30" / f"ks_{a.panel}_cal.npz", allow_pickle=False
    ) as thresholds:
        cal = thresholds["origin"]
    replay = n36 if a.study == "N36" else n37
    frame = pd.DataFrame(replay(models, root, a.panel, a.family, hist, pars, cal))
    frame.insert(0, "family", a.family)
    frame.insert(0, "panel", a.panel)
    frame.insert(0, "device", a.device)
    if not np.isfinite(frame.select_dtypes(include="number")).all().all():
        raise ArithmeticError("Non-finite forecast metrics.")
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / f"{a.study}_panel{a.panel}_family{a.family}_{a.device}.csv"
    frame.to_csv(path, index=False)
    print(
        path.name,
        "exactly matched onset hit counts",
        frame.same_hit_count.sum(),
        "of",
        len(frame),
    )
    for field in ("coverage", "width", "distance"):
        print(
            field,
            "maximum absolute difference",
            frame[field + "_absolute_difference"].max(),
        )


if __name__ == "__main__":
    main()
