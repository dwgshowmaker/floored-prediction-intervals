"""One-family smoke or the full history-length experiment, with frozen networks."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from models.inference import Frozen
from .inputs import rng, Hs, windows, infer, gen, archived, initial
from .kernels import ac, scalar, replay, has_avx512


def settings(ii):
    return [48, 192] + [h for h in (Hs if ii == 0 else sum(windows, [])) if h not in [48, 192]]


def suffix(f, h, n=3):
    v = f[:, :, : h + 1]
    return np.stack([np.concatenate([v, k], 2) for k in np.split(f[:, :, h + 1 :], n, 2)])


def block(frozen, start, count, branches, panel, fields=None):
    if fields is None:
        fields = gen(rng(), start, count, 512, branches)
    x, e, l, u = infer(frozen, *fields, panel, 512)
    return [np.ascontiguousarray(x), *[np.ascontiguousarray(v[:, :, :, 2:]) for v in (e, l, u)]]


def smoke(frozen, assets):
    """Use the stationary branch of family zero. No history sweep."""
    hist, pars, q = archived(assets)
    params = hist[0, 0], pars[0, 0], q[0]
    z = block(frozen, 0, 1, [0], 0)
    H = 48
    x = z[0][:, :, -H - 16 :]
    d = ac(params[0], x)
    if has_avx512():
        reference = scalar(params[0], x[0], [1, 4, 8, 16])
        np.testing.assert_array_equal(reference, d[0])
        print("Scalar and AVX-512 predictions match exactly")
    else:
        print("Scalar forecast path only")
    y, _, _, err = replay(params, z, d[:, 2:].copy(), H, rule="R", fine=True, site=True)
    if (
        not np.isfinite(y).all()
        or not (y[..., 2] >= y[..., 1]).all()
        or not (y[..., 3] >= y[..., 0]).all()
    ):
        raise ArithmeticError("Replay failed coverage checks")
    print("Stationary branch, fit 0, family 0, H=48. Internal identity residual", err)
    print("Coverage fractions for O, X, W, P by method and lead")
    print(y[0, :, :, 0, :4])
    with np.load(assets / "simulation_data/N38/scan_0_0_0.npz", allow_pickle=False) as f:
        original = f["R48"][0, :, :, 0, :]
    print(
        "Maximum absolute coverage difference from the frozen run",
        float(np.max(abs(y[0, :, :, 0, :4] - original[:, :, :4]))),
    )
    print(
        "Maximum absolute difference across all 21 stored metrics",
        float(np.max(abs(y[0, :, :, 0, :] - original))),
    )


def full(frozen, assets, out, calibration):
    out.mkdir(parents=True, exist_ok=False)
    if calibration is not None:
        hist, pars, q = initial(frozen, calibration, out / "ini.npz")
    else:
        hist, pars, q = archived(assets)
    start = perf_counter()
    arms = [0, -8, 8]
    for i in range(0, 160, 16):
        fields = gen(rng(), i, 16, 512, arms)
        for p in range(5):
            z = block(frozen, i, 16, arms, p, fields)
            for ii in range(9):
                rec = {}
                for h in settings(ii):
                    # Original AC stream packing, kept in memory for one history at a time.
                    d = ac(hist[p, ii], z[0][:, :, -h - 16 :])[:, 2:]
                    d = suffix(np.concatenate([d[0, :, :, : h + 1], *d[:, :, :, -15:]], axis=2), h)
                    for rule in ["R", "B"] if not ii and h in (48, 192, 256, 512) else ["R"]:
                        y = replay((hist[p, ii], pars[p, ii], q[p]), z, d, h, rule=rule)[0]
                        assert (y[..., 2] >= y[..., 1]).all() and (y[..., 3] >= y[..., 0]).all()
                        rec[rule + str(h)] = y
                np.savez_compressed(out / f"scan_{ii}_{i}_{p}.npz", **rec)
                print(i, p, ii, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "full"])
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, help="New directory for full runs")
    p.add_argument(
        "--calibration",
        type=Path,
        help="Rebuild initial states using the specified calibration directory",
    )
    a = p.parse_args()
    frozen = Frozen(a.assets, a.device)
    if a.mode == "smoke":
        if a.output or a.calibration:
            p.error("Smoke mode uses archived initial states and writes no scientific outputs")
        torch.set_num_threads(1)
        smoke(frozen, a.assets)
    else:
        if not a.output:
            p.error("Full runs require a new --output directory")
        full(frozen, a.assets, a.output, a.calibration)
