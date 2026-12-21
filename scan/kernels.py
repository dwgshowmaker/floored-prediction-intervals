"""FP64 AC predictor and signed-tail replay. The scalar path uses the same rolling equations."""

from pathlib import Path
import ctypes as ct
import functools
import os
import subprocess
import numpy as np

gains = [0.015, 0.03, 0.05, 0.1, 0.2, 0.4]
metrics = "O X W P wO wX wW wP dO dX dW dP recentX recentP preO preX preW preP allpreX allpreW allpreP".split()
detail = "contained raw effective sufficient crossingX crossingP Wonly Ponly excW excP nonnestW nonnestP weighted weightedEff corrected prop rectified width loss rawFail exception".split()


def args(*a):
    return [np.ascontiguousarray(v, dtype="d") for v in a]


def ptr(a):
    return [v.ctypes.data for v in a]


def has_avx512():
    # The locked NumPy build reports the instruction set enabled by the host OS.
    features = getattr(np._core._multiarray_umath, "__cpu_features__", {})
    return bool(features.get("AVX512F", False))


@functools.cache
def dll():
    here = Path(__file__).resolve().parent
    directory = Path.cwd() / "outputs" / "scan_build"
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / ("scan_" + str(os.getpid()) + (".dll" if os.name == "nt" else ".so"))
    flags = ["-static"] if os.name == "nt" else ["-fPIC"]
    files = [here / "n38_pi.cpp", here.parent / "controllers" / "dynamic34.cpp"]
    if has_avx512():
        files.append(here / "n38_forecast.cpp")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-march=native",
            "-ffp-contract=off",
            "-shared",
            *flags,
            *map(str, files),
            "-o",
            str(out),
        ],
        check=True,
    )
    lib = ct.CDLL(str(out.resolve()))
    if has_avx512():
        lib.ac.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 3
        lib.ac.restype = ct.c_int
    lib.dyn.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 4
    lib.dyn.restype = None
    lib.simulate.argtypes = [ct.c_int] * 7 + [ct.c_double] + [ct.c_void_p] * 11
    lib.simulate.restype = ct.c_double
    return lib


def validate(hist, x):
    if x.ndim != 4 or x.shape[-2:] != (4, 64) or hist.shape != (256, 4, 64):
        raise ValueError("Expected KS history and four forecast leads")
    if not (1 <= len(x) <= 16 and 32 <= x.shape[1] <= 528):
        raise ValueError("Invalid block or history length")


def ac(hist, x, force_scalar=False):
    if len(x) not in (1, 3, 7):
        raise ValueError("Unexpected number of branches")
    validate(hist, x[0])
    if force_scalar or not has_avx512():
        return np.stack([scalar(hist, v, [1, 4, 8, 16]) for v in x])
    B, N, T, _, J = x.shape
    assert J % 8 == 0 and T <= 528 and T >= 32 and hist.shape == (256, 4, J)
    a = args(hist, x, np.empty((B, 4, N, T, J)))
    err = dll().ac(B, N, T, J, *ptr(a))
    if err:
        raise ArithmeticError(f"AC normal equations failed {err} checks")
    z = a[2]
    z[1:, :, :, :-15] = z[0, :, :, :-15]
    return z


def scalar(hist, x, hs):
    validate(hist, x)
    if list(hs) != [1, 4, 8, 16]:
        raise ValueError("Unexpected lead set")
    N, T, _, J = x.shape
    out = np.empty((4, N, T, J))
    a = args(hist, x, out, np.empty((N, T, J, 5)))
    for j, h in enumerate(hs):
        dll().dyn(N, T, J, h, j, 1, *ptr(a))
        out[j] = a[-1][..., 0]
    return out


def replay(params, inp, ac, H, rho=0.4, rule="R", fine=False, site=False):
    x, e, l, u = inp
    B, N, T = x.shape[:3]
    if rule not in ("R", "B") or not 16 <= H <= 512 or T < H + 16 or B not in (1, 3, 7):
        raise ValueError("Unsupported replay settings")
    validate(params[0], x[0])
    if not (
        e.shape == l.shape == u.shape == (B, N, T, 2, 64)
        and ac.shape == (B, 2, N, H + 16, 64)
        and params[1].shape == (4, 64, 2)
        and np.shape(params[2]) == (4,)
    ):
        raise ValueError("Incompatible replay inputs")
    assert ac.shape == (B, 2, N, H + 16, 64) and H >= 16 and T >= H + 16 and H <= 512
    assert all(a.dtype == np.float64 and a.flags.c_contiguous for a in inp)
    assert params[0].shape == (256, 4, 64) and params[1].shape == (4, 64, 2) and len(params[2]) == 4
    shape = (B, 2, 2, N)
    z = np.zeros((*shape, len(metrics)))
    f = np.zeros((*shape, 2, len(detail)) if fine else (1,))
    a = np.zeros((*shape, 16, 64, 4, 2) if site else (1,))
    buf = args(*params, *inp, ac, z, f, a)
    err = dll().simulate(B, N, T, H, rule == "B", int(fine), int(site), rho, *ptr(buf))
    if not err < 1e-9:
        raise ArithmeticError(f"Replay identity failed: {err}")
    for j, h in enumerate([8, 16]):
        z[:, :, j, :, :12] /= 64 * h
        z[:, :, j, :, 12:18] /= 64 * min(h, H - h + 1)
        z[:, :, j, :, 18:] /= 64 * (H - h + 1)
        if fine:
            f[1:, :, j, :, 0] = f[0, :, j, :, 0]
            f[:, :, j, :, 0] /= 64 * H
            f[:, :, j, :, 1] /= 64 * h
    assert np.isfinite(z).all()
    return z, f, a, err
