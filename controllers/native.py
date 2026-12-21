"""Validated ctypes bindings to the original C++17 kernels."""

import ctypes
import functools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


@functools.cache
def _library():
    """Compile from source once per process and avoid loading stale binaries."""
    gcc = shutil.which("g++")
    if gcc is None:
        raise RuntimeError(
            "g++ with OpenMP is required for ctrl and dyn. See docs/controller.md."
        )
    here = Path(__file__).resolve().parent
    windows = os.name == "nt"
    import atexit

    directory = tempfile.TemporaryDirectory(prefix="controllers-")
    build = directory.name
    try:
        lib = Path(build) / ("core.dll" if windows else "core.so")
        flags = ["-static"] if windows else ["-fPIC"]
        subprocess.run(
            [
                gcc,
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-shared",
                *flags,
                str(here / "n36.cpp"),
                str(here / "dynamic34.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
            cwd=build,
        )
        core = ctypes.CDLL(str(lib.resolve()))
    except BaseException:
        directory.cleanup()
        raise
    atexit.register(directory.cleanup)
    if windows:
        # Unload the DLL before the preceding directory cleanup runs.
        import _ctypes

        atexit.register(_ctypes.FreeLibrary, core._handle)
    for fn, ni, nd, nptr in [
        (core.ctl, 10, 2, 5),
        (core.dyn, 6, 0, 4),
        (core.reduce36, 3, 1, 11),
    ]:
        fn.argtypes = (
            [ctypes.c_int] * ni + [ctypes.c_double] * nd + [ctypes.c_void_p] * nptr
        )
        fn.restype = None
    core.reduce36.restype = ctypes.c_int
    return core


def _ints(*fields):
    if not all(
        isinstance(v, (int, np.integer)) and abs(int(v)) < 2**30 for v in fields
    ):
        raise ValueError("Expected bounded integer indices.")


def _buffer(values, shape):
    data = np.require(values, dtype=np.float64, requirements=["C", "A"])
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite float64 data of shape {shape}.")
    return data


def ctrl(
    hist, x, D, h, q, rule="R", lag=0, dl=0, reset=0, rho=0.4, path=-1, ref=None, tau=48
):
    """Return (family, issue, site, 24) controller states for a single lead."""
    N, T, J = np.shape(x)
    _ints(h, lag, dl, reset, path, tau)
    if min(N, T, J, h) < 1 or 24 * N * T * J >= 2**31 or J * 256 >= 2**31:
        raise ValueError("Invalid dimensions or native index overflow.")
    if not (0 <= dl <= lag and 0 <= reset < T and path in range(-1, 5)):
        raise ValueError("Invalid timing or feedback path.")
    if rule not in tuple("RMVB") or not np.isfinite([q, rho]).all() or q < 0 or rho < 0:
        raise ValueError("Invalid rule, floor or gain.")
    if path >= 0 and ref is None:
        raise ValueError("Supply a baseline state tensor for a replay.")
    shape = (N, T, J)
    v = np.zeros((*shape, 24))
    args = [
        _buffer(hist, (256, J)),
        _buffer(x, shape),
        _buffer(D, shape),
        v if ref is None else _buffer(ref, v.shape),
        v,
    ]
    _library().ctl(
        N,
        T,
        h,
        lag,
        dl,
        reset,
        "RMVB".index(rule),
        path,
        tau,
        J,
        rho,
        q,
        *[k.ctypes.data for k in args],
    )
    return v


def dyn(src, hs, x, step=1):
    """Rolling AC predictor with four ordered leads and at most 768 issues."""
    N, T, L, J = np.shape(x)
    _ints(*hs, step)
    if L != 4 or len(hs) != 4 or tuple(hs) != tuple(sorted(set(hs))):
        raise ValueError(
            "The native predictor requires four strictly increasing leads."
        )
    if (
        min(N, T, J, step, *hs) < 1
        or T > 768
        or max(hs) > 54
        or 5 * N * T * J >= 2**31
        or J * 1024 >= 2**31
    ):
        raise ValueError("AC kernel size or step out of bounds.")
    src = _buffer(src, (256, 4, J))
    x = _buffer(x, (N, T, 4, J))
    pred = np.empty((4, N, T, J))
    res = []
    for j, h in enumerate(hs):
        a = [src, x, pred, np.empty((N, T, J, 5))]
        _library().dyn(N, T, J, h, j, step, *[v.ctypes.data for v in a])
        pred[j] = a[-1][..., 0]
        res.append(a[-1])
    return res


def metrics(X, P, q, z, l, u, e, D):
    """Return issue-level coverage, width, outside distance and lower-tail miss rate.

    The final two axes are policy (O, X, W, P) and metric, respectively.
    Signed errors e and both positive radii share the input field's physical units.
    """
    N, T, J = shape = np.shape(z)
    if min(N, T, J) < 1 or 72 * N * T * J >= 2**31 or not np.isfinite(q) or q < 0:
        raise ValueError("Invalid reduction dimensions or floor.")
    args = [_buffer(v, (*shape, 24)) for v in (X, P)]
    args.extend(_buffer(v, shape) for v in (z, l, u, e, D))
    if min(args[3].min(), args[4].min()) <= 0:
        raise ValueError("Both asymmetric radii must be positive.")
    met = np.zeros((N, T, 4, 4))
    args += [met, np.zeros((N, T, 2, 36)), np.zeros((N, T, 16)), np.zeros((N, J))]
    errors = _library().reduce36(N, T, J, q, *[a.ctypes.data for a in args])
    if errors:
        raise ArithmeticError(
            f"Failed {errors} internal containment or consistency checks."
        )
    met /= J
    return met
