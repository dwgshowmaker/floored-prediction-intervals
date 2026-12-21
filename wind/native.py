"""C++17 wind replay bindings for 256 verified scores and two pressure channels."""

import ctypes as ct
import functools
import os
import subprocess
from pathlib import Path

import numpy as np

from . import scalar

CPP = Path(__file__).resolve().parents[1] / "controllers"


def args(*arrays):
    return [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]


def ptr(arrays):
    return [a.ctypes.data for a in arrays]


@functools.cache
def library():
    source = (CPP / "dynamic34.cpp").read_text(encoding="utf-8")
    # The original rolling kernel has room for 768 issues beyond calibration.
    # Increase scratch space exactly as in the two-sided pressure analysis.
    if source.count("y[1024]") != 1:
        raise RuntimeError("Unexpected scratch buffer in dynamic34.cpp")
    expanded = scalar.B / "wind.cpp"
    expanded.write_text(source.replace("y[1024]", "y[8192]"), encoding="utf-8")
    dest = expanded.with_suffix(".dll" if os.name == "nt" else ".so")
    flags = ["-static"] if os.name == "nt" else ["-fPIC"]
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-fopenmp",
        "-shared",
        *flags,
    ]
    subprocess.run(
        [*cmd, str(expanded), str(CPP / "n36.cpp"), "-o", str(dest)], check=True
    )
    lib = ct.CDLL(str(dest.resolve()))
    lib.dyn.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 4
    lib.dyn.restype = None
    lib.ctl.argtypes = [ct.c_int] * 10 + [ct.c_double] * 2 + [ct.c_void_p] * 5
    lib.ctl.restype = None
    return lib


def engine():
    return library().dyn


def ctrl(hist, x, D, h, q, rule, rho):
    N, T, J = x.shape
    if (
        D.shape != x.shape
        or hist.shape != (256, J)
        or h not in scalar.HS
        or rule not in ("R", "B")
    ):
        raise ValueError("Unexpected pressure controller arguments")
    out = np.zeros((*x.shape, 24))
    buf = args(hist, x, D, out, out)
    # No extra delay, intervention, reset or reference-path substitution.
    library().ctl(N, T, h, 0, 0, 0, "RMVB".index(rule), -1, 48, J, rho, q, *ptr(buf))
    return out
