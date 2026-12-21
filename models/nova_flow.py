import ctypes as ct
from pathlib import Path
import subprocess
from functools import lru_cache
import numpy as np
import os


@lru_cache(None)
def build(file):
    source = Path(__file__).with_name(Path(file).name)
    suffix = ".dll" if os.name == "nt" else ".so"
    folder = Path.cwd() / "outputs" / "model_build"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (source.stem + suffix)
    flags = ["-static"] if os.name == "nt" else ["-fPIC"]
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            *flags,
            str(source),
            "-o",
            str(path),
        ],
        check=True,
    )
    f = ct.CDLL(str(path.resolve())).simulate
    f.argtypes = [ct.c_int] * 4 + [ct.c_double] * 2 + [ct.c_void_p] * 2
    f.restype = None
    return f


def integrate(name, g, state, n, param, burn):
    width = {"ks": 64, "rossler": 3, "two": 72}[name]
    if state.shape != (len(state), width) or n <= 0 or burn < 0 or g["sub"] <= 0:
        raise ValueError("Invalid state dimensions or integration length")
    if name == "ks":
        from .nova_fno import spectral

        return spectral(g, state, n, param, burn)
    x = np.ascontiguousarray(state, dtype="d")
    assert x.shape == (len(x), 3 if name == "rossler" else 72)
    result = np.empty((len(x), n, x.shape[-1]))
    build("nova_rk.cpp" if name == "rossler" else "nova_two.cpp")(
        len(x), n, burn, g["sub"], g["dt"], param, x.ctypes.data, result.ctypes.data
    )
    return result


def multiscale(name, g, ids, n):
    from .nova_fno import initial

    return integrate(name, g, initial(name, ids), n, g["base"], g["burn"])
