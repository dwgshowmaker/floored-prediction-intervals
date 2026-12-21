"""Generate standardized KS errors for one original N36 or N37 block."""

from pathlib import Path
import argparse
import numpy as np
from . import protocol36, protocol37
from .inference import Frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--role", choices=("dev", "regular", "warm", "n"), required=True)
    p.add_argument("--start", type=int, required=True, help="Zero-based block start")
    p.add_argument("--panel", type=int, choices=range(5), required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory for one block")
    a = p.parse_args()
    v = protocol37 if a.role == "n" else protocol36
    total = v.c["n"] if a.role == "n" else v.c["n"][a.role]
    count = v.c["block"]
    if a.start not in range(0, total, count):
        p.error("Use a valid start in increments of 16")
    frozen = Frozen(a.assets, a.device)
    a.output.mkdir(parents=True, exist_ok=False)
    if a.role == "n":
        data, noise = v.physical(a.role, a.start, count)
        x, e, l, u, digest = v.inputs(frozen, data, noise, a.panel)
        np.savez_compressed(a.output / "branches.npz", ramps=v.arms, x=x, e=e, lower=l, upper=u)
        print("Forecast and target SHA-256", digest)
    else:
        offset = 0 if a.role == "regular" else 144
        full, noise, sign = v.physical(a.role, a.start, count, offset)
        for amplitude, data in full.items():
            z, x, e, l, u = v.inputs(frozen, data, noise, a.panel, a.role == "dev")
            np.savez_compressed(
                a.output / f"amp_{amplitude}.npz", sign=sign, x=x, e=e, lower=l, upper=u
            )
    print("Stored one block of standardized errors and radii in", a.output)


if __name__ == "__main__":
    main()
