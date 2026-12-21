"""Check the frozen state, calibration order statistics and optional solver paths."""

import argparse
from pathlib import Path
import numpy as np
import torch
from .inference import Frozen, config
from .sampling import raw, streams, windows


def check(assets, dynamics=False, device="cpu"):
    torch.set_num_threads(1)
    frozen = Frozen(assets, device)
    c = config("calibration")
    for name, g in c["systems"].items():
        if dynamics:
            ids, obs = streams(c, name, 8, "cal")
            full = raw(name, g, ids[:1], g["L"] + max(g["H"]))
            if full.dtype != np.float64 or not np.isfinite(full).all():
                raise ValueError(f"Non-finite trajectory in {name}")
        for panel in range(5):
            if dynamics:
                x, y, _ = windows(c, name, (full, obs[:1]), frozen.info(name, panel)["stats"])
            else:
                x = np.zeros((1, g["L"], 3 if name == "rossler" else g["mesh"]), dtype=np.float32)
            z = frozen.infer(name, panel, x)
            shape = (1, 4, 4, g["mesh"])
            if z.shape != shape or not np.isfinite(z).all() or np.any(z[:, 1:] <= 0):
                raise ValueError(f"Invalid ensemble output for {name} panel {panel}")
            file = assets / "simulation_data" / "N30" / f"{name}_{panel}_cal.npz"
            with np.load(file, allow_pickle=False) as q:
                a = q["table"]
                if a.shape != (4, 256 * 4 * g["mesh"]) or np.any(np.diff(a, axis=-1) < 0):
                    raise ValueError(f"Invalid order statistics in {file.name}")
                rank = int(np.ceil(0.9 * 257 * (a.shape[1] // 256))) - 1
                np.testing.assert_array_equal(q["origin"], a[:, rank])
                if not ((q["pool"] <= q["origin"]) & (q["origin"] <= q["site"])).all():
                    raise ValueError(f"Threshold order failed in {file.name}")
                if not all(np.isfinite(q[k]).all() for k in q.files):
                    raise ValueError(f"Non-finite values in {file.name}")
                if dynamics:
                    low = z[:, 0] - z[:, 2] * q["origin"][:, None]
                    high = z[:, 0] + z[:, 3] * q["origin"][:, None]
                    if low.shape != y.shape or not (low < high).all():
                        raise ValueError("Invalid reference interval")
        print(name, "5 panels, 20 networks, 20 reference ranks passed")
    print(
        "Input windows:",
        "one simulated calibration history per system"
        if dynamics
        else "zero-valued smoke fixtures",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--dynamics", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    check(args.assets, args.dynamics, args.device)
