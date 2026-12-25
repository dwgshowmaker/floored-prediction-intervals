"""Generate one fixed-parameter Kuramoto–Sivashinsky trajectory on the CPU."""

import json
from pathlib import Path

import numpy as np

from models.sampling import raw, streams


def trajectory():
    path = Path(__file__).resolve().parents[1] / "models" / "calibration.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    ids, _ = streams(cfg, "ks", 0, "eval")
    field = raw("ks", cfg["systems"]["ks"], ids[:1], 32)[0]
    return int(ids[0]), field


def main():
    seed, field = trajectory()
    if not np.isfinite(field).all():
        raise ValueError("The solver produced a non-finite value.")
    print(f"KS seed {seed} | {field.shape[0]} samples x {field.shape[1]} sites")
    print(f"Field range [{field.min():.6f}, {field.max():.6f}]")


if __name__ == "__main__":
    main()
