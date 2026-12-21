"""Frozen paired networks. Keep the original forward path and dtypes."""

import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from .network import model


def config(filename):
    return json.loads(Path(__file__).with_name(filename + ".json").read_text(encoding="utf-8"))


def load_network(path, name, device):
    net = model(name).to(device)
    with np.load(path, allow_pickle=False) as arrays:
        params = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
    for k, v in params.items():
        if v.dtype != torch.float32 or not torch.isfinite(v).all():
            raise ValueError(f"Unexpected tensor {k} in {path.name}")
    net.load_state_dict(params, strict=True)
    return net


@torch.no_grad()
def predict(net, x):
    target = next(net.parameters()).device
    batches = np.array_split(x, math.ceil(len(x) / 256))
    return (
        torch.cat(
            [net(torch.as_tensor(z, device=target, dtype=torch.float32)).cpu() for z in batches]
        )
        .numpy()
        .astype(float)
    )


def stamp(*args):
    h = hashlib.sha256()
    for a in args:
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


class Frozen:
    """An assets directory contains model_weights and simulation_data."""

    def __init__(self, assets, device="cpu"):
        self.device = device
        self.root = Path(assets) / "model_weights"
        self.stats = json.loads((self.root / "normalization.json").read_text(encoding="utf-8"))
        with (self.root / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.pairs = {(r["system"], int(r["panel"]), int(r["seed"])): r for r in rows}
        expected = {
            (s, p, k) for s in ("ks", "two", "rossler") for p in range(5) for k in (173, 641)
        }
        if len(rows) != 30 or set(self.pairs) != expected:
            raise ValueError("Incomplete or duplicate model pairs")

    def info(self, name, p):
        return {"stats": self.stats[f"{name}_{p}"]}

    def infer(self, name, p, x):
        """Return centre, baseline scale, lower and upper radii per lead and site."""
        out = []
        for seed in [173, 641]:
            row = self.pairs[name, p, seed]
            arm = {"mean": "R", "max": "M"}[row["objective"]]

            def one(role, code):
                filename = f"{name}_{p}_{seed}_{code}.npz"
                if row[role] != filename:
                    raise ValueError(f"Inconsistent manifest entry for {filename}")
                return predict(load_network(self.root / filename, name, self.device), x)

            b = one("centre", "B")
            out.append(
                np.concatenate(
                    [
                        b[:, :1],
                        np.logaddexp(0, b[:, 1:]) + 1e-4,
                        np.logaddexp(0, one("radius", arm)) + 1e-4,
                    ],
                    1,
                )
            )
        return (out[0] + out[1]) / 2
