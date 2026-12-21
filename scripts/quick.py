"""Recompute headline statistics from original N36 family blocks."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from scripts.assets import verify
from scripts.locations import DATA, ROOT, OUTPUT
from scripts.scores import check


def amplitude(root):
    cells = np.empty((5, 160, 2, 2, 4, 3), dtype=np.float64)
    for fit in range(5):
        for first in range(0, 160, 16):
            f = root / "simulation_data" / "N36" / f"regular_0_{first}_{fit}.npz"
            with np.load(f, allow_pickle=False) as z:
                # Lead-major ordering, then AC and MP. Stage 4 is the first h issues.
                a = z["3_R_sums"][4:8, :, 4, :, :3].reshape(2, 2, 16, 4, 3)
                cells[fit, first : first + 16] = (
                    a.transpose(2, 1, 0, 3, 4) / np.array([8, 16])[None, None, :, None, None]
                )
    return cells


def headline(cells):
    c, w, d = np.moveaxis(cells.mean(axis=(0, 1, 3)), -1, 0)
    out = {}
    for j, m in enumerate(("AC", "MP")):
        o, x, shadow, p = c[j]
        if not (shadow >= max(o, x) and p >= o and d[j, 3] > d[j, 2]):
            raise ValueError("Invalid nesting or crossover")
        out[m] = dict(
            X=100 * x,
            W=100 * shadow,
            P=100 * p,
            G=100 * (shadow - x),
            Psi=100 * (p - shadow),
            N=100 * (p - x),
            RecW=100 * (shadow - o) / (1 - o),
            RecP=100 * (p - o) / (1 - o),
            crossover=(w[j, 2] - w[j, 3]) / (d[j, 3] - d[j, 2]),
            standard=2 / 0.1,
            score_W=w[j, 2] + 20 * d[j, 2],
            score_P=w[j, 3] + 20 * d[j, 3],
        )
    return out


def main():
    t = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-native", action="store_true")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    dest = OUTPUT / "quick"
    dest.mkdir(exist_ok=True, parents=True)
    print(sys.version.split()[0], np.__version__, pd.__version__, matplotlib.__version__, flush=True)
    verify(DATA)
    results = headline(amplitude(DATA))
    ref = json.loads((ROOT / "configs/score_reference.json").read_bytes())
    expected = ref["Abstract"][0]
    rows = []
    for j, (method, metrics) in enumerate(results.items()):
        for k, v in zip(("X", "W", "P", "G", "Psi", "N"), ref["2"][j], strict=False):
            rows.append(check(f"{method} {k}", v, metrics[k]))
        rows.append(check(method + " crossover", expected[2 + j], metrics["crossover"]))
        rows.append(check(method + " standard", expected[4], metrics["standard"]))
        if metrics["score_P"] >= metrics["score_W"]:
            raise ValueError("Standard-score ordering failed")
    for k, v in zip(("RecW", "RecP"), expected[:2], strict=True):
        rows.append(check("Abstract AC " + k, v, results["AC"][k]))
    df = pd.DataFrame(rows)
    df.to_csv(dest / "numerical_checks.csv", index=False)
    print(pd.DataFrame(results).T.to_string(), flush=True)
    if not (df.status == "PASS").all():
        raise SystemExit("Headline checks failed")
    if not args.no_native and shutil.which("g++"):
        subprocess.run(
            [sys.executable, "-m", "controllers.checks", "--output", str(dest)], check=True, cwd=ROOT
        )
    else:
        print("SKIP native parity (compiler disabled or missing)")
    if not args.no_figure:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.n38_v15_draw",
                "1",
                "--data",
                str(DATA / "figure_data"),
                "--out",
                str(dest / "figures"),
            ],
            check=True,
            cwd=ROOT,
        )
    print("Quick checks passed in %.2f s" % (time.perf_counter() - t))


if __name__ == "__main__":
    main()
