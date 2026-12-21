"""Rebuild tables and plates in a separate directory. No training, scan or downloads."""

import argparse
from scripts.check_figures import compare
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from scripts.assets import verify
from scripts.locations import DATA, ROOT, OUTPUT
from scripts.scores import build, check


def run(module, *args, env=None):
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True, cwd=ROOT, env=env)


def table32a(out):
    weights = DATA / "model_weights"
    rows = pd.read_csv(weights / "pairs.csv")
    rows.to_csv(out / "S32a.csv", index=False)
    keys = ["system", "panel", "seed"]
    expected = pd.read_csv(ROOT / "configs/training_reference.csv")
    merged = rows.merge(expected, on=keys, validate="one_to_one")
    if len(merged) != 30 or not (merged.objective == merged.published_objective).all():
        raise ValueError("Network identities do not match S32a")
    checks = []
    for r in merged.itertuples():
        if not all((weights / name).is_file() for name in (r.centre, r.radius)):
            raise FileNotFoundError("Missing model pair")
        checks.append(
            check(
                f"Table S32a {r.system}_{r.panel}_{r.seed} {r.objective}", r.expected, r.radius_updates
            )
        )
    pd.DataFrame(checks).to_csv(out / "training_checks.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT / "reproduction")
    p.add_argument("--recompute", action="store_true", help="Rebuild N36–N38 aggregates first")
    p.add_argument("--tables-only", action="store_true")
    p.add_argument("--strict", action="store_true", help="Return nonzero for any display mismatch")
    args = p.parse_args()
    t = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    verify(DATA)
    src = DATA / "aggregated_data"
    if args.recompute:
        src = out / "aggregates"
        env = dict(os.environ, FLOOR_OUTPUT=str(src), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
        for stage in (
            "stats37",
            "supp37",
            "explore37",
            "an36",
            "read36",
            "n38_cost",
            "n38_grid",
            "n38_budget",
            "n38_history",
            "n38_interaction",
            "n38_theory",
            "n38_physics",
            "n38_modes",
        ):
            run("scripts." + stage, env=env)
    build(src, out / "score")
    table32a(out)
    run("scripts.compare_ks", "--input", src, "--assets", DATA, "--out", out / "ks")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_history.py"),
            "--input",
            str(src),
            "--out",
            str(out / "history"),
        ],
        cwd=ROOT,
        check=True,
    )
    run("benchmarks", "--assets", DATA, "--output", out / "benchmark")
    run("benchmarks.interior", "--assets", DATA, "--output", out / "benchmark")
    run("controllers.checks", "--output", out / "controller")
    run("wind.tables", "--input", DATA / "aggregated_data", "--out", out / "wind")
    same = True
    if not args.tables_only:
        run("scripts.n38_v15_draw", "--data", DATA / "figure_data", "--out", out / "figures")
        same = compare(out / "figures")
    checked = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(out.rglob("*checks.csv"))])
    checked.to_csv(out / "checks.csv", index=False)
    print("Display checks", checked.status.value_counts().to_dict(), flush=True)
    print(f"Elapsed {time.perf_counter() - t:.2f} s")
    if not same or (checked.status != "PASS").any():
        print("Differences found. Inspect checks.csv and docs/discrepancies.md.")
        if args.strict:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
