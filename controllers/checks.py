"""Independent numerical checks for the stored R comparison and local rules."""

import argparse
import ast
import inspect
from pathlib import Path
import numpy as np
import pandas as pd
from . import oracle
from .__main__ import parity, s22, write_csv


def checks(fixtures, reference, table):
    results = []

    def check(key, expected, actual, tol=0):
        diff = abs(float(actual) - expected)
        results.append(
            dict(
                item=key,
                expected=expected,
                reproduced=actual,
                absolute_difference=diff,
                relative_difference=diff / abs(expected)
                if expected
                else (0 if diff == 0 else np.nan),
                tolerance=tol,
                status="PASS" if diff <= tol else "FAIL",
            )
        )

    # Test the source ranks and the gain directly on a monotone score sequence.
    history = np.arange(256) - 127.5
    z = np.zeros(80)
    d = np.full_like(z, 0.025)
    result = oracle(history, z, d, 1, 0, "R")
    check(
        "Table S22a/lower source rank", 13, 1 + np.searchsorted(history, -result[0, 5])
    )
    check(
        "Table S22a/upper source rank", 244, 1 + np.searchsorted(history, result[0, 6])
    )
    check(
        "Table S22a/local gain coefficient",
        0.4,
        result[0, 14] / np.max(np.abs(history)),
    )
    crossed = result[:, 3].astype(bool)
    if not crossed.any():
        raise AssertionError("The crossing probe never crossed.")
    check(
        "Table S22a/R maximum crossed endpoint deviation from forecast",
        0,
        np.max(np.abs(result[crossed, :2] - d[crossed, None])),
    )
    # The source code is authoritative for the angle clipping limits.
    tree = ast.parse(inspect.getsource(oracle))
    (clip,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "clip"
    ]
    for name, want, node in zip(("lower", "upper"), (-1.56, 1.56), clip.args):
        check(f"Table S22a/{name} clipping angle", want, ast.literal_eval(node))
    data = np.genfromtxt(fixtures, delimiter=",", skip_header=1)
    base = pd.read_csv(reference)
    # The reference output is decimal text. Allow last-digit error at 15 significant figures.
    for method in ("AC", "MP"):
        eta = base.query("case==0 and method==@method and h==1 and t==256").eta.item()
        check(
            f"Table S22a/{method} rolling gain coefficient",
            0.1,
            eta / np.ptp(data[:256, 2]),
            1e-15,
        )
    target = pd.read_csv(Path(__file__).with_name("s22b_expected.csv"))
    keyed = {(row["method"], str(row["lead"])): row for row in table}
    for m, h, k, value in target.itertuples(index=False, name=None):
        check(f"Table S22b/{m}/{h}/{k}", value, keyed[m, h][k])
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    src = Path(__file__).resolve().parents[1] / "examples"
    fixtures = src / "fixtures.csv"
    reference = src / "r_original.csv"
    rows, targets = parity(fixtures)
    write_csv(args.output / "controller_parity.csv", rows)
    if not all(r["status"] == "PASS" for r in rows):
        raise SystemExit("Controller parity failed.")
    table = s22(targets, reference)
    write_csv(args.output / "controller_S22b.csv", table)
    results = checks(fixtures, reference, table)
    write_csv(args.output / "controller_checks.csv", results)
    print("Parity issues", sum(r["issues"] for r in rows), "checks", len(results))
    if any(r["status"] != "PASS" for r in results):
        raise SystemExit("Reference comparison failed.")


if __name__ == "__main__":
    main()
