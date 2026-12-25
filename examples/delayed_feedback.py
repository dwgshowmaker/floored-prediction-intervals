"""Replay the four forecasts in Supplement S1.3 using the scalar controller."""

import argparse

import numpy as np

from controllers import oracle


def replay(floor=1.0):
    """Return scores, endpoints and hit indicators for X, W and P."""
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("The floor must be finite and nonnegative.")
    source = np.tile([-0.99, 0.99], 128)
    scores = np.array([0.995, 0.0, 1.1, 1.1])
    prediction = np.zeros_like(scores)
    x = oracle(source, scores, prediction, h=2, q=0, rule="R")[:, :2]
    # W changes the displayed endpoints while preserving X's feedback.
    w = np.column_stack((np.minimum(x[:, 0], -floor), np.maximum(x[:, 1], floor)))
    # P uses its own outcomes when feedback arrives two issues later.
    p = oracle(source, scores, prediction, h=2, q=floor, rule="R")[:, :2]
    bounds = {"X": x, "W": w, "P": p}
    hits = {key: (v[:, 0] <= scores) & (scores <= v[:, 1]) for key, v in bounds.items()}
    return scores, bounds, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor", type=float, default=1.0, help="Minimum radius (default 1)")
    args = parser.parse_args()
    try:
        scores, bounds, hits = replay(args.floor)
    except ValueError as error:
        parser.error(str(error))
    print("Issue   Score  " + "  ".join(f"{k:^22}" for k in bounds))
    for t, z in enumerate(scores):
        row = []
        for key, v in bounds.items():
            lo, hi = v[t]
            outcome = "hit" if hits[key][t] else "miss"
            row.append(f"[{lo:6.3f}, {hi:6.3f}] {outcome:>4}")
        print(f"{t + 1:5d}  {z:6.3f}  " + "  ".join(row))
    print("Hits: " + "   ".join(f"{k}={v.sum()}/{v.size}" for k, v in hits.items()))


if __name__ == "__main__":
    main()
