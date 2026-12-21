"""Export Tables S13 and S31 from pressure summaries without network or native code."""

import argparse
from pathlib import Path

from scripts.compare_ks import frame

from . import compare, scalar, summary, two_tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Parent directory of wind aggregates"
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/wind_tables"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if a numerical check fails",
    )
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory to preserve previous results")
    args.out.mkdir(parents=True, exist_ok=True)
    scalar.R = args.out
    raw = args.input / "wind"
    a = frame(raw / "summary.csv")
    b = frame(raw / "wp6_windtunnel_twosided.csv")
    t13 = summary.export(a)
    t31 = two_tail.export(b[b.h == "equal"])
    if compare.report(t13, t31, tables_only=True) and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
