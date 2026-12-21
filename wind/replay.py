"""Recompute Table S13 and, with a C++17/OpenMP compiler, Table S31."""

import argparse
from pathlib import Path

from scripts.fetch_wind import DATASET, DEFAULT_ROOT, verify

from . import compare, scalar, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Parent directory for wt_changepoints_v1",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/wind"),
        help="New or empty output directory",
    )
    parser.add_argument(
        "--scalar-only",
        action="store_true",
        help="Compute Table S13 only, without native compilation",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any displayed value is outside tolerance",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so numerical assertions are enabled")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory to preserve previous results")
    records = args.root / DATASET
    verify(records)
    scalar.configure(records, args.out)
    scalar.screen()
    scalar.dev()
    scalar.evaluate()
    table13 = summary.run()
    print("S13", table13.to_string(index=False), sep="\n", flush=True)
    table31 = None
    if not args.scalar_only:
        from . import two_tail

        table31 = two_tail.run()
        print("S31", table31.to_string(index=False), sep="\n", flush=True)

    if compare.report(table13, table31) and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
