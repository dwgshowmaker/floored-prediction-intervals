"""Compare regenerated vector PDFs with the checksums of the final article plates."""

from pathlib import Path
import argparse
import csv
from scripts.locations import ROOT
from scripts.assets import digest


def compare(folder):
    comparisons = []
    for line in (ROOT / "configs/figure_SHA256SUMS").read_text().splitlines():
        ref, name = line.split("  ", 1)
        pdf = folder / name
        value = digest(pdf) if pdf.is_file() else ""
        comparisons.append([name, ref, value, "PASS" if value == ref else "REVIEW"])
    with (folder / "figure_hashes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["figure", "expected_sha256", "observed_sha256", "status"])
        writer.writerows(comparisons)
    same = sum(r[-1] == "PASS" for r in comparisons)
    print(
        f"Identical to reference PDF: {same}/{len(comparisons)}. Fonts and backend versions can change PDF bytes."
    )
    return same == len(comparisons) == 13


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    raise SystemExit(0 if compare(parser.parse_args().folder) else 1)
