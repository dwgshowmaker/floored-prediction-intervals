"""Fetch the official Causal Chamber wind records and verify the pinned archive."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "data" / "external"
DATASET = "wt_changepoints_v1"
URL = f"https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/{DATASET}.zip"
SIZE = 739333
MD5 = "7e9f26d192674f2aaa6481f4415007eb"  # Upstream checksum
SHA256 = "a247ecd867aadb99f524f4cfcb22ded28e550b069ffd10f4df477c036e8a3979"


def verify(folder: Path):
    """Check every CSV against a digest computed from the verified v1.0 ZIP."""
    with (REPO / "wind" / "records.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    if [r["file"] for r in records] != [f"load_in_seed_{i}.csv" for i in range(10)]:
        raise ValueError("Unexpected record manifest")
    for record in records:
        path = folder / record["file"]
        if (
            path.stat().st_size != int(record["bytes"])
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"CSV differs from the official release: {path}")


def install(root: Path, archive: Path | None = None):
    if archive is None:
        with urlopen(URL, timeout=45) as response:
            raw = response.read(SIZE + 1)
    else:
        with archive.open("rb") as f:
            raw = f.read(SIZE + 1)
    if (
        len(raw) != SIZE
        or hashlib.sha256(raw).hexdigest() != SHA256
        or hashlib.md5(raw, usedforsecurity=False).hexdigest() != MD5
    ):
        raise ValueError("Archive size or checksum mismatch. Confirm the official v1.0 release.")
    root.mkdir(parents=True, exist_ok=True)
    # Stage only the ten named records. No archive paths are used as destinations.
    with TemporaryDirectory(dir=root) as scratch, ZipFile(io.BytesIO(raw)) as z:
        stage = Path(scratch) / DATASET
        stage.mkdir()
        for i in range(10):
            name = f"load_in_seed_{i}.csv"
            (stage / name).write_bytes(z.read(f"{DATASET}/{name}"))
        verify(stage)
        target = root / DATASET
        if target.exists():
            verify(target)
        else:
            stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Parent directory for wt_changepoints_v1",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--archive",
        type=Path,
        help="Verify and install a local official ZIP without network access",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="Verify installed CSVs without downloading anything",
    )
    args = parser.parse_args()
    if not args.check:
        install(args.root, args.archive)
    verify(args.root / DATASET)
    print(f"Verified all 10 Causal Chamber v1.0 records in {args.root / DATASET}")


if __name__ == "__main__":
    main()
