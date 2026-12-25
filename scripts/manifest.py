"""Check SHA256SUMS against the tracked source tree in a Git checkout."""

import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS"


def checksums():
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    for name in sorted(files.decode("utf-8").split("\0")):
        if not name or name == MANIFEST.name:
            continue
        with (ROOT / name).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        yield f"{digest}  {name}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true",
        help="Refresh SHA256SUMS from working files after staging new paths.",
    )
    args = parser.parse_args()
    lines = list(checksums())
    expected = "".join(lines).encode("utf-8")
    if args.write:
        MANIFEST.write_bytes(expected)
        print(f"Recorded {len(lines)} source files.")
        return
    actual = MANIFEST.read_bytes()
    if actual != expected:
        changed = set(actual.decode("utf-8").splitlines(keepends=True)) ^ set(lines)
        names = sorted({line.rstrip().split("  ", 1)[-1] for line in changed})
        raise SystemExit("SHA256SUMS mismatch: " + ", ".join(names or ["order or layout"]))
    print(f"Verified {len(lines)} source files.")


if __name__ == "__main__":
    main()
