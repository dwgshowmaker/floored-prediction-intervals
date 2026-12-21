"""Verify the asset tree or install a checksum-pinned archive in a new sibling directory."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(name):
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or "\\" in name
        or ":" in name
        or ".." in path.parts
        or str(path) != name
    ):
        raise ValueError("Unsafe file name")
    return path


def verify(root):
    expected = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        clean(name)
        if name in expected:
            raise ValueError("Duplicate digest entry")
        expected[name] = checksum
    members = set()
    for file in root.rglob("*"):
        if file.is_symlink() or file.is_junction():
            raise ValueError("Unexpected link")
        if file.is_file():
            members.add(file.relative_to(root).as_posix())
    if not expected or members != set(expected) | {"SHA256SUMS"}:
        raise ValueError("Unexpected or missing files in asset tree")
    for name, value in expected.items():
        if digest(root / name) != value:
            raise ValueError(f"SHA-256 mismatch for {name}")
    print(f"Verified {len(expected)} files in {root.name}")


def install(source, checksum, root):
    if root.exists():
        raise FileExistsError("Select an empty destination path that does not yet exist")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        tmp = Path(scratch)
        if source.startswith("https://"):
            archive = tmp / "download.zip"
            with urllib.request.urlopen(source, timeout=120) as response, archive.open("xb") as out:
                if not response.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                shutil.copyfileobj(response, out)
        else:
            archive = Path(source)
        if digest(archive) != checksum.lower():
            raise ValueError("Archive digest mismatch")
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                rel = clean(info.filename)
                if rel.parts[0] != "zenodo_assets" or len(rel.parts) < 2:
                    raise ValueError("Unexpected archive layout")
                target = tmp / rel
                if not target.resolve().is_relative_to(tmp.resolve()):
                    raise ValueError("Path leaves scratch directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as f, target.open("xb") as out:
                    shutil.copyfileobj(f, out)
        verify(tmp / "zenodo_assets")
        (tmp / "zenodo_assets").rename(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "zenodo_assets")
    p.add_argument("--source", help="Local ZIP or HTTPS download URL")
    p.add_argument("--sha256", help="Expected archive digest from a trusted release")
    args = p.parse_args()
    if args.source:
        if not args.sha256:
            p.error("--source requires --sha256")
        install(args.source, args.sha256, args.root)
    else:
        verify(args.root)
