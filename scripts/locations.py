"""Portable inputs and separate, replaceable output trees."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIRS = ("study_assets", "zenodo_assets")  # The second name supports older local copies.


def data_root(parent):
    """Prefer a configured path, then a sibling study directory."""
    override = os.environ.get("FLOOR_DATA")
    if override:
        return Path(override).expanduser().resolve()
    for name in ASSET_DIRS:
        if (parent / name).is_dir():
            return parent / name
    return parent / ASSET_DIRS[0]


DATA = data_root(ROOT.parent)
RUNS = DATA / "simulation_data"
OUTPUT = Path(os.environ.get("FLOOR_OUTPUT") or ROOT / "outputs").resolve()


def folder(stage):
    path = OUTPUT / stage
    path.mkdir(parents=True, exist_ok=True)
    return path
