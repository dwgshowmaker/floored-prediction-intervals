"""Portable inputs and separate, replaceable output trees."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FLOOR_DATA") or ROOT.parent / "zenodo_assets").resolve()
RUNS = DATA / "simulation_data"
OUTPUT = Path(os.environ.get("FLOOR_OUTPUT") or ROOT / "outputs").resolve()


def folder(stage):
    path = OUTPUT / stage
    path.mkdir(parents=True, exist_ok=True)
    return path
