"""Extraction, display precision, algebra and frozen-data regression checks."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from scripts.assets import digest, install, verify
from scripts.locations import DATA, ROOT
from scripts.quick import amplitude, headline
from scripts.scores import check


def test_tampering_detected(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"1\n")
    (tmp_path / "SHA256SUMS").write_text(digest(f) + "  a.csv\n")
    verify(tmp_path)
    f.write_bytes(b"2\n")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path)


def test_external_member_rejected(tmp_path):
    f = tmp_path / "bad.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("zenodo_assets/../outside.csv", "1")
    with pytest.raises(ValueError, match="Unsafe"):
        install(str(f), digest(f), tmp_path / "data")
    assert not (tmp_path / "outside.csv").exists()


def test_precision():
    assert check("width", "0.200", "0.2005")["status"] == "PASS"
    assert check("width", "0.200", "0.20050001")["status"] == "FAIL"
    assert check("count", 17, 17.1)["status"] == "FAIL"


@pytest.mark.skipif(not (DATA / "simulation_data").is_dir(), reason="requires companion files")
def test_amplitude():
    cells = amplitude(DATA)
    assert cells.shape == (5, 160, 2, 2, 4, 3)
    assert np.isfinite(cells).all()
    assert (cells[..., 2, 0] >= cells[..., 1, 0]).all()
    assert (cells[..., 3, 0] >= cells[..., 0, 0]).all()
    metrics = headline(cells)
    ref = json.loads((ROOT / "configs/score_reference.json").read_bytes())
    for j, m in enumerate(["AC", "MP"]):
        r = metrics[m]
        assert r["score_P"] < r["score_W"]
        assert r["P"] < r["X"] < r["W"]
        assert r["G"] + r["Psi"] == pytest.approx(r["N"])
        assert check(m, ref["2"][j][0], r["X"])["status"] == "PASS"
        assert check(m, ref["Abstract"][0][j + 2], r["crossover"])["status"] == "PASS"
