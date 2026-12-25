"""Extraction, display precision, algebra and frozen-data regression checks."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from scripts.assets import digest, install, verify
from scripts.locations import DATA, ROOT, data_root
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
        z.writestr("study_assets/../outside.csv", "1")
    with pytest.raises(ValueError, match="Unsafe"):
        install(str(f), digest(f), tmp_path / "data")
    assert not (tmp_path / "outside.csv").exists()


def test_data_path_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("FLOOR_DATA", raising=False)
    standard = tmp_path / "study_assets"
    old = tmp_path / "zenodo_assets"
    assert data_root(tmp_path) == standard
    old.mkdir()
    assert data_root(tmp_path) == old
    standard.mkdir()
    assert data_root(tmp_path) == standard
    monkeypatch.setenv("FLOOR_DATA", str(tmp_path / "custom"))
    assert data_root(tmp_path) == (tmp_path / "custom").resolve()


@pytest.mark.parametrize("name", ["study_assets", "zenodo_assets"])
def test_data_install(tmp_path, name):
    data = tmp_path / "value.txt"
    data.write_bytes(b"42")
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(data, f"{name}/value.txt")
        z.writestr(f"{name}/SHA256SUMS", digest(data) + "  value.txt\n")
    target = tmp_path / "installed"
    install(str(archive), digest(archive), target)
    assert (target / "value.txt").read_bytes() == b"42"


def test_reject_mixed_directories(tmp_path):
    archive = tmp_path / "mixed.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("study_assets/file.csv", "1")
        z.writestr("zenodo_assets/file.csv", "2")
    with pytest.raises(ValueError, match="Mixed"):
        install(str(archive), digest(archive), tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_precision():
    assert check("width", "0.200", "0.2005")["status"] == "PASS"
    assert check("width", "0.200", "0.20050001")["status"] == "FAIL"
    assert check("count", 17, 17.1)["status"] == "FAIL"


@pytest.mark.skipif(
    not (DATA / "simulation_data").is_dir(), reason="requires original N36 simulation blocks"
)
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
