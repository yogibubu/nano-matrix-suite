from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import matrix_neo


# Archived xTB water geometry and predictions from the updated NumPy export.
SYMBOLS = ("H", "O", "H")
COORDINATES = [
    [0.0, 0.772227396942, -0.463435461758],
    [0.0, -0.000000000018, 0.105688923502],
    [0.0, -0.772227396924, -0.463435461744],
]


def test_bundled_neo_ensemble_reproduces_archived_water_and_writes_report(tmp_path):
    models = Path(matrix_neo.__file__).parent / "models"
    report = matrix_neo.correct_optimized_geometry(
        SYMBOLS, COORDINATES, model_dir=models, run_dir=tmp_path,
    )
    prediction = report["prediction"]
    assert [entry["seed"] for entry in prediction["weights"]] == [7, 19, 31]
    assert [row["atoms"] for row in prediction["bonds"]] == [[0, 1], [1, 2]]
    assert [row["atoms"] for row in prediction["angles"]] == [[0, 1, 2]]
    assert prediction["hydrogen_bonds"] == []
    np.testing.assert_allclose(
        [row["predicted_pcs2"] for row in prediction["bonds"]],
        [0.957282883102, 0.957282883050], rtol=0, atol=1e-7,
    )
    assert prediction["angles"][0]["predicted"] == pytest.approx(104.5243947713, abs=1e-5)
    assert report["realization"]["solver_success"]
    assert Path(report["source_xyz"]).is_file()
    assert Path(report["corrected_xyz"]).is_file()
    assert json.loads((tmp_path / "geometry_correction.json").read_text()) == report


def test_neo_rejects_an_ensemble_with_a_modified_weight(tmp_path):
    models = Path(matrix_neo.__file__).parent / "models"
    manifest = (models / "manifest.json").read_bytes()
    (tmp_path / "manifest.json").write_bytes(manifest)
    first = json.loads(manifest)["sources"]["xtb"][0]["file"]
    (tmp_path / first).write_bytes(b"modified weight")

    with pytest.raises(ValueError, match="weight checksum mismatch"):
        matrix_neo.predict(SYMBOLS, COORDINATES, model_dir=tmp_path)
