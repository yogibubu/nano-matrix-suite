from __future__ import annotations

import numpy as np

from matrix_niobe import inspect_array, pca_report
from matrix_niobe.validation import validate_artifact_payload
from matrix_niobe.cli import main


def test_niobe_pca_report_is_deterministic_and_explains_variance():
    values = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 2.0), (1.0, 2.0)))
    first = pca_report(values, components=2, feature_labels=("x", "y"))
    second = pca_report(values, components=2, feature_labels=("x", "y"))
    assert first == second
    assert first["schema"] == "matrix.niobe.pca.v1"
    assert np.isclose(sum(first["explained_variance_fraction"]), 1.0)
    assert first["provenance"]["input_sha256"] == second["provenance"]["input_sha256"]


def test_niobe_inspect_and_cli_write_json(tmp_path):
    values = np.arange(12, dtype=float).reshape(4, 3)
    summary = inspect_array(values)
    assert summary["schema"] == "matrix.niobe.array_inspection.v1"
    source = tmp_path / "values.npy"
    output = tmp_path / "report.json"
    np.save(source, values)
    assert main(["pca", str(source), str(output), "--components", "2"]) == 0
    assert '"matrix.niobe.pca.v1"' in output.read_text(encoding="utf-8")


def test_niobe_artifact_validator_reports_contract_errors():
    result = validate_artifact_payload({"schema": "matrix.demo.v1"}, required_keys=("data",))
    assert not result["valid"]
    assert "missing required key: data" in result["errors"]
