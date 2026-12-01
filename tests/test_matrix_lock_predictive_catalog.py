from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from matrix_rovib import (
    NativeRotorParameters,
    SpinHyperfineModel,
    fit_assigned_spectrum,
    predictive_catalog_from_fit,
    solve_spin_hyperfine_rotor,
    write_spectral_fit_result,
)


def _selector(level):
    return {name: getattr(level, name) for name in ("N", "two_J", "two_F", "Ka", "Kc")}


def _fitted_payload():
    truth = NativeRotorParameters(10_000.0, 6_000.0, 4_000.0)
    solution = solve_spin_hyperfine_rotor(truth, SpinHyperfineModel(), n_values=(0, 1, 2))
    levels = [level for block in solution.blocks for level in block.levels]
    ground = next(level for level in levels if level.N == 0)
    selected = [level for level in levels if level.N in (1, 2)]
    request = {
        "schema": "matrix.lock.spectral_fit.v1",
        "n_values": [0, 1, 2],
        "variables": [
            {"name": "A", "path": "rotor.A_MHz", "initial": 9700.0, "scale": 1000.0},
            {"name": "B", "path": "rotor.B_MHz", "initial": 6200.0, "scale": 1000.0},
            {"name": "C", "path": "rotor.C_MHz", "initial": 3900.0, "scale": 1000.0},
        ],
        "observations": [
            {
                "frequency_MHz": level.energy_MHz - ground.energy_MHz,
                "uncertainty_MHz": 0.02,
                "lower": _selector(ground),
                "upper": _selector(level),
            }
            for level in selected
        ],
    }
    return fit_assigned_spectrum(
        NativeRotorParameters(9700.0, 6200.0, 3900.0), SpinHyperfineModel(), request
    )


def test_predictive_catalog_propagates_covariance_and_partition_completeness():
    result = predictive_catalog_from_fit(
        _fitted_payload().to_dict(),
        dipole_debye=(1.0, 0.5, 0.2),
        maximum_N=2,
        completeness_maximum_N=4,
        temperature_K=10.0,
    )
    payload = result.to_dict()
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/schemas/matrix.lock.predictive_catalog.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(payload)
    assert payload["line_count"] > 0
    assert all(line["standard_uncertainty_MHz"] >= 0.0 for line in payload["lines"])
    assert any(line["standard_uncertainty_MHz"] > 0.0 for line in payload["lines"])
    assert max(line["relative_intensity"] for line in payload["lines"]) == pytest.approx(100.0)
    assert 0.0 < payload["partition_function"]["completeness_fraction"] <= 1.0
    assert payload["uncertainty"]["method"].startswith("analytic Hellmann-Feynman")


def test_matrix_lock_predict_cli_writes_json_and_csv(tmp_path, capsys):
    from matrix_cli import main as matrix_main

    fit_path = write_spectral_fit_result(tmp_path / "fit.json", _fitted_payload())
    output = tmp_path / "prediction.json"
    table = tmp_path / "prediction.csv"
    status = matrix_main(
        [
            "lock",
            "predict",
            str(fit_path),
            "--out",
            str(output),
            "--csv",
            str(table),
            "--n-max",
            "2",
            "--completeness-n-max",
            "3",
            "--temperature-k",
            "10",
            "--dipole-debye",
            "1.0",
            "0.5",
            "0.2",
        ],
        repo_root=Path(__file__).resolve().parents[1],
    )
    assert status == 0
    assert json.loads(output.read_text())["schema"] == "matrix.lock.predictive_catalog.v1"
    assert "standard_uncertainty_MHz" in table.read_text()
    assert "Q completeness=" in capsys.readouterr().out
