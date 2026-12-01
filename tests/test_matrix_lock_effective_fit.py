from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_rovib import (
    BOHR_MAGNETON_MHZ_T,
    ExternalFieldModel,
    ExternalFieldState,
    RovibronicBasisState,
    RovibronicModel,
    fit_effective_hamiltonian,
    write_rovibronic_model,
)


def test_rovibronic_fit_recovers_rotation_and_distortion(tmp_path, capsys):
    true_b, true_d = 101.25, 0.017
    state = RovibronicBasisState(
        "X", "X2Pi", "v=0", 0.0, 2, -1, 1, 1, 96.0, 0.0, 0.0
    )
    model = RovibronicModel((state,))
    observations = []
    rotations = []
    for two_j in (1, 3, 5, 7):
        j = two_j / 2
        rotations.append(j * (j + 1) - 0.25)
    for index in range(3):
        low, high = rotations[index:index + 2]
        observations.append({
            "id": f"R{index}",
            "lower": {"two_J": 2 * index + 1, "parity": 1, "level": 0},
            "upper": {"two_J": 2 * index + 3, "parity": 1, "level": 0},
            "frequency_MHz": true_b * (high - low) - true_d * (high * high - low * low),
            "uncertainty_MHz": 0.001,
        })
    request = {
        "schema": "matrix.lock.effective_fit.v1",
        "variables": [
            {"path": "states.0.B_MHz", "lower": 1.0},
            {"path": "states.0.D_MHz", "lower": -1.0, "upper": 1.0},
        ],
        "observations": observations,
    }
    result = fit_effective_hamiltonian(model, request)
    assert result["success"]
    assert result["parameters"][0]["value"] == pytest.approx(true_b, abs=1e-9)
    assert result["parameters"][1]["value"] == pytest.approx(true_d, abs=1e-9)
    assert result["identifiability"]["full_rank"]
    assert result["optimizer"]["jacobian"].startswith("analytic")

    model_path = write_rovibronic_model(tmp_path / "model.json", model)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request))
    output = tmp_path / "fit.json"
    fitted = tmp_path / "fitted.json"
    from matrix_cli import main as matrix_main
    assert matrix_main([
        "lock", "fit-effective", str(model_path), str(request_path),
        "--out", str(output), "--fitted-model", str(fitted),
    ], repo_root=Path(__file__).resolve().parents[1]) == 0
    assert json.loads(output.read_text())["schema"] == "matrix.lock.effective_fit_result.v1"
    assert "rovibronic" in capsys.readouterr().out


def test_external_field_fit_recovers_effective_g():
    field = 2.5e-4
    true_g = 2.0031
    model = ExternalFieldModel((ExternalFieldState("F=1/2", 0.0, 1, 1.8),))
    request = {
        "schema": "matrix.lock.effective_fit.v1",
        "magnetic_field_T": field,
        "variables": [{"path": "states.0.effective_g", "lower": 0.0, "upper": 3.0}],
        "observations": [{
            "lower": {"two_M": -1, "level": 0},
            "upper": {"two_M": 1, "level": 0},
            "frequency_MHz": true_g * BOHR_MAGNETON_MHZ_T * field,
            "uncertainty_MHz": 1.0e-5,
        }],
    }
    result = fit_effective_hamiltonian(model, request)
    assert result["success"]
    assert result["parameters"][0]["value"] == pytest.approx(true_g, abs=1e-10)
    assert result["metrics"]["rms_residual_MHz"] < 1e-9
