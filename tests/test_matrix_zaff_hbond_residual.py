from __future__ import annotations

import json

import numpy as np
import pytest


def _write_refit(path, *, enabled: bool) -> None:
    payload = {
        "schema": "matrix.zaff0.local_refit.v1",
        "hbond_residual": {
            "enabled": enabled,
            "default": {
                "depth_kcal_per_mol": 1.8,
                "reference_distance_angstrom": 1.90,
                "beta_per_angstrom": 2.1,
                "angular_power": 4,
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _water_dimer() -> tuple[tuple[str, ...], np.ndarray]:
    return (
        ("O", "H", "H", "O", "H", "H"),
        np.asarray(
            [
                [0.00, 0.00, 0.00],
                [0.96, 0.00, 0.00],
                [-0.24, 0.93, 0.00],
                [2.85, 0.00, 0.00],
                [3.81, 0.00, 0.00],
                [2.61, 0.93, 0.00],
            ],
            dtype=float,
        ),
    )


def test_zaff_hbond_residual_is_compiled_analytic_and_asymptotic(
    tmp_path, monkeypatch
) -> None:
    from matrix_architect import compile_zaff_seed_model
    from matrix_zaff import evaluate_zaff_seed_model

    enabled = tmp_path / "enabled.json"
    disabled = tmp_path / "disabled.json"
    _write_refit(enabled, enabled=True)
    _write_refit(disabled, enabled=False)
    atoms, coordinates = _water_dimer()

    monkeypatch.setenv("MATRIX_ZAFF0_LOCAL_REFIT_FILE", str(enabled))
    active = compile_zaff_seed_model(atoms, coordinates)
    assert active["hydrogen_bonds"]
    assert all(
        item["energy_partition"]
        == "RESIDUAL_AFTER_GAUSSIAN_ELECTROSTATICS_AND_EXPPE"
        for item in active["hydrogen_bonds"]
    )

    monkeypatch.setenv("MATRIX_ZAFF0_LOCAL_REFIT_FILE", str(disabled))
    baseline = compile_zaff_seed_model(atoms, coordinates)
    assert baseline["hydrogen_bonds"] == []

    active_result = evaluate_zaff_seed_model(active, coordinates, hessian=True)
    baseline_result = evaluate_zaff_seed_model(baseline, coordinates, hessian=True)
    residual_energy = active_result.energy_hartree - baseline_result.energy_hartree
    residual_gradient = (
        active_result.gradient_hartree_per_bohr
        - baseline_result.gradient_hartree_per_bohr
    )
    residual_hessian = (
        active_result.hessian_hartree_per_bohr2
        - baseline_result.hessian_hartree_per_bohr2
    )
    assert residual_energy < 0.0
    assert np.linalg.norm(residual_gradient) > 0.0
    assert np.allclose(residual_hessian, residual_hessian.T, atol=1.0e-11)

    step_bohr = 2.0e-5
    direction = np.linspace(-0.4, 0.5, coordinates.size)
    direction /= np.linalg.norm(direction)
    step_angstrom = step_bohr * 0.529177210903
    plus = coordinates + step_angstrom * direction.reshape(coordinates.shape)
    minus = coordinates - step_angstrom * direction.reshape(coordinates.shape)
    active_plus = evaluate_zaff_seed_model(active, plus)
    active_minus = evaluate_zaff_seed_model(active, minus)
    base_plus = evaluate_zaff_seed_model(baseline, plus)
    base_minus = evaluate_zaff_seed_model(baseline, minus)
    finite_difference = (
        (active_plus.gradient_hartree_per_bohr - base_plus.gradient_hartree_per_bohr)
        - (active_minus.gradient_hartree_per_bohr - base_minus.gradient_hartree_per_bohr)
    ) / (2.0 * step_bohr)
    assert np.allclose(
        residual_hessian @ direction,
        finite_difference,
        rtol=2.0e-5,
        atol=2.0e-7,
    )

    separated = coordinates.copy()
    separated[3:] += np.asarray([20.0, 0.0, 0.0])
    far_active = evaluate_zaff_seed_model(active, separated)
    far_base = evaluate_zaff_seed_model(baseline, separated)
    assert far_active.energy_hartree - far_base.energy_hartree == pytest.approx(
        0.0, abs=1.0e-14
    )
    assert np.linalg.norm(
        far_active.gradient_hartree_per_bohr - far_base.gradient_hartree_per_bohr
    ) < 1.0e-13
