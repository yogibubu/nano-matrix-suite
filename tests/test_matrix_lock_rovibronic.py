from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from matrix_rovib import (
    RovibronicBasisState,
    RovibronicInteraction,
    RovibronicTransitionMoment,
    RovibronicModel,
    solve_rovibronic,
    rovibronic_transitions,
    write_rovibronic_model,
)


def _state(label, *, electronic="X2Pi", term=0.0, sigma=1, omega=3, parity=1, so=100.0):
    return RovibronicBasisState(
        label, electronic, "v=0", term, 2, sigma, omega, parity,
        B_MHz=10.0, D_MHz=0.0, spin_orbit_A_MHz=so,
    )


def test_case_a_diagonal_contains_rotation_and_spin_orbit():
    model = RovibronicModel((_state("Omega=3/2"),))
    result = solve_rovibronic(model, two_j_values=(3,))
    block = result.blocks[0]
    # A Lambda Sigma = 100/2; B[J(J+1)-Omega^2] = 10*(15/4-9/4).
    assert block.energies_MHz[0] == pytest.approx(65.0)
    assert block.hermiticity_error_MHz == 0.0


def test_renner_teller_avoided_crossing_and_lambda_parity_split():
    states = (
        _state("A+", term=0.0, parity=1, so=0.0),
        _state("B+", electronic="A2Pi", term=100.0, parity=1, so=0.0),
        _state("A-", term=0.0, parity=-1, so=0.0),
        _state("B-", electronic="A2Pi", term=100.0, parity=-1, so=0.0),
    )
    interactions = (
        RovibronicInteraction(0, 1, 30.0, "Renner-Teller"),
        RovibronicInteraction(2, 3, 30.0, "Renner-Teller"),
        RovibronicInteraction(0, 0, 5.0, "lambda-doubling", parity_factor=True),
        RovibronicInteraction(1, 1, 5.0, "lambda-doubling", parity_factor=True),
        RovibronicInteraction(2, 2, 5.0, "lambda-doubling", parity_factor=True),
        RovibronicInteraction(3, 3, 5.0, "lambda-doubling", parity_factor=True),
    )
    result = solve_rovibronic(RovibronicModel(states, interactions), two_j_values=(3,))
    by_parity = {block.parity: block for block in result.blocks}
    rotation = 15.0
    expected_plus = np.linalg.eigvalsh([[rotation + 5.0, 30.0], [30.0, rotation + 105.0]])
    expected_minus = np.linalg.eigvalsh([[rotation - 5.0, 30.0], [30.0, rotation + 95.0]])
    assert by_parity[1].energies_MHz == pytest.approx(expected_plus)
    assert by_parity[-1].energies_MHz == pytest.approx(expected_minus)


def test_case_a_ladder_factor_and_cli_schema(tmp_path, capsys):
    states = (
        _state("Omega=3/2", omega=3, so=0.0),
        _state("Omega=1/2", omega=1, so=0.0),
    )
    model = RovibronicModel(
        states,
        (RovibronicInteraction(0, 1, 2.0, "Coriolis", "case-a-ladder"),),
        (RovibronicTransitionMoment(0, 1, 1.0),),
    )
    solved = solve_rovibronic(model, two_j_values=(3,))
    # sqrt[J(J+1)-Omega_l*Omega_r] = sqrt(3) for J=3/2.
    assert abs(solved.blocks[0].vectors[0, 0]) < 1.0
    lines = rovibronic_transitions(solved, temperature_K=10.0)
    assert lines
    assert max(line["relative_intensity"] for line in lines) == pytest.approx(100.0)
    model_path = write_rovibronic_model(tmp_path / "rovibronic.json", model)
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/schemas/matrix.lock.rovibronic_model.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(json.loads(model_path.read_text()))

    from matrix_cli import main as matrix_main
    output = tmp_path / "levels.json"
    status = matrix_main([
        "lock", "rovibronic", str(model_path), "--out", str(output),
        "--j-min", "1.5", "--j-max", "2.5",
    ], repo_root=Path(__file__).resolve().parents[1])
    assert status == 0
    assert json.loads(output.read_text())["schema"] == "matrix.lock.rovibronic_result.v1"
    assert "blocks=" in capsys.readouterr().out
