from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from matrix_rovib import (
    ContractedRovibModel,
    ContractedVibrationalCoupling,
    ContractedVibrationalState,
    NativeRotorParameters,
    contracted_rovib_transitions,
    solve_contracted_rovib,
    write_contracted_rovib_model,
)
from matrix_trinity import SonicGVPT2Result, SonicRovibrationalConstants
from matrix_rovib.lock_contracted import CM_TO_MHZ, build_lock_contracted_model


def _rotor(a=10_000.0, b=6_000.0, c=4_000.0):
    return NativeRotorParameters(a, b, c)


def test_two_state_contracted_polyad_has_exact_avoided_crossing():
    model = ContractedRovibModel(
        (
            ContractedVibrationalState("ground", 0.0, _rotor(), dipole_debye=(1.0, 0.0, 0.0)),
            ContractedVibrationalState("excited", 100.0, _rotor(), dipole_debye=(1.0, 0.0, 0.0)),
        ),
        (ContractedVibrationalCoupling(0, 1, 30.0, "Fermi"),),
    )
    result = solve_contracted_rovib(model, j_values=range(2))
    expected = np.linalg.eigvalsh([[0.0, 30.0], [30.0, 100.0]])
    assert result.blocks[0].energies_MHz == pytest.approx(expected)
    assert result.blocks[0].hermiticity_error_MHz == 0.0
    assert contracted_rovib_transitions(result)


def test_trinity_handoff_preserves_diabatic_polyad_and_state_rotors():
    gvpt2 = SonicGVPT2Result(
        frequencies_cm=np.array([100.0]),
        states=((0,), (1,)),
        deperturbed_cm=np.array([0.0, 100.0]),
        energies_cm=np.linalg.eigvalsh([[0.0, 2.0], [2.0, 100.0]]),
        fundamentals_cm=np.array([100.0]),
        resonances=(),
        blocks=({
            "indices": (0, 1),
            "hamiltonian_cm": np.array([[0.0, 2.0], [2.0, 100.0]]),
            "eigenvalues_cm": np.linalg.eigvalsh([[0.0, 2.0], [2.0, 100.0]]),
            "eigenvectors": np.eye(2),
            "basis_to_root": np.array([0, 1]),
        },),
        zero_point_cm=50.0,
        report="fixture",
    )
    rovib = SonicRovibrationalConstants(
        equilibrium_b_cm=np.array([1.005, 0.805, 0.605]),
        ground_b_cm=np.array([1.0, 0.8, 0.6]),
        delta_b_cm=np.array([-0.005, -0.005, -0.005]),
        alpha_cm=np.array([[0.01, 0.02, 0.03]]),
        delta_components_cm=np.zeros((1, 3)),
        tau_cm=np.zeros((3, 3, 3, 3)),
        tau_prime_cm=np.zeros((3, 3)),
        metric_first_cm=np.zeros((3, 3, 1)),
        metric_second_diagonal_cm=np.zeros((3, 3, 1)),
        mode_frequencies_cm=np.array([100.0]),
    )
    model = build_lock_contracted_model(gvpt2, rovib, dipole_debye=(1.0, 0.0, 0.0))
    assert model.couplings[0].value_MHz == pytest.approx(2.0 * CM_TO_MHZ)
    assert model.states[1].rotor.A_MHz == pytest.approx(0.99 * CM_TO_MHZ)
    result = solve_contracted_rovib(model, j_values=(0,))
    assert result.blocks[0].energies_MHz / CM_TO_MHZ == pytest.approx(
        np.linalg.eigvalsh([[0.0, 2.0], [2.0, 100.0]])
    )


def test_contracted_model_schema_and_cli(tmp_path, capsys):
    from matrix_cli import main as matrix_main

    model = ContractedRovibModel((
        ContractedVibrationalState("ground", 0.0, _rotor(), dipole_debye=(1.0, 0.0, 0.0)),
    ))
    model_path = write_contracted_rovib_model(tmp_path / "contracted.json", model)
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/schemas/matrix.lock.contracted_rovib_model.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(json.loads(model_path.read_text()))
    levels, lines = tmp_path / "levels.json", tmp_path / "lines.csv"
    status = matrix_main([
        "lock", "contracted-rovib", str(model_path), "--out", str(levels),
        "--lines", str(lines), "--j-max", "2",
    ], repo_root=Path(__file__).resolve().parents[1])
    assert status == 0
    assert json.loads(levels.read_text())["schema"] == "matrix.lock.contracted_rovib_result.v1"
    assert "frequency_MHz" in lines.read_text()
    assert "states=1" in capsys.readouterr().out
