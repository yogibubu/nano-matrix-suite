from __future__ import annotations

import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from matrix_rovib import (
    BOHR_MAGNETON_MHZ_T,
    DEBYE_V_CM_TO_MHZ,
    ExternalFieldCoupling,
    ExternalFieldModel,
    ExternalFieldState,
    NativeRotorParameters,
    SpinHyperfineModel,
    external_field_model_from_spin_result,
    external_field_transitions,
    solve_external_fields,
    solve_spin_hyperfine_rotor,
)


def test_zeeman_effective_g_has_exact_linear_m_splitting():
    model = ExternalFieldModel((ExternalFieldState("F=1", 100.0, 2, effective_g=2.0),))
    result = solve_external_fields(model, magnetic_field_T=0.001)
    energies = {block.two_M: block.energies_MHz[0] for block in result.blocks}
    shift = 2.0 * BOHR_MAGNETON_MHZ_T * 0.001
    assert energies[-2] == pytest.approx(100.0 - shift)
    assert energies[0] == pytest.approx(100.0)
    assert energies[2] == pytest.approx(100.0 + shift)


def test_stark_two_level_m_zero_block_matches_analytic_solution():
    model = ExternalFieldModel(
        (ExternalFieldState("F=0", 0.0, 0), ExternalFieldState("F=1", 1000.0, 2)),
        (ExternalFieldCoupling(0, 1, electric_reduced_D=1.0),),
    )
    field = 500.0
    result = solve_external_fields(model, electric_field_V_cm=field)
    block = next(item for item in result.blocks if item.two_M == 0)
    off_diagonal = field * DEBYE_V_CM_TO_MHZ / math.sqrt(3.0)
    assert block.energies_MHz == pytest.approx(
        np.linalg.eigvalsh([[0.0, off_diagonal], [off_diagonal, 1000.0]])
    )
    assert block.hermiticity_error_MHz == 0.0
    lines = external_field_transitions(result, temperature_K=5.0)
    assert lines
    assert {line["polarization_q"] for line in lines}.issubset({-1, 0, 1})


def test_spin_result_promotes_reduced_dipoles_and_cli(tmp_path, capsys):
    parameters = NativeRotorParameters(10_000.0, 6_000.0, 4_000.0)
    field_free = solve_spin_hyperfine_rotor(parameters, SpinHyperfineModel(), n_values=(0, 1))
    model = external_field_model_from_spin_result(field_free, (1.0, 0.0, 0.0))
    assert model.couplings
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/schemas/matrix.lock.external_field_model.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(model.to_dict())

    from matrix_cli import main as matrix_main
    xyzin = tmp_path / "rotor.xyzin"
    xyzin.write_text(
        "1\nfield test\nH 0 0 0\n\n#ROTATIONAL\nrotor_type = asymmetric\n"
        "representation = Ir\nA_MHz = 10000\nB_MHz = 6000\nC_MHz = 4000\n",
        encoding="utf-8",
    )
    output, field_model = tmp_path / "field.json", tmp_path / "field-model.json"
    status = matrix_main([
        "lock", "fields", str(xyzin), "--out", str(output),
        "--field-model-out", str(field_model), "--n-max", "1",
        "--dipole-debye", "1", "0", "0", "--electric-field-v-cm", "100",
    ], repo_root=Path(__file__).resolve().parents[1])
    assert status == 0
    assert json.loads(output.read_text())["schema"] == "matrix.lock.external_field_result.v1"
    assert json.loads(field_model.read_text())["couplings"]
    assert "M_F blocks=" in capsys.readouterr().out
