from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np

from matrix_rovib import (
    ElectronSpin,
    LAMRotationSurface,
    NativeRotorParameters,
    SpinHyperfineModel,
    solve_unified_lock,
    write_unified_lock_result,
)


def _surface():
    q = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    return LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=50.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((8, 1, 1), 100.0),
        rho=np.zeros((8, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (8, 3, 3)),
        periodic=(True,),
        dipole_au=np.broadcast_to((0.4, 0.1, 0.0), (8, 3)),
    )


def test_unified_lam_spin_hyperfine_and_fields_are_one_audited_contraction(tmp_path):
    result = solve_unified_lock(
        _surface(),
        NativeRotorParameters(10_000.0, 6_000.0, 4_000.0),
        SpinHyperfineModel(electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=20.0)),
        n_values=(0, 1),
        lam_state_count=2,
        levels_per_n=6,
        electric_field_V_cm=100.0,
        magnetic_field_T=0.001,
    )
    assert result.contraction["lam_state_count"] == 2
    assert result.contraction["field_free_state_count"] > 0
    assert result.contraction["m_f_block_count"] > 1
    assert result.spin_hyperfine.maximum_hermiticity_error_MHz < 1.0e-8
    assert max(block.hermiticity_error_MHz for block in result.external_fields.blocks) < 1.0e-12
    assert result.external_fields.model.couplings

    output = write_unified_lock_result(tmp_path / "unified.json", result)
    payload = json.loads(output.read_text())
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/schemas/matrix.lock.unified_result.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(payload)
    assert payload["contraction"]["retention_policy"] == "lowest per N"
