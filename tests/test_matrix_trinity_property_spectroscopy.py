from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_core.cli import main as matrix_main
from matrix_trinity import dipole_surface_and_ir_from_gaussian_fchk


ROOT = Path(__file__).resolve().parents[1]
H2O_FCHK = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"


def test_h2o_dipole_surface_enforces_symmetry_and_reproduces_ir_intensities():
    result = dipole_surface_and_ir_from_gaussian_fchk(H2O_FCHK)

    assert result.frequencies_cm1.tolist() == [2169.87801, 4141.25583, 4392.36311]
    np.testing.assert_allclose(
        result.intensities_km_mol,
        result.reference_intensities_km_mol,
        atol=1.0e-6,
        rtol=0.0,
    )
    assert result.metadata["exact_symmetry_zero_count"] == 8
    assert result.property_surface.linear_fit.diagnostics.fixed_coefficient_count == 8
    assert result.property_surface.linear_fit.diagnostics.maximum_constraint_error == 0.0
    assert result.property_surface.linear_fit.diagnostics.maximum_absolute_residual < 1.0e-12

    zero_count = int(np.count_nonzero(result.property_surface.coefficients == 0.0))
    assert zero_count == 8


def test_trinity_ir_cli_serializes_surface_and_reference_audit(tmp_path):
    output = tmp_path / "h2o.ir.json"
    surface = tmp_path / "h2o.dipole-surface.json"

    assert matrix_main(
        [
            "trinity",
            "ir-from-fchk",
            str(H2O_FCHK),
            "--output",
            str(output),
            "--surface-output",
            str(surface),
        ]
    ) == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    surface_payload = json.loads(surface.read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.trinity.ir_intensity.v1"
    assert payload["property_surface"] == surface_payload
    assert payload["metadata"]["maximum_reference_error_km_mol"] < 1.0e-6
    assert surface_payload["representation"] == "mass_normalized_harmonic_coordinates"
