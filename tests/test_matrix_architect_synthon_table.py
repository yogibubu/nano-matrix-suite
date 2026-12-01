from __future__ import annotations

import pytest

from matrix_architect.synthon_table import (
    ZaffSynthonTableRow,
    interpolate_synthon_parameters,
    normalized_zeff,
)


def _row(library: str, molecule: str, value: float) -> ZaffSynthonTableRow:
    return ZaffSynthonTableRow(
        library=library,
        molecule=molecule,
        atom_type="C_sp3",
        atomic_number=6,
        cm5_charge=0.1 + value * 0.01,
        zeff_normalized=normalized_zeff(3.0 + value * 0.1, 6),
        central_bond_order=1.0,
        parameters={"k": 2.0 + value},
    )


def test_synthon_table_weighted_transfer_is_auditable() -> None:
    result = interpolate_synthon_parameters(_row("LCB25", "target", 0.0), [_row("LCB25", "a", 0.0), _row("LCB25", "b", 1.0)])
    assert result["schema"] == "matrix.zaff.synthon_parameter_table.v1"
    assert result["donor_count"] == 2
    assert result["parameters"]["k"] > 2.0
    assert result["uncertainty"]["k"] > 0.0


def test_cross_library_transfer_requires_mapping() -> None:
    with pytest.raises(ValueError, match="cross-library"):
        interpolate_synthon_parameters(
            _row("LCB25", "target", 0.0),
            [_row("LCB25", "a", 0.0), _row("LCB26", "b", 0.0)],
        )


def test_synthon_table_robustly_downweights_isolated_parameter_outlier() -> None:
    target = _row("LCB25", "target", 0.0)
    donors = [
        _row("LCB25", "a", 0.0),
        _row("LCB25", "b", 0.1),
        ZaffSynthonTableRow(
            library="LCB25",
            molecule="outlier",
            atom_type="C_sp3",
            atomic_number=6,
            cm5_charge=0.1,
            zeff_normalized=normalized_zeff(3.0, 6),
            central_bond_order=1.0,
            parameters={"k": 22.0},
        ),
    ]
    result = interpolate_synthon_parameters(target, donors)
    assert result["robust_outlier_count"] == 1
    assert result["robust_iterations"] >= 1
    assert result["parameters"]["k"] < 4.0
