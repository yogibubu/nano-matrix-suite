import numpy as np
import pytest

from matrix_core import validate_hessian_ped_invariants


def test_hessian_ped_invariants_accept_complete_finite_matching_data():
    result = validate_hessian_ped_invariants(
        atom_count=2,
        cartesian_hessian=np.eye(6),
        sonic_hessian=np.eye(6),
        frequencies_cartesian_cm1=np.arange(6),
        frequencies_sonic_cm1=np.arange(6),
        ped=np.zeros((6, 6)),
    )
    assert result["valid"] is True
    assert result["mode_count"] == 6


def test_hessian_ped_invariants_reject_nan_and_frequency_mismatch():
    with pytest.raises(ValueError, match="NaN|differ"):
        validate_hessian_ped_invariants(
            atom_count=1,
            cartesian_hessian=np.array([[np.nan] * 3] * 3),
            sonic_hessian=np.eye(3),
            frequencies_cartesian_cm1=[1, 2, 3],
            frequencies_sonic_cm1=[1, 2, 4],
        )
