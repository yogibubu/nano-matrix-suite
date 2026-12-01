from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import subtract_zaff_fast_hessian_baseline


def test_zaff1_residual_subtracts_fixed_components_once() -> None:
    qm = np.diag([5.0, 7.0])
    residual = subtract_zaff_fast_hessian_baseline(
        qm,
        {"electrostatic": np.diag([1.0, 2.0]), "nonbonded": np.diag([0.5, 0.25])},
        fit_terms=("bonded", "coupling"),
    )
    assert np.allclose(residual.residual_hessian, np.diag([3.5, 4.75]))
    assert residual.to_dict()["definition"].startswith("H_QM_MINUS")


def test_zaff1_residual_rejects_overlapping_masks() -> None:
    with pytest.raises(ValueError, match="both fixed and fitted"):
        subtract_zaff_fast_hessian_baseline(np.eye(2), {"electrostatic": np.eye(2)}, fit_terms=("electrostatic",))
