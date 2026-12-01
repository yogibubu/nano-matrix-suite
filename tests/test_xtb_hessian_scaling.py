from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import scale_primitive_hessian_geometric
from matrix_architect.xtb_hessian_scaling import (
    _first_complexity_plateau,
    _nested_chemical_keys,
)


def test_geometric_scaling_is_a_positive_congruence() -> None:
    hessian = np.asarray([[2.0, -0.4, 0.3], [-0.4, 3.0, 0.5], [0.3, 0.5, 4.0]])
    factors = np.asarray([4.0, 0.25, 2.25])
    scaled = scale_primitive_hessian_geometric(hessian, factors)
    assert np.diag(scaled) == pytest.approx(np.diag(hessian) * factors)
    assert scaled[0, 1] == pytest.approx(hessian[0, 1] * np.sqrt(factors[0] * factors[1]))
    assert np.linalg.eigvalsh(scaled).min() > 0.0


def test_nested_chemical_partitions_expose_each_intermediate_factor_count() -> None:
    families = (("R",), ("R",), ("A",), ("A",), ("SOOP",), ("SOOP",))
    chemicals = (("R", "CC"), ("R", "CH"), ("A", "CCC"), ("A", "CCH"),
                 ("SOOP", "CCCC"), ("SOOP", "CCCH"))
    reference = np.asarray([2.0, 1.0, 1.5, 1.0, 0.5, 1.0])
    raw = np.ones(6)
    hierarchy = _nested_chemical_keys(families, chemicals, reference, raw)
    assert tuple(hierarchy) == ("chemical-04", "chemical-05", "chemical-06")


def test_sequential_plateau_stops_saccharin_path_at_five_factors() -> None:
    candidates = [
        {"factor_count": 1, "partition": "global", "profile": "frequency",
         "frequency_rms_error_cm-1": 29.1782, "mean_assigned_mode_overlap": 0.8831},
        {"factor_count": 3, "partition": "family", "profile": "frequency",
         "frequency_rms_error_cm-1": 28.4024, "mean_assigned_mode_overlap": 0.8872},
        {"factor_count": 4, "partition": "chemical-04", "profile": "frequency",
         "frequency_rms_error_cm-1": 27.0429, "mean_assigned_mode_overlap": 0.8934},
        {"factor_count": 5, "partition": "chemical-05", "profile": "frequency",
         "frequency_rms_error_cm-1": 25.6997, "mean_assigned_mode_overlap": 0.8763},
    ]
    selected = _first_complexity_plateau(candidates)
    assert selected is not None
    assert selected["factor_count"] == 5
    assert max(selected["plateau_relative_rms_gains"]) <= 0.06


def test_plateau_does_not_stop_when_modal_identity_is_lost() -> None:
    candidates = [
        {"factor_count": count, "partition": f"p{count}", "profile": "frequency",
         "frequency_rms_error_cm-1": rms, "mean_assigned_mode_overlap": overlap}
        for count, rms, overlap in (
            (1, 30.0, 0.90), (3, 29.0, 0.89), (4, 28.0, 0.87), (5, 27.0, 0.84)
        )
    ]
    assert _first_complexity_plateau(candidates) is None
