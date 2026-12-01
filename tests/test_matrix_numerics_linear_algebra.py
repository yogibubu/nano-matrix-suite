from __future__ import annotations

import numpy as np
import pytest

from matrix_numerics import (
    adaptive_singular_spectrum,
    normalized_matrix_condition,
    numerical_matrix_rank,
    singular_spectrum,
    spectrum_rank,
)


def test_adaptive_rank_uses_precision_gap_and_backward_error_without_weakening_limits() -> None:
    matrix = np.diag([1.0, 1.0e-4, 1.0e-14])
    adaptive = adaptive_singular_spectrum(matrix)
    assert adaptive.rank == 2
    assert adaptive.gap_cutoff > adaptive.platform_cutoff
    assert adaptive.boundary_gap_ratio == pytest.approx(1.0e10)
    assert adaptive.relative_backward_error == pytest.approx(1.0e-14)
    assert adaptive.precision == "float64"

    hard_limit = adaptive_singular_spectrum(matrix, absolute_tolerance=1.0e-3)
    assert hard_limit.rank == 1
    assert hard_limit.spectrum.cutoff >= 1.0e-3


def test_singular_spectrum_uses_scale_aware_cutoff() -> None:
    matrix = np.diag([100.0, 1.0e-5, 1.0e-7])

    certificate = singular_spectrum(
        matrix,
        absolute_tolerance=1.0e-8,
        relative_tolerance=1.0e-8,
    )

    assert certificate.cutoff == pytest.approx(1.0e-6)
    assert certificate.rank == 2
    assert certificate.condition_number == pytest.approx(1.0e7)


def test_cutoff_boundary_is_not_active() -> None:
    assert spectrum_rank(
        np.array([1.0, 1.0e-8]),
        relative_tolerance=1.0e-8,
    ) == 1


def test_normalized_condition_is_invariant_to_row_scale() -> None:
    source = np.array([[1.0, 0.0], [1.0, 1.0]])
    scaled = np.array([[1.0e6, 0.0], [1.0e-4, 1.0e-4]])

    assert normalized_matrix_condition(
        source,
        absolute_tolerance=1.0e-12,
        required_rank=2,
    ) == pytest.approx(
        normalized_matrix_condition(
            scaled,
            absolute_tolerance=1.0e-12,
            required_rank=2,
        )
    )


def test_normalized_condition_rejects_zero_row_and_missing_rank() -> None:
    assert np.isinf(
        normalized_matrix_condition(
            np.array([[1.0, 0.0], [0.0, 0.0]]),
            absolute_tolerance=1.0e-12,
            required_rank=2,
        )
    )
    assert numerical_matrix_rank(
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        absolute_tolerance=1.0e-12,
    ) == 1


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_tolerances_must_be_nonnegative_and_finite(value: float) -> None:
    with pytest.raises(ValueError):
        singular_spectrum(np.eye(2), absolute_tolerance=value)
