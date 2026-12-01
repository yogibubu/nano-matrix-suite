from __future__ import annotations

import numpy as np
import pytest

from matrix_numerics import select_rank_revealing_rows


@pytest.mark.parametrize("shape", ((24, 9), (9, 24), (15, 15)))
def test_rank_revealing_rows_match_svd_rank_for_dense_matrices(shape):
    rng = np.random.default_rng(1729 + shape[0] + shape[1])
    rows = rng.normal(size=shape)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)

    first = select_rank_revealing_rows(rows, tolerance=1.0e-10)
    second = select_rank_revealing_rows(rows, tolerance=1.0e-10)

    expected_rank = int(np.linalg.matrix_rank(rows, tol=1.0e-10))
    assert first.indices == second.indices
    assert first.rank == expected_rank
    assert len(set(first.indices)) == expected_rank
    np.testing.assert_allclose(
        first.orthonormal_basis @ first.orthonormal_basis.T,
        np.eye(expected_rank),
        atol=1.0e-12,
    )
    assert np.linalg.matrix_rank(rows[np.asarray(first.indices)], tol=1.0e-10) == expected_rank


def test_rank_revealing_rows_match_svd_at_absolute_tolerance():
    rows = np.array(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0e-11, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            (1.0, 1.0 + 1.0e-12, 0.0, 0.0),
        )
    )

    result = select_rank_revealing_rows(rows, tolerance=1.0e-10)

    assert result.rank == np.linalg.matrix_rank(rows, tol=1.0e-10) == 3
    assert np.linalg.matrix_rank(rows[np.asarray(result.indices)], tol=1.0e-10) == 3


def test_rank_revealing_priorities_are_generic_and_preserve_full_rank():
    rows = np.array(
        (
            (1.0, 0.0, 0.0),
            (1.0, 1.0e-4, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )

    result = select_rank_revealing_rows(
        rows,
        target_rank=3,
        tolerance=1.0e-10,
        priorities=(1, 0, 1, 1),
    )

    assert result.indices[0] == 1
    assert result.rank == 3
    assert np.linalg.matrix_rank(rows[np.asarray(result.indices)], tol=1.0e-10) == 3


def test_rank_revealing_target_rank_and_ties_are_deterministic():
    rows = np.vstack((np.eye(5), np.eye(5)))

    result = select_rank_revealing_rows(rows, target_rank=3)

    assert result.indices == (0, 1, 2)
    assert result.rank == 3


@pytest.mark.parametrize(
    ("matrix", "kwargs", "message"),
    (
        (np.ones(3), {}, "two-dimensional"),
        (np.array(((np.nan,),)), {}, "non-finite"),
        (np.eye(2), {"tolerance": -1.0}, "tolerance"),
        (np.eye(2), {"target_rank": -1}, "target rank"),
        (np.eye(2), {"priorities": (0,)}, "priorities"),
    ),
)
def test_rank_revealing_rejects_invalid_contracts(matrix, kwargs, message):
    with pytest.raises(ValueError, match=message):
        select_rank_revealing_rows(matrix, **kwargs)
