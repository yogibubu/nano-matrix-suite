from __future__ import annotations

import numpy as np
import pytest

from matrix_numerics import diaglib_available, solve_symmetric_matrix_free


def _problem(size: int) -> tuple[np.ndarray, np.ndarray]:
    diagonal = np.linspace(-0.3, 2.0, size)
    rng = np.random.default_rng(719)
    factors = rng.normal(size=(size, 7)) / np.sqrt(size)
    matrix = np.diag(diagonal) - 0.07 * factors @ factors.T
    return diagonal, matrix


def test_shared_python_davidson_matches_dense_reference() -> None:
    diagonal, matrix = _problem(80)
    result = solve_symmetric_matrix_free(
        lambda vector: matrix @ vector,
        diagonal,
        roots=4,
        block_matvec=lambda vectors: matrix @ vectors,
        backend="python-davidson",
        tolerance=1.0e-11,
        maximum_subspace=32,
    )
    reference = np.linalg.eigvalsh(matrix)[:4]

    assert result.converged
    assert result.backend == "python-davidson"
    np.testing.assert_allclose(result.eigenvalues, reference, atol=2.0e-11)
    assert np.max(result.residual_norms) <= 1.0e-11


@pytest.mark.skipif(not diaglib_available(), reason="vendored DiagLib has not been built")
def test_diaglib_backend_is_deterministic_and_certifies_true_residuals() -> None:
    diagonal, matrix = _problem(300)
    keyword = dict(
        roots=4,
        block_matvec=lambda vectors: matrix @ vectors,
        backend="diaglib-davidson",
        tolerance=1.0e-10,
        maximum_subspace=32,
    )
    first = solve_symmetric_matrix_free(lambda vector: matrix @ vector, diagonal, **keyword)
    second = solve_symmetric_matrix_free(lambda vector: matrix @ vector, diagonal, **keyword)
    reference = np.linalg.eigvalsh(matrix)[:4]

    assert first.converged and second.converged
    assert first.backend == "diaglib-davidson"
    np.testing.assert_allclose(first.eigenvalues, reference, atol=2.0e-11)
    np.testing.assert_allclose(second.eigenvalues, first.eigenvalues, atol=2.0e-14)
    np.testing.assert_allclose(
        np.abs(second.eigenvectors), np.abs(first.eigenvectors), atol=2.0e-12
    )
    assert np.max(first.residual_norms) <= 1.0e-10


def test_auto_backend_keeps_small_problems_on_resident_python_solver() -> None:
    diagonal, matrix = _problem(40)
    result = solve_symmetric_matrix_free(
        lambda vector: matrix @ vector,
        diagonal,
        roots=3,
        block_matvec=lambda vectors: matrix @ vectors,
        backend="auto",
        tolerance=1.0e-10,
    )

    assert result.backend == "python-davidson"
