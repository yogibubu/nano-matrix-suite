from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from matrix_link.internal_coordinates import (
    CertifiedSparseInverseOperator,
    _rigid_mode_vector,
    _rigid_rotation_axes,
    cartesian_from_internal_jacobian,
    cartesian_from_internal_jacobian_direct_sum,
)
from matrix_smith import (
    SPARSE_B_DIRECT_SUM_CERTIFICATE_SCHEMA,
    SparseBDirectSumCertificateError,
    SparseBMatrix,
    SparseBRow,
    certify_sparse_b_direct_sum,
    recertify_sparse_b_identical_support,
    verify_sparse_b_direct_sum,
)


def _decomposable_matrix() -> SparseBMatrix:
    return SparseBMatrix.from_dense(
        np.asarray(
            [
                [1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 3.0, 0.0, -1.0, 0.0],
            ]
        ),
        backend="test-exact-direct-sum",
    )


def test_smith_certifies_canonical_support_components_and_isolated_columns() -> None:
    matrix = _decomposable_matrix()

    certificate = certify_sparse_b_direct_sum(matrix)

    assert certificate.schema == SPARSE_B_DIRECT_SUM_CERTIFICATE_SCHEMA
    assert certificate.is_nontrivial
    assert certificate.component_count == 2
    assert certificate.largest_row_block == 2
    assert certificate.largest_column_block == 2
    assert certificate.components[0].row_indices == (0, 1)
    assert certificate.components[0].column_indices == (0, 1)
    assert certificate.components[1].row_indices == (2,)
    assert certificate.components[1].column_indices == (3, 5)
    assert certificate.isolated_column_indices == (2, 4, 6)
    verify_sparse_b_direct_sum(matrix, certificate)


def test_certificate_fails_closed_for_any_matrix_value_change() -> None:
    matrix = _decomposable_matrix()
    certificate = certify_sparse_b_direct_sum(matrix)
    changed = SparseBMatrix.from_dense(
        matrix.to_dense() + np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
    )

    with pytest.raises(SparseBDirectSumCertificateError, match="does not match"):
        verify_sparse_b_direct_sum(changed, certificate)
    with pytest.raises(SparseBDirectSumCertificateError, match="does not match"):
        verify_sparse_b_direct_sum(
            matrix,
            replace(certificate, matrix_identity_sha256="0" * 64),
        )


def test_identical_csr_support_renews_numeric_identity_without_repartitioning() -> None:
    matrix = _decomposable_matrix()
    certificate = certify_sparse_b_direct_sum(matrix)
    _data, indices, indptr = matrix.csr_arrays()
    changed = SparseBMatrix.from_dense(1.75 * matrix.to_dense())

    renewed = recertify_sparse_b_identical_support(
        changed,
        certificate,
        reference_indices=indices,
        reference_indptr=indptr,
    )

    assert renewed.components == certificate.components
    assert renewed.matrix_identity_sha256 != certificate.matrix_identity_sha256
    verify_sparse_b_direct_sum(changed, renewed)


def test_support_reuse_fails_closed_when_a_stored_edge_changes() -> None:
    matrix = _decomposable_matrix()
    certificate = certify_sparse_b_direct_sum(matrix)
    _data, indices, indptr = matrix.csr_arrays()
    changed_dense = matrix.to_dense()
    changed_dense[0, 2] = 0.25
    changed = SparseBMatrix.from_dense(changed_dense)

    with pytest.raises(SparseBDirectSumCertificateError, match="support changed"):
        recertify_sparse_b_identical_support(
            changed,
            certificate,
            reference_indices=indices,
            reference_indptr=indptr,
        )


@pytest.mark.parametrize("fixed_columns", [None, np.asarray([5], dtype=int)])
def test_certified_block_inverse_equals_global_dense_inverse(
    fixed_columns: np.ndarray | None,
) -> None:
    matrix = _decomposable_matrix()
    certificate = certify_sparse_b_direct_sum(matrix)

    blockwise = cartesian_from_internal_jacobian_direct_sum(
        matrix,
        certificate,
        rcond=1.0e-8,
        fixed_cartesian_columns=fixed_columns,
    )
    global_dense = cartesian_from_internal_jacobian(
        matrix.to_dense(),
        rcond=1.0e-8,
        fixed_cartesian_columns=fixed_columns,
    )

    np.testing.assert_allclose(blockwise, global_dense, atol=1.0e-14, rtol=1.0e-14)


def test_cartesian_coupling_collapses_certificate_to_one_component() -> None:
    matrix = SparseBMatrix.from_dense(
        np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0, 0.0],
                [0.0, 0.0, 4.0, 5.0],
            ]
        )
    )

    certificate = certify_sparse_b_direct_sum(matrix)

    assert not certificate.is_nontrivial
    assert certificate.component_count == 1
    assert certificate.components[0].row_indices == (0, 1, 2)
    assert certificate.components[0].column_indices == (0, 1, 2, 3)


@pytest.mark.parametrize("fixed_columns", [None, np.asarray([1], dtype=int)])
def test_bordered_certificate_keeps_fragment_leaves_exact(
    fixed_columns: np.ndarray | None,
) -> None:
    matrix = SparseBMatrix.from_dense(
        np.asarray(
            [
                [1.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 4.0, 0.0],
                [0.5, 0.0, 0.7, 0.0, 1.0],
            ]
        )
    )
    certificate = certify_sparse_b_direct_sum(matrix, separator_row_indices=(2,))

    assert certificate.is_nontrivial
    assert certificate.component_count == 2
    assert certificate.separator_row_indices == (2,)
    assert certificate.separator_only_column_indices == (4,)

    blockwise = cartesian_from_internal_jacobian_direct_sum(
        matrix,
        certificate,
        fixed_cartesian_columns=fixed_columns,
    )
    global_dense = cartesian_from_internal_jacobian(
        matrix.to_dense(),
        fixed_cartesian_columns=fixed_columns,
    )
    np.testing.assert_allclose(blockwise, global_dense, atol=1.0e-13, rtol=1.0e-13)


@pytest.mark.parametrize("fixed_columns", [(), (1,)])
def test_certified_sparse_operator_matches_dense_map_transpose_and_metric(
    fixed_columns: tuple[int, ...],
) -> None:
    matrix = _decomposable_matrix()
    certificate = certify_sparse_b_direct_sum(matrix)
    operator = CertifiedSparseInverseOperator(
        matrix,
        certificate,
        fixed_cartesian_columns=fixed_columns,
        relative_tolerance=1.0e-13,
    )
    dense = cartesian_from_internal_jacobian(
        matrix.to_dense(),
        fixed_cartesian_columns=np.asarray(fixed_columns, dtype=int),
    )
    internal = np.asarray((0.2, -0.4, 0.7))
    cartesian = np.asarray((0.3, -0.2, 0.8, -0.1, 0.4, -0.6, 0.5))

    np.testing.assert_allclose(operator.matvec(internal), dense @ internal, atol=2.0e-12)
    np.testing.assert_allclose(operator.rmatvec(cartesian), dense.T @ cartesian, atol=2.0e-12)
    np.testing.assert_allclose(
        operator.metric_matvec(internal),
        dense.T @ dense @ internal,
        atol=2.0e-12,
    )


def test_certified_sparse_operator_storage_is_linear_in_wilson_nonzeros() -> None:
    coordinate_count = 2000
    matrix = SparseBMatrix(
        rows=tuple(
            SparseBRow(
                size=2 * coordinate_count,
                entries=((2 * index, 1.0), (2 * index + 1, -1.0)),
            )
            for index in range(coordinate_count)
        ),
        column_count=2 * coordinate_count,
    )
    operator = CertifiedSparseInverseOperator(
        matrix,
        certify_sparse_b_direct_sum(matrix),
    )

    assert matrix.nnz == 2 * coordinate_count
    assert operator.stored_value_count == matrix.nnz + coordinate_count
    assert operator.stored_value_count < coordinate_count * 4


def test_sparse_gauge_symbolic_plan_is_reused_for_new_numeric_values() -> None:
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.1, 0.2], [-0.3, 0.4, 1.0]]
    )
    centered = coordinates - np.mean(coordinates, axis=0)
    axes = _rigid_rotation_axes(centered, 6)
    rigid = np.column_stack(
        [_rigid_mode_vector(centered, mode, axes) for mode in range(6)]
    )
    _u, _s, vh = np.linalg.svd(rigid.T, full_matrices=True)
    matrix = SparseBMatrix.from_dense(vh[6:, :])
    first = CertifiedSparseInverseOperator(
        matrix,
        certify_sparse_b_direct_sum(matrix),
        coordinates_angstrom=coordinates,
    )
    assert first.symbolic_plan is not None
    changed = SparseBMatrix.from_dense(1.25 * matrix.to_dense())
    reused = CertifiedSparseInverseOperator(
        changed,
        certify_sparse_b_direct_sum(changed),
        coordinates_angstrom=coordinates,
        preferred_rigid_gauge_columns=first.rigid_gauge_columns,
        preferred_symbolic_plan=first.symbolic_plan,
    )
    fresh = CertifiedSparseInverseOperator(
        changed,
        certify_sparse_b_direct_sum(changed),
        coordinates_angstrom=coordinates,
    )
    rhs = np.linspace(-0.2, 0.3, changed.row_count)

    assert reused.symbolic_plan is first.symbolic_plan
    np.testing.assert_allclose(reused.matvec(rhs), fresh.matvec(rhs), atol=2.0e-13)
    np.testing.assert_allclose(reused.rmatvec(np.arange(12.0)), fresh.rmatvec(np.arange(12.0)))
