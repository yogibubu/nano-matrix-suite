import numpy as np

from matrix_gfn2 import (
    GFN2Calculator,
    PairPackedSFTDAContribution,
    PairPackedSFTDADerivativeKernel,
    PairPackedSFTDAFusedActions,
    SFTDADirectionalHessianResult,
    SFTDAHessianOperator,
    SFTDAResult,
    SparseSymmetricMatrix,
)


class _DenseOperator:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)
        self.size = self.matrix.shape[0]

    def apply(self, vector):
        return self.matrix @ vector


def _problem():
    matrix = np.asarray(
        ((0.41, 0.037, -0.012), (0.037, 0.67, 0.026), (-0.012, 0.026, 0.93))
    )
    first = np.asarray(
        (
            ((0.031, 0.008, -0.004), (0.008, -0.014, 0.006), (-0.004, 0.006, 0.009)),
            ((-0.018, 0.005, 0.007), (0.005, 0.022, -0.003), (0.007, -0.003, 0.013)),
            ((0.011, -0.006, 0.002), (-0.006, 0.017, 0.004), (0.002, 0.004, -0.021)),
        )
    )
    second = np.zeros((3, 3, 3, 3))
    seeds = (
        ((0, 0, 0.006), (1, 1, -0.003), (0, 1, 0.002)),
        ((0, 0, -0.002), (2, 2, 0.004), (0, 2, -0.001)),
        ((1, 1, 0.005), (2, 2, -0.002), (1, 2, 0.0015)),
        ((0, 0, 0.003), (1, 1, 0.002), (0, 1, -0.001)),
        ((0, 0, -0.001), (2, 2, 0.003), (0, 2, 0.0007)),
        ((1, 1, -0.004), (2, 2, 0.006), (1, 2, -0.0012)),
    )
    for entries, (left, right) in zip(
        seeds, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)), strict=True
    ):
        block = np.zeros((3, 3))
        for row, column, value in entries:
            block[row, column] = value
            block[column, row] = value
        second[left, right] = block
        second[right, left] = block
    energies, vectors = np.linalg.eigh(matrix)
    result = SFTDAResult(
        energies,
        vectors.T,
        np.zeros(3),
        iterations=1,
        converged=True,
    )
    return matrix, first, second, result


def test_sf_tda_analytic_hessian_matches_finite_difference_of_root_gradient():
    matrix, first, second, result = _problem()

    def second_action(direction):
        return np.einsum("qvij,v->qij", second, direction, optimize=True)

    operator = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        first,
        second_action,
        root=0,
        response_tolerance=1.0e-13,
    )
    analytic = operator.materialize(symmetrize=False)

    def gradient(coordinates):
        displaced = matrix + np.einsum("q,qij->ij", coordinates, first)
        displaced += 0.5 * np.einsum(
            "q,v,qvij->ij", coordinates, coordinates, second, optimize=True
        )
        _, eigenvectors = np.linalg.eigh(displaced)
        root = eigenvectors[:, 0]
        derivative = first + np.einsum("v,qvij->qij", coordinates, second)
        return np.einsum("i,qij,j->q", root, derivative, root, optimize=True)

    step = 2.0e-5
    numerical = np.empty((3, 3))
    for column in range(3):
        direction = np.zeros(3)
        direction[column] = step
        numerical[:, column] = (gradient(direction) - gradient(-direction)) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=3.0e-10, rtol=2.0e-8)
    np.testing.assert_allclose(analytic, analytic.T, atol=3.0e-12)


def test_sf_tda_hessian_adds_ground_state_action_without_dense_storage():
    matrix, first, second, result = _problem()
    ground = np.diag((0.3, 0.4, 0.5))

    class _Ground:
        shape = (3, 3)

        @staticmethod
        def matvec(vector):
            return ground @ vector

    operator = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        first,
        lambda direction: np.einsum("qvij,v->qij", second, direction),
        ground_state_hessian_operator=_Ground(),
    )
    direction = np.asarray((0.2, -0.7, 0.1))
    directional = operator.directional_result(direction)
    assert isinstance(directional, SFTDADirectionalHessianResult)
    np.testing.assert_allclose(
        directional.total_hessian_vector_hartree_per_bohr2,
        directional.excitation_hessian_vector_hartree_per_bohr2 + ground @ direction,
    )
    assert abs(np.dot(result.amplitudes[0], directional.amplitude_response)) < 2.0e-13
    assert directional.response_residual_norm < 1.0e-11

    basis, _ = np.linalg.qr(np.asarray(((1.0, 0.0), (0.2, 0.9), (0.0, 0.3))))
    projected = operator.project(basis)
    reduced = projected.materialize()
    expected = basis.T @ operator.materialize() @ basis
    np.testing.assert_allclose(reduced, expected, atol=3.0e-12)


def test_sf_tda_hessian_accepts_natom_component_derivative_layout():
    matrix, first, second, result = _problem()
    operator = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        first.reshape(1, 3, 3, 3),
        lambda direction: np.einsum("qvij,v->qij", second, direction).reshape(1, 3, 3, 3),
    )
    assert operator.shape == (3, 3)
    assert np.all(np.isfinite(operator.matvec(np.asarray((0.1, 0.2, -0.3)))))


def test_sf_tda_hessian_rejects_unresolved_state_specific_root():
    matrix, first, second, result = _problem()
    near_degenerate = SFTDAResult(
        np.asarray((result.excitation_energies_hartree[0], result.excitation_energies_hartree[0] + 1.0e-9)),
        result.amplitudes[:2],
        np.zeros(2),
        iterations=1,
        converged=True,
    )
    with np.testing.assert_raises_regex(ValueError, "root degeneracy"):
        SFTDAHessianOperator(
            _DenseOperator(matrix),
            near_degenerate,
            first,
            lambda direction: np.einsum("qvij,v->qij", second, direction),
        )


def test_pair_packed_derivative_kernel_fuses_required_physical_terms():
    matrix, first, second, result = _problem()
    names = ("ao", "scc_multipole", "embedding", "orbital_adjoint")
    contributions = tuple(
        PairPackedSFTDAContribution(
            name,
            lambda direction, scale=0.25: scale
            * np.einsum("q,qij->ij", direction, first),
            lambda left, right, scale=0.25: scale
            * np.einsum("i,qij,j->q", left, first, right),
            lambda root, direction, scale=0.25: scale
            * np.einsum(
                "i,qvij,v,j->q", root, second, direction, root, optimize=True
            ),
        )
        for name in names
    )
    kernel = PairPackedSFTDADerivativeKernel(3, 3, contributions)
    sparse = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        None,
        None,
        derivative_kernel=kernel,
        response_tolerance=1.0e-13,
    )
    dense = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        first,
        lambda direction: np.einsum("qvij,v->qij", second, direction),
        response_tolerance=1.0e-13,
    )
    np.testing.assert_allclose(sparse.materialize(), dense.materialize(), atol=3.0e-12)


def test_pair_packed_fused_actions_match_contribution_fallback():
    matrix, first, second, result = _problem()
    names = ("ao", "scc_multipole", "embedding", "orbital_adjoint")
    contributions = tuple(
        PairPackedSFTDAContribution(
            name,
            lambda direction, scale=0.25: scale
            * np.einsum("q,qij->ij", direction, first),
            lambda left, right, scale=0.25: scale
            * np.einsum("i,qij,j->q", left, first, right),
            lambda root, direction, scale=0.25: scale
            * np.einsum(
                "i,qvij,v,j->q", root, second, direction, root, optimize=True
            ),
        )
        for name in names
    )
    fused = PairPackedSFTDAFusedActions(
        lambda direction: np.einsum("q,qij->ij", direction, first),
        lambda root, response, direction: (
            np.einsum(
                "i,qvij,v,j->q", root, second, direction, root, optimize=True
            ),
            np.einsum("i,qij,j->q", root, first, response, optimize=True),
        ),
    )
    fallback_kernel = PairPackedSFTDADerivativeKernel(3, 3, contributions)
    fused_kernel = PairPackedSFTDADerivativeKernel(
        3, 3, contributions, fused_actions=fused
    )
    fallback = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        None,
        None,
        derivative_kernel=fallback_kernel,
        response_tolerance=1.0e-13,
    )
    optimized = SFTDAHessianOperator(
        _DenseOperator(matrix),
        result,
        None,
        None,
        derivative_kernel=fused_kernel,
        response_tolerance=1.0e-13,
    )
    np.testing.assert_allclose(
        optimized.materialize(), fallback.materialize(), atol=3.0e-12
    )


def test_pair_packed_derivative_kernel_requires_all_physical_terms():
    zero = PairPackedSFTDAContribution(
        "ao",
        lambda direction: np.zeros((2, 2)),
        lambda left, right: np.zeros(3),
        lambda root, direction: np.zeros(3),
    )
    with np.testing.assert_raises_regex(ValueError, "embedding"):
        PairPackedSFTDADerivativeKernel(3, 2, (zero,))


def test_sf_tda_response_uses_shifted_diagonal_preconditioning():
    size = 64
    diagonal = np.linspace(0.4, 2.0, size)
    matrix = np.diag(diagonal)

    class _DiagonalOperator(_DenseOperator):
        diagonal_hartree = diagonal

    root = np.zeros(size)
    root[0] = 1.0
    result = SFTDAResult(
        np.asarray((diagonal[0],)),
        root[None, :],
        np.zeros(1),
        iterations=1,
        converged=True,
    )
    rng = np.random.default_rng(1403)
    derivative = rng.normal(scale=1.0e-3, size=(1, size, size))
    derivative = 0.5 * (derivative + derivative.swapaxes(-1, -2))
    second = lambda direction: np.zeros_like(derivative)
    plain = SFTDAHessianOperator(
        _DiagonalOperator(matrix),
        result,
        derivative,
        second,
        response_deflation_roots=0,
        response_diagonal_preconditioning=False,
        response_tolerance=1.0e-12,
    )
    preconditioned = SFTDAHessianOperator(
        _DiagonalOperator(matrix),
        result,
        derivative,
        second,
        response_deflation_roots=0,
        response_diagonal_preconditioning=True,
        response_tolerance=1.0e-12,
    )
    direction = np.ones(1)
    reference, _, plain_iterations = plain.amplitude_directional_response(direction)
    response, residual, preconditioned_iterations = (
        preconditioned.amplitude_directional_response(direction)
    )
    np.testing.assert_allclose(response, reference, atol=2.0e-11, rtol=1.0e-9)
    assert residual < 1.0e-12
    assert preconditioned_iterations == 1
    assert preconditioned_iterations < plain_iterations


def test_directional_ao_response_stays_pair_packed_with_embedding():
    calculator = GFN2Calculator(
        ("H", "H"),
        temperature_kelvin=0.0,
        point_charges_electron=(0.15, -0.07),
        point_charge_coordinates_angstrom=np.asarray(
            ((2.7, 0.4, -0.2), (-2.1, 0.3, 0.5))
        ),
    )
    evaluated = calculator.evaluate(
        np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))),
        retain_orbitals=True,
        compute_bond_orders=False,
    )
    state = evaluated.orbital_state
    assert state is not None
    context = calculator._prepare_density_response_gradient_context(state)
    direction = np.asarray(((0.03, -0.02, 0.01), (-0.01, 0.04, -0.02)))
    overlap, fock = calculator._ground_state_directional_derivative_matrices_sparse(
        state, direction, context=context
    )
    assert isinstance(overlap, SparseSymmetricMatrix)
    assert isinstance(fock, SparseSymmetricMatrix)
    assert overlap.rows is fock.rows
    assert overlap.columns is fock.columns
    dense_overlap, dense_fock = calculator._ground_state_directional_derivative_matrices(
        state, direction, context=context
    )
    np.testing.assert_allclose(overlap.to_dense(), dense_overlap)
    np.testing.assert_allclose(fock.to_dense(), dense_fock)
    assert np.all(np.isfinite(fock.values))
