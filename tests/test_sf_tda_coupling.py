import numpy as np

from matrix_gfn2 import (
    PairPackedSFTDAContribution,
    PairPackedSFTDADerivativeKernel,
    SFTDAResult,
    sf_tda_interstate_coupling,
    sf_tda_subspace_derivative,
)


def _result(matrix):
    energies, vectors = np.linalg.eigh(np.asarray(matrix, dtype=float))
    return SFTDAResult(energies, vectors.T, np.zeros(len(energies)), 1, True)


def _kernel(first):
    derivative = np.asarray(first, dtype=float)
    dimension, size, _ = derivative.shape
    names = ("ao", "scc_multipole", "embedding", "orbital_adjoint")
    return PairPackedSFTDADerivativeKernel(
        dimension,
        size,
        tuple(
            PairPackedSFTDAContribution(
                name,
                lambda direction, scale=0.25: scale
                * np.einsum("q,qij->ij", direction, derivative),
                lambda left, right, scale=0.25: scale
                * np.einsum("i,qij,j->q", left, derivative, right),
                lambda root, direction: np.zeros(dimension),
            )
            for name in names
        ),
    )


def test_interstate_coupling_matches_finite_difference_of_eigenvectors():
    coordinate = 0.27
    coupling = 0.13
    slope = 0.8
    matrix = np.asarray(((slope * coordinate, coupling), (coupling, -slope * coordinate)))
    first = np.asarray((((slope, 0.0), (0.0, -slope)),))
    result = _result(matrix)
    analytic = sf_tda_interstate_coupling(
        result, _kernel(first), 0, 1, reference_amplitudes=result.amplitudes
    )

    step = 1.0e-6
    displaced = []
    for shift in (-step, step):
        value = _result(matrix + shift * first[0]).amplitudes[1].copy()
        if np.dot(value, result.amplitudes[1]) < 0.0:
            value *= -1.0
        displaced.append(value)
    numerical = float(
        np.dot(result.amplitudes[0], (displaced[1] - displaced[0]) / (2.0 * step))
    )
    assert analytic.resolved
    np.testing.assert_allclose(
        analytic.derivative_coupling_per_bohr, (numerical,), atol=2.0e-10, rtol=2.0e-9
    )


def test_reversing_states_reverses_derivative_coupling():
    matrix = np.asarray(((0.2, 0.04), (0.04, 0.6)))
    first = np.asarray((((0.3, -0.07), (-0.07, -0.1)),))
    result = _result(matrix)
    forward = sf_tda_interstate_coupling(result, _kernel(first), 0, 1)
    reverse = sf_tda_interstate_coupling(result, _kernel(first), 1, 0)
    np.testing.assert_allclose(
        forward.interstate_numerator_hartree_per_bohr,
        reverse.interstate_numerator_hartree_per_bohr,
    )
    np.testing.assert_allclose(
        forward.derivative_coupling_per_bohr,
        -reverse.derivative_coupling_per_bohr,
    )


def test_degenerate_pair_returns_regular_numerator_and_subspace_derivative():
    result = SFTDAResult(
        np.asarray((0.5, 0.5 + 1.0e-10)),
        np.eye(2),
        np.zeros(2),
        1,
        True,
    )
    first = np.asarray(
        (
            ((0.2, 0.03), (0.03, -0.1)),
            ((-0.04, 0.07), (0.07, 0.08)),
        )
    )
    kernel = _kernel(first)
    pair = sf_tda_interstate_coupling(result, kernel, 0, 1)
    assert not pair.resolved
    assert pair.derivative_coupling_per_bohr is None
    np.testing.assert_allclose(pair.interstate_numerator_hartree_per_bohr, first[:, 0, 1])

    subspace = sf_tda_subspace_derivative(result, kernel, (0, 1))
    np.testing.assert_allclose(subspace.derivative_matrices_hartree_per_bohr, first)


def test_reference_phase_removes_arbitrary_root_signs():
    matrix = np.asarray(((0.1, 0.02), (0.02, 0.8)))
    first = np.asarray((((0.2, 0.05), (0.05, -0.3)),))
    reference = _result(matrix)
    flipped = SFTDAResult(
        reference.excitation_energies_hartree,
        np.asarray((-reference.amplitudes[0], reference.amplitudes[1])),
        reference.residual_norms,
        1,
        True,
    )
    expected = sf_tda_interstate_coupling(
        reference, _kernel(first), 0, 1, reference_amplitudes=reference.amplitudes
    )
    actual = sf_tda_interstate_coupling(
        flipped, _kernel(first), 0, 1, reference_amplitudes=reference.amplitudes
    )
    np.testing.assert_allclose(
        actual.interstate_numerator_hartree_per_bohr,
        expected.interstate_numerator_hartree_per_bohr,
    )
    np.testing.assert_allclose(
        actual.derivative_coupling_per_bohr, expected.derivative_coupling_per_bohr
    )


def test_molecular_interstate_vector_is_rigid_motion_invariant():
    from matrix_gfn2 import GFN2Calculator

    atoms = ("C", "C", "H", "H", "H", "H")
    coordinates = np.asarray(
        (
            (-0.67, 0.04, 0.02),
            (0.67, -0.02, 0.05),
            (-1.23, 0.93, 0.08),
            (-1.23, -0.93, -0.02),
            (1.23, 0.07, 0.93),
            (1.23, -0.03, -0.93),
        )
    )
    result = GFN2Calculator(atoms, multiplicity=3).evaluate_sf_tda_coupling(
        coordinates, state_i=0, state_j=1, roots=6
    )
    vector = result.interstate_numerator_hartree_per_bohr
    np.testing.assert_allclose(np.sum(vector, axis=0), 0.0, atol=2.0e-12)
    centered = coordinates - np.mean(coordinates, axis=0)
    np.testing.assert_allclose(
        np.sum(np.cross(centered, vector), axis=0), 0.0, atol=4.0e-11
    )
