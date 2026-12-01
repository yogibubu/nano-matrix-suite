import numpy as np
import pytest
from matrix_rovib.lam_k_contraction import solve_k_contracted
from matrix_rovib.lam_rotation import LAMBasis
from matrix_rovib.lam_response import moving_ritz_derivatives, apply_factors


@pytest.mark.parametrize("seed", [17, 211])
def test_analytic_moving_k_response_matches_full_resolve(seed):
    rng = np.random.default_rng(seed)
    n = 5
    J = 1

    def symmetric(size):
        a = rng.normal(size=(size, size))
        return (a + a.T) / 2

    a = np.diag(np.arange(n) * 7.0) + symmetric(n)
    b = symmetric(n)
    r = symmetric(3)
    d = symmetric(n)
    basis = LAMBasis(
        energies_MHz=np.arange(n) * 7.0,
        vectors=np.eye(n),
        momentum_operators=(),
        hamiltonian_MHz=None,
        diagonalizer_backend="numpy",
        symmetry_sectors=(0,) * n,
        sector_state_indices=tuple(range(n)),
    )

    def factors(x):
        return ((a + x * d, np.eye(3)), (b, r))

    def solve(x):
        return solve_k_contracted(basis, J, factors(x), states_per_k=2)

    center = solve(0.0)
    energies, vectors = center[:2]
    analytic = moving_ritz_derivatives(
        center[-1], factors(0.0), ((d, np.eye(3)),), energies, vectors
    )
    step = 1.0e-5
    finite = (solve(step)[0] - solve(-step)[0]) / (2 * step)
    np.testing.assert_allclose(analytic, finite, rtol=1.0e-6, atol=1.0e-7)
    direct = np.real(
        np.sum(vectors.conj() * apply_factors(((d, np.eye(3)),), vectors, n, 3), axis=0)
    )
    assert np.max(abs(analytic - direct)) > 1.0e-4


def test_native_moving_surface_and_k_jacobian(tmp_path):
    from matrix_rovib import LAMRotationSurface, solve_lam_rotation, fit_lam_assigned_spectrum

    q = np.arange(13) * 2 * np.pi / 13
    n = len(q)
    rho = np.zeros((n, 3, 1))
    rho[:, 0, 0] = 0.18
    rotation = np.broadcast_to(np.diag([120.0, 90.0, 60.0]), (n, 3, 3)).copy()
    rotation[:, 0, 0] += 12 * np.cos(q)
    rotation[:, 0, 1] = rotation[:, 1, 0] = 4 * np.sin(q)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=120 * (1 - np.cos(q)) + 15 * np.sin(2 * q),
        F_MHz=np.full((n, 1, 1), 80.0),
        rho=rho,
        R_MHz=rotation,
        periodic=(True,),
    )
    truth = solve_lam_rotation(
        surface, j_values=(0, 1, 2), lam_state_count=5, k_contraction_states=2
    )
    observations = [
        dict(
            frequency_MHz=float(truth.blocks[J].energies_MHz[k] - truth.blocks[0].energies_MHz[0]),
            uncertainty_MHz=1.0,
            lower=dict(J=0, reference_index=0),
            upper=dict(J=J, reference_index=k),
        )
        for J in (1, 2)
        for k in (0, 1, 2)
    ]
    request = dict(
        schema="matrix.lock.lam_spectral_fit.v1",
        lam_states=5,
        variables=[dict(path="potential.scale", initial=1.0, scale=1.0)],
        observations=observations,
        options=dict(
            max_nfev=1,
            k_contraction_states=2,
            basis_response_states=8,
            linearization_path=str(tmp_path / "analytic.npz"),
            jacobian_scheme="analytic",
        ),
    )
    a = fit_lam_assigned_spectrum(surface, request).to_dict()
    request["options"].update(
        jacobian_scheme="central", linearization_path=str(tmp_path / "finite.npz")
    )
    b = fit_lam_assigned_spectrum(surface, request).to_dict()
    with np.load(a["linearization"]["path"]) as av, np.load(b["linearization"]["path"]) as bv:
        np.testing.assert_allclose(av["jacobian"], bv["jacobian"], rtol=3.0e-4, atol=2.0e-4)


def test_nonabelian_closed_span_response_is_projector_derivative():
    from types import SimpleNamespace
    from matrix_rovib.lam_response import _closed_span_response

    permutations = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))
    operations = []
    for perm in permutations:
        matrix = np.zeros((3, 3))
        matrix[list(perm), np.arange(3)] = 1.0
        operations.append(np.kron(matrix, np.eye(3)))
    action = SimpleNamespace(operations=operations, generator_indices=(1, 3))
    value = np.array([1.0, 0.2j, 0.3])
    value /= np.linalg.norm(value)
    direction = np.array([0.2, 0.4, -0.1j])
    direction -= value * np.vdot(value, direction)
    seed = np.array([1.0, 0.0, 0.0])
    raw = np.kron(seed, value)[:, None]
    draw = np.kron(seed, direction)[:, None]
    q, dq = _closed_span_response(raw, draw, action)
    actual = dq @ q.conj().T + q @ dq.conj().T
    expected = np.kron(
        np.eye(3), np.outer(direction, value.conj()) + np.outer(value, direction.conj())
    )
    assert q.shape == (9, 3)
    np.testing.assert_allclose(actual, expected, atol=1.0e-12)
