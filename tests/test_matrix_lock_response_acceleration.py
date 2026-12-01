import numpy as np
from matrix_numerics.sternheimer import DeflatedResponseSolver


def test_preconditioned_response_matches_exact_and_reuses_rhs():
    rng = np.random.default_rng(177)
    n = 48
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    energies = np.r_[0.0, np.geomspace(0.01, 10000.0, n - 1)]
    h = (q * energies) @ q.T
    rhs = rng.normal(size=n)
    rhs -= q[:, 0] * np.dot(q[:, 0], rhs)
    solver = DeflatedResponseSolver(lambda x: h @ x, np.diag(h), energies, q, 0.0, [0])
    got = solver.solve(rhs, key="p")
    expected = q[:, 1:] @ ((q[:, 1:].T @ rhs) / energies[1:])
    np.testing.assert_allclose(got, expected, rtol=1.0e-8, atol=1.0e-8)
    assert solver.counts["iterations"] <= 2
    repeated = solver.solve(rhs, key="p")
    np.testing.assert_allclose(repeated, got)
    assert solver.counts["warm_starts"] == 1


def test_partial_spectral_preconditioner_and_degenerate_nullspace():
    rng = np.random.default_rng(55)
    q, _ = np.linalg.qr(rng.normal(size=(18, 18)))
    energies = np.r_[0.0, 0.0, np.arange(1.0, 17.0)]
    h = (q * energies) @ q.T
    solver = DeflatedResponseSolver(
        lambda x: h @ x, np.diag(h), energies[:6], q[:, :6], 0.0, [0, 1]
    )
    rhs = rng.normal(size=18)
    rhs -= q[:, :2] @ (q[:, :2].T @ rhs)
    got = solver.solve(rhs)
    np.testing.assert_allclose(h @ got, rhs, atol=1.0e-9)
    np.testing.assert_allclose(q[:, :2].T @ got, 0.0, atol=1.0e-12)
