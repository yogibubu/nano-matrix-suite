import numpy as np
from matrix_rovib.lam_manifold import effective_lam_manifold


def model():
    rng = np.random.default_rng(17)
    h = np.diag([0.0, 0.0, 15.0, 32.0]).astype(complex)

    def hermitian():
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        return (a + a.conj().T) / 2

    linear = np.array([hermitian() for _ in range(3)])
    q = np.zeros((3, 3, 4, 4), complex)
    for a in range(3):
        for b in range(a + 1):
            q[a, b] = q[b, a] = hermitian()
    return h, linear, q, (hermitian(), np.array([hermitian() for _ in range(3)]), q * 0.1)


def test_exact_degenerate_manifold_is_complete_and_gauge_covariant():
    h, l, q, d = model()
    base = effective_lam_manifold(h, l, q, [0])
    assert base.active_states == (0, 1)
    gauge = np.array([[1.0, 1j], [1j, 1.0]]) / np.sqrt(2)
    rotated = effective_lam_manifold(h, l, q, [0, 1], gauge=gauge)
    for J in (0, 1, 2):
        np.testing.assert_allclose(
            np.linalg.eigvalsh(base.hamiltonian(J)),
            np.linalg.eigvalsh(rotated.hamiltonian(J)),
            atol=1.0e-12,
        )


def test_effective_manifold_matches_small_rotation_full_spectrum():
    from matrix_rovib.lam_rotation import _rotational_operators

    h, l, q, _ = model()
    effective = effective_lam_manifold(h, l, q, [0, 1])
    rot = _rotational_operators(1, "Ir")
    t = 0.001
    full = np.kron(h, np.eye(3))
    for a in range(3):
        full += t * np.kron(l[a], rot[a])
        for b in range(3):
            full += t * t * np.kron(q[a, b], rot[a] @ rot[b])
    np.testing.assert_allclose(
        np.linalg.eigvalsh(effective.hamiltonian(1, scale=t)),
        np.linalg.eigvalsh(full)[:6],
        atol=1.0e-8,
    )


def test_quasidegenerate_matrix_derivative_avoids_internal_small_denominators():
    h, l, q, d = model()
    h[1, 1] = 0.003
    result = effective_lam_manifold(h, l, q, [0, 1], directions=[d])
    matrix = result.hamiltonian(1, scale=0.1)
    values, u = np.linalg.eigh(matrix)
    analytic = np.real(
        np.sum(u.conj() * (result.hamiltonian(1, scale=0.1, derivative=0) @ u), axis=0)
    )
    step = 1.0e-6
    plus = effective_lam_manifold(
        h + step * d[0], l + step * d[1], q + step * d[2], [0, 1]
    ).hamiltonian(1, scale=0.1)
    minus = effective_lam_manifold(
        h - step * d[0], l - step * d[1], q - step * d[2], [0, 1]
    ).hamiltonian(1, scale=0.1)
    np.testing.assert_allclose(
        analytic,
        (np.linalg.eigvalsh(plus) - np.linalg.eigvalsh(minus)) / (2 * step),
        rtol=1.0e-5,
        atol=1.0e-6,
    )


def test_native_manifold_projection_is_exported_by_global_fit():
    from pathlib import Path
    import runpy
    from matrix_rovib import fit_global_lam_spectra

    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    request["rotational_observables"] = [dict(system="a", active_states=[0, 1])]
    result = fit_global_lam_spectra(systems, request)
    assert result["success"]
    record = result["manifold_observables"][0]
    assert record["schema"] == "matrix.lock.lam_effective_manifold.v1"
    assert record["system"] == "a"
