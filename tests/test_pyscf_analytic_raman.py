"""Algebraic safeguards for the analytic complex TDA response derivative."""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_pyscf.raman_gradient import AnalyticTDAPolarizabilityGradient


def test_complex_bilinear_gradient_matches_a_perturbed_matrix_resolvent():
    rng = np.random.default_rng(42)
    n = 5
    matrix = rng.normal(size=(n, n)) * 0.01 + np.diag(np.linspace(0.19, 0.43, n))
    matrix = (matrix + matrix.T) / 2
    dipoles = rng.normal(size=(3, n)) * 0.2
    derivatives = rng.normal(size=(2, 3, n, n)) * 0.03
    derivatives = (derivatives + derivatives.swapaxes(-1, -2)) / 2
    dipole_derivatives = rng.normal(size=(2, 3, 3, n)) * 0.01
    z = 0.0885585 + 0.0037j

    def resolvent(mat, dip):
        vectors = np.array(
            [np.linalg.solve(mat + sign * z * np.eye(n), dip.T).T for sign in (-1, 1)]
        )
        return sum(2 * dip @ v.T for v in vectors), vectors

    alpha, vectors = resolvent(matrix, dipoles)
    gradient = AnalyticTDAPolarizabilityGradient.__new__(AnalyticTDAPolarizabilityGradient)
    gradient.mf = SimpleNamespace(mol=SimpleNamespace(natm=2))
    gradient.provider = SimpleNamespace(
        tensor=lambda **kw: alpha,
        response_vectors=vectors,
        diagnostics=[],
    )
    gradient._d1 = dipole_derivatives
    gradient.cphf_tolerance = 1e-10
    gradient._quadratic = lambda v: np.einsum("i,Axij,j->Ax", v, derivatives, v)
    value, actual = gradient.tensor_and_gradient(laser_nm=514.5, damping_hartree=0.0037)
    np.testing.assert_array_equal(value, alpha)
    h = 1e-5
    for atom in range(2):
        for axis in range(3):
            plus = resolvent(
                matrix + h * derivatives[atom, axis], dipoles + h * dipole_derivatives[atom, axis]
            )[0]
            minus = resolvent(
                matrix - h * derivatives[atom, axis], dipoles - h * dipole_derivatives[atom, axis]
            )[0]
            np.testing.assert_allclose(
                actual[atom, axis], (plus - minus) / (2 * h), atol=1e-9, rtol=2e-8
            )
    assert np.max(abs(actual.imag)) > 0.01
    assert gradient.diagnostics["nuclear_finite_differences"] is False


def test_real_quadratic_normalization_ground_subtraction_and_complex_continuation():
    matrix = np.array([[0.2, -0.06], [-0.06, 0.31]])
    gradient = AnalyticTDAPolarizabilityGradient.__new__(AnalyticTDAPolarizabilityGradient)
    gradient.mf = SimpleNamespace(
        mol=SimpleNamespace(natm=1), mo_occ=np.array([2.0, 0.0, 0.0]), mo_coeff=np.eye(3)
    )
    gradient._ground = np.array([[1.1, -3.2, 0.5]])
    weights = np.array([[1.0, 2.0, -3.0]])
    gradient.gradient = SimpleNamespace(
        grad_elec=lambda xy, singlet: (
            gradient._ground + 2 * (xy[0].ravel() @ matrix @ xy[0].ravel()) * weights
        )
    )
    vector = np.array([0.3 + 0.06j, -0.04 + 0.13j])
    np.testing.assert_allclose(
        gradient._quadratic(vector), (vector @ matrix @ vector) * weights, atol=2e-16
    )
    np.testing.assert_array_equal(gradient._quadratic(vector * 0), np.zeros((1, 3)))


def test_density_fitting_is_rejected_without_changing_the_reference():
    pyscf = pytest.importorskip("pyscf")
    mol = pyscf.gto.M(atom="H 0 0 0; H 0 0 .75", basis="sto-3g", verbose=0)
    dft = pytest.importorskip("pyscf.dft")
    mf = dft.RKS(mol).density_fit()
    original = mf.with_df
    with pytest.raises(NotImplementedError, match="not DF"):
        AnalyticTDAPolarizabilityGradient(mf)
    assert mf.with_df is original
    assert not mf.converged


def test_parallel_reference_transfer_preserves_orbitals_grid_and_response_settings():
    pyscf = pytest.importorskip("pyscf")
    dft = pytest.importorskip("pyscf.dft")
    from matrix_pyscf import raman_gradient as owner

    mol = pyscf.gto.M(atom="H 0 0 0; H 0 0 .75", basis="sto-3g", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "CAM-B3LYP"
    # This is a serialization-only fixture; no SCF or response is run.
    mf.mo_coeff = np.eye(2)
    mf.mo_occ = np.array([2.0, 0.0])
    mf.mo_energy = np.array([-0.5, 0.2])
    mf.e_tot = -1.05
    mf.converged = True
    mf.grids.level = 4
    mf.grids.coords = np.array([[0.1, 0.2, 0.3]])
    mf.grids.weights = np.array([0.4])
    mf.grids.non0tab = np.array([[0, 3]], dtype=np.uint8)
    mf.grids.screen_index = mf.grids.non0tab
    state = owner._worker_state(mf)
    owner._initialize_worker(state, np.zeros((2, 3)), 1e-10, 100, 1)
    restored = owner._worker_gradient.base._scf
    assert restored.xc == mf.xc
    assert restored.e_tot == mf.e_tot
    assert restored.grids.level == mf.grids.level
    np.testing.assert_array_equal(restored.mo_coeff, mf.mo_coeff)
    np.testing.assert_array_equal(restored.mo_occ, mf.mo_occ)
    np.testing.assert_array_equal(restored.mo_energy, mf.mo_energy)
    np.testing.assert_array_equal(restored.grids.coords, mf.grids.coords)
    np.testing.assert_array_equal(restored.grids.weights, mf.grids.weights)
    np.testing.assert_array_equal(restored.grids.non0tab, mf.grids.non0tab)
    np.testing.assert_array_equal(restored.grids.screen_index, mf.grids.screen_index)
    np.testing.assert_allclose(restored.mol.atom_coords(), mol.atom_coords(), atol=1e-14)
    assert owner._worker_shape == (1, 1)
    assert restored.converged
