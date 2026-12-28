import numpy as np
import pytest

from matrix_trinity.pyscf_iterative_response import PySCFIterativePolarizability


def test_iterative_response_has_both_branches_and_the_singlet_factor(monkeypatch):
    from matrix_pyscf import tda_operator

    energies = np.array([0.15, 0.31, 0.45])
    dipoles = np.array([[0.2, -0.3, 0.1], [0.4, 0.2, -0.1], [0.0, 0.1, 0.3]])
    monkeypatch.setattr(
        tda_operator,
        "restricted_tda_operator",
        lambda mf, **kw: (lambda v: energies * v, energies, dipoles, {}),
    )
    provider = PySCFIterativePolarizability(object(), tolerance=1e-11)
    z = 45.5633525 / 514.5 + 0.0037j
    expected = sum(
        2 * np.outer(d, d) * (1 / (e - z) + 1 / (e + z))
        for e, d in zip(energies, dipoles.T, strict=True)
    )
    tensor = provider.tensor(laser_nm=514.5, damping_hartree=0.0037)
    np.testing.assert_allclose(tensor, expected, atol=1e-13, rtol=1e-13)
    assert len(provider.diagnostics) == 6
    assert max(r["relative_residual"] for r in provider.diagnostics) < 1e-11


def test_failed_iterative_response_is_not_returned(monkeypatch):
    from matrix_pyscf import tda_operator

    matrix = np.array([[0.2, 0.06, 0.01], [0.06, 0.3, -0.04], [0.01, -0.04, 0.4]])
    monkeypatch.setattr(
        tda_operator,
        "restricted_tda_operator",
        lambda mf, **kw: (lambda v: matrix @ v, matrix.diagonal(), np.eye(3), {}),
    )
    provider = PySCFIterativePolarizability(object(), tolerance=1e-13, restart=1, max_cycles=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        provider.tensor(laser_nm=514.5, damping_hartree=0.0037)


def test_ritz_preconditioning_preserves_both_full_space_responses(monkeypatch):
    from matrix_pyscf import tda_operator
    rng = np.random.default_rng(216)
    u, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    eigenvalues = np.r_[.088, .09, .092, np.linspace(.15, 1.1, 21)]
    a = (u * eigenvalues) @ u.T
    dipoles = rng.normal(size=(3, 24))
    monkeypatch.setattr(tda_operator, 'restricted_tda_operator',
                        lambda mf, **kw: (lambda x: a @ x, np.diag(a), dipoles, {}))
    old = PySCFIterativePolarizability(object(), tolerance=1e-11)
    new = PySCFIterativePolarizability(object(), tolerance=1e-11,
                                     ritz_energies=eigenvalues[:3],ritz_vectors=u[:,:3])
    settings = dict(laser_nm=514.5, damping_hartree=.0037)
    expected = old.tensor(**settings)
    np.testing.assert_allclose(new.tensor(**settings), expected, atol=1e-8, rtol=1e-10)
    assert max(x['relative_residual'] for x in new.diagnostics) < 1e-11
    assert new.metadata['preconditioner_ritz_rank'] == 3
    assert sum(x['iterations'] for x in new.diagnostics) < sum(x['iterations'] for x in old.diagnostics)
    # The physical response still includes all 24 eigenmodes.
    assert new.response_vectors.shape == (2, 3, 24)


def test_approximate_ritz_vectors_do_not_change_the_accepted_response(monkeypatch):
    from matrix_pyscf import tda_operator
    rng = np.random.default_rng(219)
    a = rng.normal(size=(15,15));a = a @ a.T / 20 + .1*np.eye(15)
    energies,u = np.linalg.eigh(a)
    approximate,_ = np.linalg.qr(u[:,:3]+rng.normal(size=(15,3))*.01)
    dipoles = rng.normal(size=(3,15))
    monkeypatch.setattr(tda_operator,'restricted_tda_operator',
                        lambda mf,**kw:(lambda x:a@x,np.diag(a),dipoles,{}))
    new = PySCFIterativePolarizability(object(),tolerance=1e-11,
                                     ritz_energies=energies[:3]+.001,ritz_vectors=approximate)
    z=45.5633525/514.5+.0037j
    exact=2*sum(dipoles@np.linalg.solve(a+s*z*np.eye(15),dipoles.T) for s in (-1,1))
    np.testing.assert_allclose(new.tensor(laser_nm=514.5,damping_hartree=.0037),exact,rtol=1e-10,atol=1e-8)


def test_cached_response_must_pass_the_unmodified_native_operator(monkeypatch):
    from matrix_pyscf import tda_operator
    energies = np.array([.2, .3, .4])
    def changed(v):
        return (energies+.01)*v
    changed.reference_apply = lambda v: energies*v
    monkeypatch.setattr(tda_operator, 'restricted_tda_operator',
        lambda mf, **kw: (changed, energies, np.eye(3), {}))
    model = PySCFIterativePolarizability(object(), tolerance=1e-11)
    with pytest.raises(RuntimeError, match='did not converge'):
        model.tensor(laser_nm=514.5, damping_hartree=.0037)


def test_saved_full_response_vectors_are_reused_without_iterations(monkeypatch):
    from matrix_pyscf import tda_operator
    energies = np.array([.2, .3, .4])
    dipoles = np.eye(3)
    monkeypatch.setattr(tda_operator, 'restricted_tda_operator',
        lambda mf, **kw: (lambda v: energies*v, energies, dipoles, {}))
    z = 45.5633525/514.5+.0037j
    initial = np.asarray([[rhs/(energies+s*z) for rhs in dipoles] for s in (-1,1)])
    model = PySCFIterativePolarizability(object(), tolerance=1e-11,
                                       initial_response_vectors=initial)
    actual = model.tensor(laser_nm=514.5, damping_hartree=.0037)
    expected = 2*sum(dipoles@vectors.T for vectors in initial)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    assert sum(x['iterations'] for x in model.diagnostics) == 0
