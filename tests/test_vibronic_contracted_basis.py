import numpy as np
import pytest
from scipy.linalg import block_diag
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct


@pytest.mark.parametrize('complex_values',[False,True])
def test_contracted_product_matches_explicit_embedding(complex_values):
    rng=np.random.default_rng(9524)
    u=rng.normal(size=(9,6))
    if complex_values:u=u+1j*rng.normal(size=u.shape)
    u=np.linalg.qr(u)[0]
    basis=ContractedModeProduct(np.arange(6)*100.,u,np.arange(4)*180.,650.)
    b=block_diag(*[u[:,:count] for count in basis.counts])
    a=rng.normal(size=(36,36))
    if complex_values:a=a+1j*rng.normal(size=a.shape)
    a=(a+a.conj().T)/2
    np.testing.assert_allclose(basis.project_matrix(a),b.conj().T@a@b,atol=1e-14)
    c=rng.normal(size=(basis.size,3))+1j*rng.normal(size=(basis.size,3))
    np.testing.assert_allclose(basis.lift(c),b@c,atol=1e-14)
    np.testing.assert_allclose(basis.project(basis.lift(c)),c,atol=1e-14)
    assert not basis.diagnostics['potential_modified']


def test_contraction_budgets_and_orthogonality():
    with pytest.raises(MemoryError):ContractedModeProduct(np.arange(3),np.eye(3),[0,1],10,maximum_states=2)
    with pytest.raises(ValueError):ContractedModeProduct(np.arange(3),np.ones((3,3)),[0,1],10)


def test_contracted_quadrature_matches_full_native_projection():
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    rng=np.random.default_rng(118)
    u=np.linalg.qr(rng.normal(size=(5,5))+1j*rng.normal(size=(5,5)))[0]
    f=np.linalg.qr(rng.normal(size=(7,5)))[0].T
    extra=np.linalg.qr(rng.normal(size=(4,3)))[0].T
    energies=np.arange(5)*100.+50.;extra_e=np.arange(3)*180.+30.
    hcore=(u*energies)@u.conj().T
    operator=NativeTensorQuadratureOperator(np.arange(5)[:,None],[f],np.zeros(7),reference=hcore)
    core_functions=operator.evaluate_grid(u).T
    np.testing.assert_allclose(core_functions,u.T@f,atol=2e-15)
    residual=rng.normal(size=(7,4))
    full_functions=np.column_stack([(f[b,:,None]*extra[n,None,:]).ravel() for n in range(3) for b in range(5)])
    matrix=block_diag(*[hcore+value*np.eye(5) for value in extra_e])
    matrix+=full_functions.T@(residual.ravel()[:,None]*full_functions)
    basis=ContractedModeProduct(energies,u,extra_e,650.)
    np.testing.assert_allclose(basis.project_quadrature(core_functions,extra,residual),
                               basis.project_matrix(matrix),atol=3e-13)
    np.testing.assert_allclose(operator@u,hcore@u,atol=1e-13)
