"""Response covariance and the exact low-rank resolvent."""
import numpy as np
import pytest
from matrix_gfn2.invariant_stda import (
    HARTREE_EV,DiagonalLowRankTDA,degeneracy_averaged_shift,
)


def test_woodbury_response_matches_independent_positive_pole_sum():
    rng=np.random.default_rng(23)
    model=DiagonalLowRankTDA([.2,.3,.5,.7],rng.normal(size=(4,2))*.1,rng.normal(size=(4,3)))
    grid=np.array([0.,.1,.3,.8])
    np.testing.assert_allclose(model.polarizability(grid,.01),model.to_dense().solve().polarizability(grid,.01),atol=2e-11,rtol=2e-13)
    assert np.linalg.eigvalsh(model.polarizability(grid[1:],.01).imag).min()>-1e-12


def test_shift_preserves_nondegenerate_native_formula():
    exchange=np.array([.001,.002,.003,.004])
    result=degeneracy_averaged_shift(exchange,[-.3,-.2],[.1,.2])
    np.testing.assert_allclose(result,(.5/HARTREE_EV)/(1+(exchange/(.1/HARTREE_EV))**4))


def test_complete_degenerate_product_space_is_rotation_covariant():
    rng=np.random.default_rng(718)
    occupied=np.array([-.3,-.3,-.5]);virtual=np.array([.1,.1])
    rotation=np.eye(3);rotation[:2,:2]=np.linalg.qr(rng.normal(size=(2,2)))[0]
    vrotation=np.linalg.qr(rng.normal(size=(2,2)))[0]
    transformation=np.kron(rotation,vrotation)
    factors=rng.normal(size=(6,3))*.04;dipoles=rng.normal(size=(6,3))
    rotated=transformation.T@factors
    before_shift=degeneracy_averaged_shift(np.sum(factors**2,axis=1),occupied,virtual)
    after_shift=degeneracy_averaged_shift(np.sum(rotated**2,axis=1),occupied,virtual)
    gaps=(virtual[None,:]-occupied[:,None]).ravel()
    before=DiagonalLowRankTDA(gaps+before_shift,np.sqrt(2)*factors,dipoles)
    after=DiagonalLowRankTDA(gaps+after_shift,np.sqrt(2)*rotated,transformation.T@dipoles)
    np.testing.assert_allclose(before.polarizability([.05,.2,.6],.01),after.polarizability([.05,.2,.6],.01),atol=2e-11,rtol=2e-13)


def test_nonpositive_reference_and_incomplete_product_are_rejected():
    with pytest.raises(ValueError,match='positive'):
        DiagonalLowRankTDA([0.],[[1.]],[[1.,0.,0.]])
    with pytest.raises(ValueError,match='rectangle'):
        degeneracy_averaged_shift([.1],[-.3,-.2],[.1])


def test_full_subspace_shift_has_a_smooth_directional_derivative():
    from matrix_gfn2.invariant_stda import subspace_average_shift
    rng=np.random.default_rng(106)
    q=rng.normal(size=(6,3))*.03;dq=rng.normal(size=(6,3))*.02
    h=1e-5
    derivative=(subspace_average_shift(np.sum((q+h*dq)**2,axis=1))-subspace_average_shift(np.sum((q-h*dq)**2,axis=1)))/(2*h)
    value=np.mean(np.sum(q*q,axis=1));direction=2*np.mean(np.sum(q*dq,axis=1));width=.1/HARTREE_EV;scale=.5/HARTREE_EV
    expected=-4*scale*(value/width)**3/(width*(1+(value/width)**4)**2)*direction
    np.testing.assert_allclose(derivative,expected,rtol=1e-8,atol=1e-11)
