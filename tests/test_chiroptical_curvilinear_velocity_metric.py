import numpy as np
from matrix_trinity.chiroptical import momentum_coefficients_from_velocity_jet


def test_constant_metric_recovers_harmonic_conversion():
    rng=np.random.default_rng(72);n=3
    a=(rng.normal(size=(3,n)),rng.normal(size=(3,n,n)),rng.normal(size=(3,n,n,n)))
    g=(np.diag([.01,.02,.03]),np.zeros((n,n,n)),np.zeros((n,n,n,n)))
    b=momentum_coefficients_from_velocity_jet(a,g)
    for rank in range(3):
        np.testing.assert_allclose(b[rank],a[rank]*np.diag(g[0]).reshape((1,n)+((1,)*rank)),atol=1e-15)


def test_curvilinear_velocity_uses_variable_metric_and_product_rule():
    # R=exp(q): G(q)=exp(-2q). Even a constant AAT velocity covector
    # acquires nonzero canonical momentum derivatives.
    a=(np.array([[1.],[2.],[3.]]),np.zeros((3,1,1)),np.zeros((3,1,1,1)))
    g=(np.ones((1,1)),-2*np.ones((1,1,1)),4*np.ones((1,1,1,1)))
    b=momentum_coefficients_from_velocity_jet(a,g)
    np.testing.assert_allclose(b[0],a[0]);np.testing.assert_allclose(b[1][:,:,0],-2*a[0]);np.testing.assert_allclose(b[2][:,:,0,0],4*a[0])


def test_full_product_jet_matches_independent_finite_differences():
    rng=np.random.default_rng(19);n=2
    a=(rng.normal(size=(3,n)),rng.normal(size=(3,n,n)),rng.normal(size=(3,n,n,n)))
    a=(*a[:2],(a[2]+a[2].swapaxes(-1,-2))/2)
    g=(np.eye(n),rng.normal(size=(n,n,n)),rng.normal(size=(n,n,n,n)))
    g=(g[0],(g[1]+g[1].swapaxes(0,1))/2,(g[2]+g[2].swapaxes(0,1))/2)
    g=(*g[:2],(g[2]+g[2].swapaxes(-1,-2))/2)
    def product(q):
        aa=a[0]+np.einsum('aij,j->ai',a[1],q)+np.einsum('aijk,j,k->ai',a[2],q,q)/2
        gg=g[0]+np.einsum('ijk,k->ij',g[1],q)+np.einsum('ijkl,k,l->ij',g[2],q,q)/2
        return aa@gg
    b=momentum_coefficients_from_velocity_jet(a,g);h=1e-4;zero=np.zeros(n)
    for j in range(n):
        d=np.eye(n)[j]*h
        np.testing.assert_allclose((product(d)-product(-d))/(2*h),b[1][:,:,j],atol=1e-7)
        np.testing.assert_allclose((product(d)-2*product(zero)+product(-d))/h**2,b[2][:,:,j,j],atol=1e-6)


def test_production_aat_conversion_uses_instantaneous_metric():
    from matrix_trinity.chiroptical import gaussian_aat_to_canonical_momentum
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    masses=np.array([1.,2.]);omega=.01
    mass_e=(CM_PER_HARTREE/HESSIAN_EIGENVALUE_TO_CM)**2
    tangent=np.zeros((6,1));tangent[0,0]=np.sqrt(1/(mass_e*omega))
    axial=np.arange(18.).reshape(6,3)/10
    expected=(2/137.035999084)*(axial.T@tangent)*omega
    np.testing.assert_allclose(gaussian_aat_to_canonical_momentum(axial,tangent,masses),expected,rtol=1e-12)
    np.testing.assert_allclose(gaussian_aat_to_canonical_momentum(axial,2*tangent,masses),expected/2,rtol=1e-12)


def test_production_conversion_can_use_the_exact_hamiltonian_metric():
    from matrix_trinity.chiroptical import gaussian_aat_to_canonical_momentum
    import pytest
    tangent=np.zeros((6,1));tangent[0,0]=1
    axial=np.arange(18.).reshape(6,3);masses=np.ones(2);metric=np.array([[.03]])
    expected=(2/137.035999084)*(axial.T@tangent)@metric
    np.testing.assert_allclose(gaussian_aat_to_canonical_momentum(axial,tangent,masses,inverse_metric=metric),expected)
    with pytest.raises(ValueError,match='positive kinetic'):
        gaussian_aat_to_canonical_momentum(axial,tangent,masses,inverse_metric=-metric)
