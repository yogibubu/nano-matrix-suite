"""Independent finite-geometry checks of the exact logarithmic scalar SOP."""
import numpy as np
import pytest
from matrix_trinity.polyspherical_kinetic import BondFixedKinetic,SeparableFunction
from matrix_dvr.differentiable_metric import flat_measure_scalar_cm


@pytest.mark.parametrize('bonds',[2,3])
def test_flat_log_scalar_matches_independent_metric_finite_derivatives(bonds):
    masses=np.array([15.9949146,1.00782504,2.01410177812,12.0])[:bonds+1]
    model=BondFixedKinetic(tuple((0,i+1) for i in range(bonds)),masses)
    native=np.r_[np.linspace(.95,1.2,bonds),np.linspace(1.1,1.9,bonds-1),np.linspace(.4,.8,bonds-2)]
    u=np.r_[np.log(native[:bonds]),np.log(np.tan(native[bonds:2*bonds-1]/2)),native[2*bonds-1:]]
    def metric(point):
        s=np.r_[np.exp(point[:bonds]),2*np.arctan(np.exp(point[bonds:2*bonds-1])),point[2*bonds-1:]]
        b=model.gradient(s)
        g=(b/np.repeat(masses,3)[None])@b.T
        h=np.r_[s[:bonds],np.sin(s[bonds:2*bonds-1]),np.ones(bonds-2)]
        return g[:len(point),:len(point)]/h[:,None]/h[None,:]
    derivatives=[]
    step=1e-4
    for i in range(len(u)):
        delta=np.eye(len(u))[i]*step
        derivatives.append((-metric(u+2*delta)+8*metric(u+delta)-8*metric(u-delta)+metric(u-2*delta))/(12*step))
    ell=np.r_[np.full(bonds,3.),2*np.cos(native[bonds:2*bonds-1]),np.zeros(bonds-2)]
    ell2=np.diag(np.r_[np.zeros(bonds),-2*np.sin(native[bonds:2*bonds-1])**2,np.zeros(bonds-2)])
    expected=flat_measure_scalar_cm(metric(u),np.stack(derivatives,axis=-1),ell,ell2)
    actual=model.logarithmic_flat_scalar_sop().evaluate(native)
    np.testing.assert_allclose(actual,expected,atol=2e-9,rtol=2e-9)


def test_separable_native_derivative_with_negative_powers():
    f=SeparableFunction.factor
    expression=2*f(0,'r',-2)*f(1,'sin',-1)*f(1,'cos',2)+f(2,'sin')*f(2,'cos',3)
    point=np.array([1.1,1.3,.7])
    for i in range(3):
        delta=np.eye(3)[i]*1e-5
        expected=(expression.evaluate(point+delta)-expression.evaluate(point-delta))/(2e-5)
        np.testing.assert_allclose(expression.derivative(i).evaluate(point),expected,atol=2e-9,rtol=2e-9)


def test_flat_log_weak_form_and_rotational_blocks_match_covariant_operator():
    from scipy.special import roots_legendre
    from matrix_trinity.polyspherical_kinetic import LogNormalKinetic
    from matrix_trinity.active_metric_galerkin import contract_active_metric
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    model=BondFixedKinetic(((0,1),(0,2)),[15.9949146,1.00782504,2.01410177812])
    origin=np.r_[np.log([.96,.98]),np.log(np.tan(1.82/2))]
    kinetic=LogNormalKinetic(model,origin,np.eye(3),kinetic_conversion=KINETIC_CM_AMU_ANGSTROM2)
    x,w=roots_legendre(24);width=.18;x=x*width;w=w*width
    k=np.arange(1,4)*np.pi/(2*width)
    f=np.sin((x[:,None]+width)*k)/np.sqrt(width)*np.sqrt(w)[:,None]
    df=np.cos((x[:,None]+width)*k)*k/np.sqrt(width)*np.sqrt(w)[:,None]
    ids=np.array(np.unravel_index(np.arange(24**3),(24,)*3)).T
    from itertools import product
    rows=np.array(list(product(range(3),repeat=3)))
    value=np.ones((len(ids),len(rows)))
    derivatives=np.empty((len(ids),3,len(rows)))
    for i in range(3):value*=f[ids[:,i,None],rows[None,:,i]]
    for i in range(3):
        current=np.ones_like(value)
        for j in range(3):current*=(df if j==i else f)[ids[:,j,None],rows[None,:,j]]
        derivatives[:,i]=current
    g,u,s=kinetic.values(x[ids])
    ell=np.column_stack((np.full((len(ids),2),3.),2*np.cos(s[:,2])))
    original=contract_active_metric(value,-1j*(derivatives-.5*ell[:,:,None]*value[:,None]),g,np.zeros(len(ids)))
    flattened=contract_active_metric(value,-1j*derivatives,g,u)
    error=float(np.max(abs(original.hamiltonian_cm-flattened.hamiltonian_cm)))
    print('FLAT_LOG_HDO_WEAK_IDENTITY_MAX_CM',error)
    np.testing.assert_allclose(original.hamiltonian_cm,flattened.hamiltonian_cm,atol=1e-7,rtol=0)
    for a in range(3):
        np.testing.assert_allclose(original.linear_terms[a][0][0],flattened.linear_terms[a][0][0],atol=1e-9,rtol=0)
        for b in range(3):
            np.testing.assert_allclose(original.quadratic_terms[a][b][0][0],flattened.quadratic_terms[a][b][0][0],atol=1e-9,rtol=0)


def test_shared_hermite_slopes_reproduce_full_harmonic_operator_at_top_level():
    from matrix_trinity.native_pes_hamiltonian import harmonic_oscillator_quadrature
    x,f,d=harmonic_oscillator_quadrature(24,12)
    h=.5*(d.T@d+f.T@(x[:,None]**2*f))
    np.testing.assert_allclose(f.T@f,np.eye(12),atol=2e-13,rtol=0)
    np.testing.assert_allclose(h,np.diag(np.arange(12)+.5),atol=2e-12,rtol=0)
    # Integration by parts checks the untruncated derivative at the top modal.
    np.testing.assert_allclose(f.T@d,-d.T@f,atol=2e-13,rtol=0)
