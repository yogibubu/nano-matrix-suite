import numpy as np
import pytest
from matrix_sentinel.occupation_regularization import radial_tangent_energies,radial_tangent_scalar,exact_low_energy_states
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau


def test_complete_quadratic_and_mixed_terms_preserved_before_threshold():
    nu=np.array([300.,500.]);x=np.array([[-3.,-5.],[-5.,2.]])
    n=np.array([(i,j) for i in range(6) for j in range(6)])
    raw=n@nu+(n*(n-1))@np.diag(x)+x[0,1]*n[:,0]*n[:,1]
    np.testing.assert_allclose(radial_tangent_energies(n,nu,x),raw)


def test_coercivity_and_positive_radial_growth_without_dropped_occupations():
    nu=np.array([100.,160.]);x=np.array([[-30.,-50.],[-50.,-15.]])
    for direction in ([1,0],[0,1],[1,1],[2,1]):
        n=np.arange(301)[:,None]*np.array(direction)[None,:]
        e=radial_tangent_energies(n,nu,x)
        assert np.all(np.diff(e)>0)
        assert np.all(e >= .5*(n@(nu-np.diag(x)))-1e-9)
    assert radial_tangent_energies(np.array([[100000,100000]]),nu,x)[0]>0


def test_scalar_kernel_matches_vector_owner():
    nu=np.array([100.,160.]);x=np.array([[-30.,-50.],[-50.,-15.]])
    n=np.array([(i,j) for i in range(20) for j in range(20)])
    a=n@(nu-np.diag(x));raw=n@nu+(n*(n-1))@np.diag(x)+x[0,1]*n[:,0]*n[:,1]
    np.testing.assert_allclose([radial_tangent_scalar(float(e),float(l),.25) for e,l in zip(raw,a)],radial_tangent_energies(n,nu,x))


def test_boundary_value_and_radial_derivative_match():
    a0=130.;b0=-30.;eta=.25;r0=-eta*a0/b0
    f=lambda r:radial_tangent_scalar(a0*r+b0*r*r,a0*r,eta)
    h=1e-5
    assert f(r0)==pytest.approx(a0*r0+b0*r0*r0)
    assert (f(r0+h)-f(r0))/h==pytest.approx((f(r0)-f(r0-h))/h,abs=.001)


def test_rewl_regularization_requires_occupation_cap_covering_energy_window():
    with pytest.raises(ValueError,match='occupation cap'):
        sample_integer_windowed_wang_landau(np.array([100.]),np.array([[-30.]]),inverse_temperatures=[.02],max_total_quanta=3,energy_bins=20,energy_max_cm=300.,regularization_eta=.25)


def test_regularized_rewl_keeps_requested_domain_and_exact_state_energy():
    result=sample_integer_windowed_wang_landau(np.array([100.]),np.array([[-30.]]),inverse_temperatures=[.02],max_total_quanta=20,energy_bins=16,energy_max_cm=600.,regularization_eta=.25,ladders=2,adaptation_steps=2000,measurement_steps=0,target_log_modification_factor=.5,seed=7)
    assert result.diagnostics['physical_max_total_quanta']==20
    n=result.checkpoint['states'];expected=radial_tangent_energies(n,np.array([100.]),np.array([[-30.]]))
    np.testing.assert_allclose(result.checkpoint['energies'],expected,atol=1e-8)


def test_certified_low_band_equals_full_bounded_enumeration():
    nu=np.array([100.,160.]);x=np.array([[-30.,-50.],[-50.,-15.]])
    n=np.array([(i,j)for i in range(30)for j in range(30)])
    e=radial_tangent_energies(n,nu,x)
    exact,energy=exact_low_energy_states(nu,x,500.)
    assert set(map(tuple,exact))==set(map(tuple,n[e<500.]))
    np.testing.assert_allclose(radial_tangent_energies(exact,nu,x),energy)
    with pytest.raises(MemoryError):exact_low_energy_states(nu,x,500.,maximum_candidates=1)
