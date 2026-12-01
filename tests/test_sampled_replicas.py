import numpy as np
import pytest
from matrix_pdvci.sampled_replicas import pool_complete_eigensystems
from matrix_pdvci.sampled_replicas import jackknife_hamiltonian_observable
from matrix_pdvci.sampled_replicas import spectral_source_gradient
from matrix_pdvci.sampled_replicas import jackknife_matrix_observable


def test_pool_hamiltonians_before_nonlinear_spectrum_with_complex_rotations():
    rng=np.random.default_rng(8206);a=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));a+=a.conj().T
    b=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));b+=b.conj().T
    ea,ua=np.linalg.eigh(a);eb,ub=np.linalg.eigh(b)
    actual=pool_complete_eigensystems([(ea,ua),(eb,ub)],weights=np.array([1.,3.]))
    np.testing.assert_allclose(actual,(a+3*b)/4,atol=1e-12)
    with pytest.raises(ValueError):pool_complete_eigensystems([(ea[:2],ua[:,:2])])
    with pytest.raises(ValueError):pool_complete_eigensystems([(ea,ua)],weights=[-1.])
    with pytest.raises(MemoryError):pool_complete_eigensystems([(ea,ua)],maximum_workspace_bytes=1)


def test_hamiltonian_jackknife_keeps_pooled_central_value():
    values=np.array([1.,2.,4.,5.]);systems=[(np.array([v]),np.ones((1,1))) for v in values]
    result=jackknife_hamiltonian_observable(systems,lambda h:np.trace(h))
    np.testing.assert_allclose(result['value'],values.mean())
    np.testing.assert_allclose(result['standard_error'],values.std(ddof=1)/np.sqrt(len(values)))
    np.testing.assert_allclose(result['leading_bias_estimate'],0.,atol=1e-14)
    nonlinear=jackknife_hamiltonian_observable(systems,lambda h:np.trace(h)**2)
    np.testing.assert_allclose(nonlinear['value'],values.mean()**2)
    assert nonlinear['leading_bias_estimate']>0
    with pytest.raises(ValueError):jackknife_hamiltonian_observable(systems[:2],lambda h:np.trace(h))


def test_spectral_gradient_matches_exact_quadratic_kernel_with_degeneracy():
    rng=np.random.default_rng(8212);u=np.linalg.qr(rng.normal(size=(5,5))+1j*rng.normal(size=(5,5)))[0]
    e=np.array([1.,1.,2.,3.,5.]);a=rng.normal(size=5)+1j*rng.normal(size=5)
    h=(u*e)@u.conj().T;rho=np.outer(a,a.conj())
    actual=spectral_source_gradient(e,u,a,e**2,2*e)
    np.testing.assert_allclose(actual,h@rho+rho@h,atol=1e-12)


def test_matrix_jackknife_matches_eigensystem_jackknife():
    rng=np.random.default_rng(8215);matrices=[];systems=[]
    for _ in range(4):
        h=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6));h=h+h.conj().T
        matrices.append(h);systems.append(np.linalg.eigh(h))
    observable=lambda h:float(np.trace(h@h).real)
    direct=jackknife_matrix_observable(matrices,observable)
    spectral=jackknife_hamiltonian_observable(systems,observable)
    for key in ('value','standard_error','leading_bias_estimate','leave_one_out'):
        np.testing.assert_allclose(direct[key],spectral[key],atol=1e-11)
    with pytest.raises(ValueError):jackknife_matrix_observable(matrices[:2],observable)
    with pytest.raises(ValueError):jackknife_matrix_observable([np.ones((2,3))]*3,observable)
    with pytest.raises(MemoryError):jackknife_matrix_observable(matrices,observable,maximum_workspace_bytes=1)
