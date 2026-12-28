"""Independent product, eigenvalue-response and finite Boltzmann references."""
import numpy as np
import pytest
from matrix_trinity.quadratic_thermofield import (
    weighted_quadratic_residual, quadratic_thermofield_parameters,
    weighted_quadratic_thermofield_hamiltonian,diabatic_quadratic_potential,
)
from matrix_trinity.thermofield_lvc import (
    weighted_thermofield_hamiltonian, thermofield_parameters,
    gaussian_lanczos_profile,KB_CM_K,_counts,_occupations,
)
from matrix_trinity.coupled_optical import thermofield_optical_source_vectors
from matrix_trinity.curvilinear_vpt2 import _apply


def test_complete_mixed_products_keep_virtual_intermediates_outside_the_basis():
    q=np.array([[80.,13.],[13.,120.]])
    p=np.array([[30.,-17.],[-17.,70.]])
    weights=np.array([1,2],np.int64);budget=3
    result,audit=weighted_quadratic_residual(q,p,weights,budget,
        maximum_states=1000,maximum_bytes=10**7)
    basis=_occupations(weights,budget,_counts(weights,budget))
    lookup={tuple(row):j for j,row in enumerate(basis)}
    exact=np.zeros(result.shape,complex)
    for column,row in enumerate(basis):
        for matrix,kind in ((q,'q'),(p,'p')):
            for i in range(2):
                for j in range(2):
                    for target,amplitude in _apply(tuple(row),((kind,i),(kind,j))).items():
                        if target in lookup:exact[lookup[target],column]+=.5*matrix[i,j]*amplitude
    np.testing.assert_allclose(result.toarray(),exact,atol=1e-12)
    assert audit['operator_products_projected_before_truncation']
    # q^2 on the highest state includes the excursion to the excluded state.
    top=lookup[(3,0)]
    assert result[top,top]==pytest.approx(.5*(80+30)*3.5+.25*(120+70))


def test_common_curvature_limit_is_the_existing_signed_lvc_operator():
    f=np.array([600.,900.]);e=np.diag([30000.,31000.]);g=np.zeros((2,2,2))
    g[:,0,0]=[120.,50.];g[:,1,1]=[-80.,60.];g[0,0,1]=g[0,1,0]=40.
    g0=np.array([12.,-8.]);weights=[1,2,1,2]
    ft,et,gt,_=thermofield_parameters(f,e,g,g0,300.)
    old,_=weighted_thermofield_hamiltonian(ft,et,gt,weights,5,
        maximum_states=10000,maximum_bytes=10**8)
    new,audit,_=weighted_quadratic_thermofield_hamiltonian(f,e,g,
        np.tile(np.diag(f),(2,1,1)),np.tile(np.diag(f),(2,1,1)),g0,300.,weights,5,
        maximum_states=10000,maximum_bytes=10**8)
    np.testing.assert_allclose(new.toarray(),old.toarray(),atol=1e-11)


def test_retained_state_curvature_is_subtracted_once_with_all_mixed_terms():
    e=np.array([30000.,31000.,32500.]);g=np.zeros((2,3,3))
    g[:,0,1]=g[:,1,0]=[70.,-30.]
    g[:,1,2]=g[:,2,1]=[25.,50.]
    q=np.array([[[500.,40.],[40.,700.]],[[600.,-10.],[-10.,800.]],[[900.,20.],[20.,1000.]]])
    diabatic,audit=diabatic_quadratic_potential(e,q,g)
    for direction in (np.array([1.,0.]),np.array([0.,1.]),np.array([.6,.8])):
        h=1e-3
        def energy(x):
            coordinate=direction*x
            matrix=np.diag(e+.5*np.einsum('i,sij,j->s',coordinate,diabatic,coordinate))
            matrix+=np.einsum('k,kij->ij',coordinate,g)
            return np.linalg.eigvalsh(matrix)
        curvature=(energy(h)+energy(-h)-2*energy(0))/h**2
        np.testing.assert_allclose(curvature,np.einsum('i,sij,j->s',direction,q,direction),atol=4e-5)
    assert audit['reconstruction_max_error_cm']<1e-10


def test_squeezed_thermal_ht_spectrum_matches_a_direct_boltzmann_sum():
    f=np.array([700.]);q=np.array([[[1000.]]]);p=np.array([[[500.]]])
    g=np.array([[[90.]]]);g0=np.array([0.]);e=np.array([[25000.]])
    matrix,audit,occupation=weighted_quadratic_thermofield_hamiltonian(f,e,g,q,p,g0,300.,[1,1],24,
        maximum_states=10000,maximum_bytes=10**8)
    mu=np.array([[1.,0.,0.]]);derivative=np.array([[[.12,0.,0.]]])
    sources,_=thermofield_optical_source_vectors(mu,derivative,f,g0,occupation,[1,1],24,audit['nuclear_states'])
    grid=np.arange(23500.,29001.,10.)
    thermal,_=gaussian_lanczos_profile(matrix,mu,grid,source_vectors=sources,sigma_cm=80.,
        maximum_steps=400,checkpoint_steps=32,relative_l1_tolerance=1e-9)
    # Independent physical oscillator basis, followed by its explicit Gibbs sum.
    size=60
    a=np.diag(np.sqrt(np.arange(1,size)),1)
    coordinate=(a+a.T)/np.sqrt(2);momentum=1j*(a.T-a)/np.sqrt(2)
    final=.5*1000.*coordinate@coordinate+.5*500.*momentum@momentum+90.*coordinate+25000.*np.eye(size)
    ef,vf=np.linalg.eigh(final);ei=700.*(np.arange(size)+.5)
    weights=np.exp(-(ei-ei[0])/(KB_CM_K*300.));weights/=weights.sum()
    amplitude=vf.conj().T@(np.eye(size)+.12*coordinate)
    exact=np.zeros_like(grid)
    for i in range(size):
        z=(grid[:,None]-(ef-ei[i])[None,:])/80.
        exact+=np.exp(-.5*z*z)@(weights[i]*abs(amplitude[:,i])**2)/(np.sqrt(2*np.pi)*80.)
    assert np.trapezoid(abs(thermal-exact),grid)<2e-7


def test_quadratic_guards_reject_invalid_operators_before_allocation():
    with pytest.raises(ValueError,match='symmetric'):
        weighted_quadratic_residual([[1,2],[0,1]],np.eye(2),[1,1],2,
            maximum_states=1000,maximum_bytes=10**6)
    with pytest.raises(MemoryError):
        weighted_quadratic_residual(np.eye(2),np.eye(2),[1,1],10,
            maximum_states=2,maximum_bytes=10**6)
