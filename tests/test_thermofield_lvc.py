"""Independent finite-matrix and exact harmonic checks for thermal LVC."""
import numpy as np
from scipy.linalg import eigh
from matrix_trinity.thermofield_lvc import (thermofield_parameters,
    weighted_thermofield_hamiltonian,gaussian_lanczos_profile,analytic_harmonic_fc_profile)


def test_weighted_complete_basis_matches_independent_matrix():
    f=np.array([103.,-157.]);e=np.array([[1000.,13.],[13.,1200.]])
    g=np.array([[[23.,41.],[41.,-17.]],[[7.,0.],[0.,11.]]])
    h,info=weighted_thermofield_hamiltonian(f,e,g,[1,2],4)
    states=[(a,b) for a in range(5) for b in range(3) if a+2*b<=4]
    lookup={s:i for i,s in enumerate(states)};n=len(states);exact=np.zeros((2*n,2*n))
    for i,state in enumerate(states):
        for a in range(2):
            for b in range(2):exact[a*n+i,b*n+i]=e[a,b]+(np.dot(f,state) if a==b else 0)
            for k in range(2):
                for inc in (-1,1):
                    target=list(state);target[k]+=inc;target=tuple(target)
                    if target not in lookup:continue
                    for b in range(2):exact[a*n+i,b*n+lookup[target]]=g[k,a,b]*np.sqrt((state[k]+(inc==1))/2)
    np.testing.assert_allclose(h.toarray(),exact,atol=1e-12)
    assert info['nuclear_states']==len(states)
    np.testing.assert_allclose(h.toarray(),h.toarray().T,atol=1e-12)


def test_thermal_purification_and_residual_gradient_match_harmonic_trace():
    f=np.array([510.]);e=np.array([[25000.]]);g=np.array([[[190.]]]);g0=np.array([17.])
    ft,et,gt,n=thermofield_parameters(f,e,g,g0,300)
    np.testing.assert_allclose(et,e-(g0/f)@(g[:,0,0]-g0))
    h,_=weighted_thermofield_hamiltonian(ft,et,gt,[1,1],14)
    vals,vec=eigh(h.toarray());grid=np.arange(23500.,27001.,5.)
    exact=np.exp(-.5*((grid[:,None]-vals)/50)**2)@(vec[0]**2)/(np.sqrt(2*np.pi)*50)
    analytic=analytic_harmonic_fc_profile(f,np.diag(e),g[:,[0],[0]].reshape(1,1),g0,[1.],300,grid)
    assert np.trapz(abs(exact-analytic),grid)<2e-8
    profile,report=gaussian_lanczos_profile(h,np.ones((1,1)),grid,checkpoint_steps=32,maximum_steps=160)
    np.testing.assert_allclose(profile,exact,atol=1e-10)


def test_zero_temperature_and_common_force_cancel():
    f=np.array([500.,900.]);g0=np.array([1.,2.]);e=np.diag([10000.,12000.]);g=g0[:,None,None]*np.eye(2)
    ft,et,gt,n=thermofield_parameters(f,e,g,g0,0)
    np.testing.assert_array_equal(gt,0);np.testing.assert_array_equal(n,0);np.testing.assert_array_equal(et,e)


def test_exact_connected_component_restriction_preserves_spectrum():
    from scipy.sparse import diags
    n=10002
    h=diags(np.full(n,25000.),format='lil')
    h[0,1]=h[1,0]=100.;h[5001,5002]=h[5002,5001]=200.
    h=h.tocsr();grid=np.arange(24300.,25701.,5.)
    profile,checks=gaussian_lanczos_profile(h,np.array([[1.],[2.]]),grid,checkpoint_steps=8,maximum_steps=64)
    exact=sum(weight*np.exp(-.5*((grid-energy)/50)**2)/(np.sqrt(2*np.pi)*50)
        for weight,energy in [(0.5,24900.),(0.5,25100.),(2.,24800.),(2.,25200.)])
    np.testing.assert_allclose(profile,exact,atol=1e-12)
    assert all(c['component_states']==2 for c in checks)
