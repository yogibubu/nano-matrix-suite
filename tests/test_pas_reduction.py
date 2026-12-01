"""Published PAS screens, accessible spectator terms, and exact spectra."""
import numpy as np
import pytest
from matrix_gf import screen_pas_modes,pas_coverage_projection
from matrix_gf.tiered_anharmonic import acquire_tiered_anharmonic
from matrix_kinetics.canonical_sctst import _polynomial_spectrum
from itertools import permutations


def tensor(n,order,entries):
    out=np.zeros((n,)*order)
    for key,value in entries.items():
        for p in set(permutations(key)):out[p]=value
    return out


def polynomial(C,Q):
    n=len(C);H=np.diag([-2.]+[3.+i for i in range(n-1)])
    def energy(x):return x@H@x/2+np.einsum('ijk,i,j,k',C,x,x,x)/6+np.einsum('ijkl,i,j,k,l',Q,x,x,x,x)/24
    def gradient(x):return H@x+np.einsum('ijk,j,k->i',C,x,x)/2+np.einsum('ijkl,j,k,l->i',Q,x,x,x)/6
    def hessian(x):return H+np.einsum('ijk,k->ij',C,x)+np.einsum('ijkl,k,l->ij',Q,x,x)/2
    return energy,gradient,hessian


def test_generalized_alpha_and_absolute_coordinate_similarity():
    C=tensor(4,3,{(0,0,1):10.});G=np.zeros((4,)*3);G[0,0,1]=2.;G[0,1,0]=G[1,0,0]=3.
    L=np.eye(4);L[:2,:2]=np.array([[1,1],[-1,1]])/np.sqrt(2)
    plan=screen_pas_modes([-100,50,60,70],C,L,primary_modes=[0],reaction_mode=0,
        metric_first_cm=G,alpha_threshold=.1,beta_threshold=.9)
    assert plan['alpha_scores'][1]==pytest.approx((10-2+6)/50)
    assert plan['beta_scores'][1]==pytest.approx(1.)
    assert plan['auxiliary_modes']==[1] and plan['spectator_modes']==[2,3]
    assert not plan['accuracy_certified']


def test_endpoint_overlap_seeds_primary_without_assuming_orthogonal_duschinsky():
    C=np.zeros((3,)*3);J=np.array([[.5,.8,.1],[.01,.1,.2]])
    plan=screen_pas_modes([-100,50,60],C,np.eye(3),primary_modes=[0],reaction_mode=0,
        alpha_threshold=.1,beta_threshold=.5,endpoint_overlap=J,endpoint_mode_threshold=.5)
    assert plan['primary_modes']==[0,1] and plan['selected_endpoint_modes']==[0]
    with pytest.raises(ValueError,match='normalized'):
        screen_pas_modes([-100,50,60],C,2*np.eye(3),primary_modes=[0],reaction_mode=0,alpha_threshold=.1,beta_threshold=.5)


def test_pas_retains_accessible_primary_spectator_and_auxiliary_spectator_terms():
    C=tensor(4,3,{(1,3,3):4.,(2,2,3):5.,(2,3,3):6.,(3,3,3):7.})
    Q=tensor(4,4,{(1,1,3,3):8.,(2,2,2,3):9.,(2,2,3,3):10.,(3,3,3,3):11.})
    model=pas_coverage_projection(C,Q,reaction_mode=0,primary_modes=[1],auxiliary_modes=[2])
    assert model['cubic'][1,3,3]==4 and model['cubic'][2,2,3]==5
    assert model['cubic'][2,3,3]==0 and model['cubic'][3,3,3]==0
    assert model['quartic'][1,1,3,3]==8 and model['quartic'][2,2,2,3]==9
    assert model['quartic'][2,2,3,3]==0 and model['quartic'][3,3,3,3]==0
    acquired=acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(4),reaction_mode=0,primary_modes=[1],auxiliary_modes=[2])
    np.testing.assert_array_equal(model['cubic_observed'],acquired['cubic_observed'])
    np.testing.assert_array_equal(model['quartic_observed'],acquired['quartic_observed'])


def test_energy_extension_fills_auxiliary_pair_without_fabricating_spectator_scans():
    C=np.zeros((4,)*3);Q=tensor(4,4,{(1,1,2,2):8.})
    for use,expected in [(False,0),(True,8)]:
        model=pas_coverage_projection(C,Q,reaction_mode=0,primary_modes=[],auxiliary_modes=[1,2],mixed_auxiliary_quartics=use)
        assert model['quartic'][1,1,2,2]==expected


def test_exact_spectral_components_match_dense_without_pruning_small_coupling():
    a=np.diag([1.,2.,4.,7.]).astype(complex);b=np.eye(4);c=np.zeros((4,4),complex)
    a[0,1]=1e-14j;a[1,0]=-1e-14j;c[2,3]=c[3,2]=.2
    spectrum=_polynomial_spectrum(a,b,c)
    assert spectrum.block_sizes==[2,2]
    for I in [-1.2,0.,2.]:np.testing.assert_allclose(spectrum(I),np.linalg.eigvalsh(a+I*b+I*I*c),atol=1e-13)


def test_sparse_resonant_canonical_flux_matches_dense():
    from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
    from matrix_kinetics.canonical_sctst import canonical_sctst_flux
    from matrix_kinetics.canonical_sctst_sparse import sparse_canonical_operator
    C=tensor(3,3,{(1,1,2):3.});Q=tensor(3,4,{(0,0,1,1):.5})
    nf=solve_transition_state_normal_form(TransitionStateField([-100.,40.,80.],C,Q),resonance_window_cm=1.)
    basis=np.array([[i,j] for i in range(4) for j in range(4-i)])
    results=[canonical_sctst_flux(nf,basis,action_interval=(-1.,1.),temperatures_K=[100.,300.],spectral_backend=backend) for backend in ['dense_blocks','sparse_blocks']]
    np.testing.assert_allclose(results[0]['log_flux'],results[1]['log_flux'],atol=2e-13)
    with pytest.raises(MemoryError):sparse_canonical_operator(nf,basis,(-1.,1.),maximum_dense_bytes=1)


def test_harmonic_canonical_flux_has_correct_absolute_units_and_parabolic_limit():
    from scipy.special import logsumexp
    from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
    from matrix_kinetics.canonical_sctst import canonical_sctst_flux
    from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
    nf=solve_transition_state_normal_form(TransitionStateField([-100.,40.,80.],np.zeros((3,)*3),np.zeros((3,)*4),barrier_energy_cm=150.))
    basis=np.array([[0,0],[1,0],[0,1],[2,0]])
    temperatures=np.array([200.,300.]);beta=HC_OVER_KB_CM_K/temperatures
    logz=logsumexp(-beta[:,None]*((basis+.5)@np.array([40.,80.])),axis=1)
    expected=np.log(C_CM_S/beta)+logz-beta*150.+np.log((beta*100/2)/np.sin(beta*100/2))
    result=canonical_sctst_flux(nf,basis,action_interval=(-100.,100.),temperatures_K=temperatures,spectral_backend='sparse_blocks')
    np.testing.assert_allclose(result['log_flux'],expected,atol=2e-10)


def test_minimum_coverage_has_no_implicit_reactive_primary():
    C=np.ones((3,3,3));Q=np.ones((3,3,3,3))
    model=pas_coverage_projection(C,Q,reaction_mode=None,primary_modes=[1],auxiliary_modes=[2])
    assert model['cubic'][0,0,0]==0
    assert model['cubic'][1,0,0]==1
    assert model['quartic'][0,0,0,0]==0
    assert model['quartic'][1,1,0,0]==1
    assert model['quartic'][2,2,2,2]==1
