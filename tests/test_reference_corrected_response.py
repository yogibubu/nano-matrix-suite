from copy import deepcopy
import numpy as np
import pytest
from matrix_trinity.reference_corrected_response import validate_matched_response_requests,complete_reference_response
from test_coupled_minimum_thermal import minimum


def test_auxiliary_state_and_field_mismatches_are_rejected():
    coupled=minimum('AH');control=deepcopy(coupled);control['couplings']=[]
    assert validate_matched_response_requests(coupled,control)['same_auxiliary_states']
    control['quadratic_fields']['potential_cm'][1][0][0]+=.01
    with pytest.raises(ValueError,match='differ'):validate_matched_response_requests(coupled,control)


def test_zero_interaction_recovers_exact_reference_despite_poor_basis_profiles():
    grid=np.linspace(0,10,501);exact=np.exp(-.5*((grid-5)/.5)**2)/(.5*np.sqrt(2*np.pi))
    bad=np.exp(-.5*((grid-4)/.8)**2)/(.8*np.sqrt(2*np.pi))
    pairs=[dict(budget=b,same_coefficient_basis=True,quadratures_qualified=True,coupled_density=k*bad,independent_density=k*bad) for b,k in [(4,.8),(6,.9)]]
    r=complete_reference_response(grid,exact,pairs,source_strength_au2=1.,relative_l1_tolerance=.005,independent_reference_qualified=True,matched_requests_qualified=True)
    assert r['status']=='REFERENCE_CORRECTION_CONVERGED'
    np.testing.assert_array_equal(r['coupled_density'],exact)
    assert not r['normalized'] and not r['hamiltonian_changed']


def test_nonconvergent_correction_is_not_qualified_or_clipped():
    grid=np.linspace(0,10,501);exact=np.exp(-.5*((grid-5)/.5)**2)
    pairs=[dict(budget=b,same_coefficient_basis=True,quadratures_qualified=True,coupled_density=exact+x,independent_density=exact) for b,x in [(4,-.01),(6,-.05)]]
    r=complete_reference_response(grid,exact,pairs,source_strength_au2=1.,relative_l1_tolerance=.005,independent_reference_qualified=True,matched_requests_qualified=True)
    assert r['status']=='REFERENCE_CORRECTION_REFINEMENT_REQUIRED'
    assert min(r['coupled_density'])<0 and not r['negative_density_clipped']


def test_reference_completion_against_independent_physical_thermal_eigensystem():
    from scipy.linalg import eigh
    from matrix_trinity.quadratic_thermofield import diabatic_quadratic_potential,weighted_quadratic_thermofield_hamiltonian
    from matrix_trinity.coupled_optical import diabatic_ht_derivatives,thermofield_optical_source_vectors
    from matrix_trinity.thermofield_lvc import gaussian_lanczos_profile,KB_CM_K
    from matrix_trinity.state_displaced_oscillators import independent_quadratic_harmonic_models
    from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
    from matrix_trinity.thermal_tensor_response import tensor_correlation_profile
    f=np.array([600.]);e=np.array([10000.,11000.]);g0=np.array([.3])
    g=np.array([[[1400.,50.],[50.,-1000.]]]);off=g.copy();off[:,0,1]=off[:,1,0]=0.
    kad=np.full((2,1,1),600.);p=kad.copy();kc,_=diabatic_quadratic_potential(e,kad,g)
    mu=np.array([[1.,0.,0.],[.4,0.,0.]])
    derivative=np.array([[[.02,0.,0.],[-.01,0.,0.]]]);dc,_=diabatic_ht_derivatives(e,g,mu,derivative)
    grid=np.arange(5000.,18001.,10.);limits=dict(maximum_states=20000,maximum_bytes=256*1024**2)
    initial=dict(frequencies_cm=f,linear_cm=g0,dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=np.zeros((1,1,1)),dvr_mixed_momentum_imag_cm=np.zeros((1,1,1)))
    final=dict(potential_cm=kad,kinetic_cm=p,linear_couplings_cm=off,dvr_hamiltonian_cm=np.diag(e),dvr_mixed_potential_cm=np.zeros((1,2,2)),dvr_mixed_momentum_imag_cm=np.zeros((1,2,2)))
    optical=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=derivative)
    times=np.arange(8193)*.125
    correlation=sum(harmonic_vibronic_correlation(m,times,temperature_K=300.,operator='FCHT',workers=1)['correlation'] for m in independent_quadratic_harmonic_models(initial,final,optical))
    exact_independent,_=tensor_correlation_profile(times,correlation,grid,sigma_cm=50.)
    pairs=[];norm=None
    for budget in [4,6,8,10,12,16,20,24,32,40,48]:
        profiles=[]
        for gg,qq,dd in [(g,kc,dc),(off,kad,derivative)]:
            h,audit,occupation=weighted_quadratic_thermofield_hamiltonian(f,np.diag(e),gg,qq,p,g0,300.,[1,1],budget,**limits)
            sources,source_audit=thermofield_optical_source_vectors(mu,dd,f,g0,occupation,[1,1],budget,audit['nuclear_states'])
            density,_=gaussian_lanczos_profile(h,mu,grid,sigma_cm=50.,maximum_steps=2400,checkpoint_steps=32,relative_l1_tolerance=1e-8,reduce_components=False,source_vectors=sources)
            profiles.append(density)
            if norm is None:norm=float(sources.multiply(sources).sum())
        pairs.append(dict(budget=budget,same_coefficient_basis=True,quadratures_qualified=True,coupled_density=profiles[0],independent_density=profiles[1]))
    r=complete_reference_response(grid,exact_independent,pairs,source_strength_au2=norm,relative_l1_tolerance=.005,independent_reference_qualified=True,matched_requests_qualified=True)
    # Separate physical oscillator eigensystems and explicit Boltzmann sum:
    # no doubled-basis or reference-completion routines enter this benchmark.
    n=72;lower=np.diag(np.sqrt(np.arange(1,n)),1);x=(lower+lower.T)/np.sqrt(2)
    h0=np.diag(600.*np.arange(n))+g0[0]*x;ei,ui=eigh(h0)
    blocks=[np.diag(600.*np.arange(n))+e[s]*np.eye(n)+g[0,s,s]*x+.5*(kc[s,0,0]-600.)*(x@x) for s in range(2)]
    hc=np.block([[blocks[0],g[0,0,1]*x],[g[0,0,1]*x,blocks[1]]]);ec,uc=eigh(hc)
    weight=np.exp(-(ei-ei[0])/(KB_CM_K*300.));weight/=weight.sum()
    optical_matrix=np.vstack([mu[s,0]*np.eye(n)+dc[0,s,0]*x for s in range(2)])
    amplitude=uc.T@optical_matrix@ui;exact=np.zeros(len(grid))
    for i in range(12):exact+=np.exp(-.5*((grid[:,None]-(ec-ei[i]))/50.)**2)@(weight[i]*amplitude[:,i]**2)/(50.*np.sqrt(2*np.pi))
    corrected_error=np.trapezoid(abs(r['coupled_density']-exact),grid)/norm
    assert r['status']=='REFERENCE_CORRECTION_CONVERGED'
    assert corrected_error<.005
    coarse=pairs[1]
    corrected=exact_independent+coarse['coupled_density']-coarse['independent_density']
    assert np.trapezoid(abs(corrected-exact),grid)<np.trapezoid(abs(coarse['coupled_density']-exact),grid)
