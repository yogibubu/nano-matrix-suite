"""Fixed-saddle validity routing and complete canonical path partitions."""
import numpy as np
import pytest
from matrix_kinetics.variational_path import canonical_variational_path_flux,fixed_saddle_or_path_route
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K


def test_harmonic_limit_matches_tst_and_cvt_never_exceeds_grid_tst():
    s=np.linspace(-1,1,21);T=np.array([300.,600.]);beta=HC_OVER_KB_CM_K/T
    V=1000-200*s*s;logz=np.full((len(s),len(T)),-3.);q=np.array([-2.,-1.])
    result=canonical_variational_path_flux(s,V,logz,temperatures_K=T,log_reactant_partition=q)
    np.testing.assert_allclose(result['log_rates'],np.log(C_CM_S/beta)-3-beta*1000-q)
    assert np.all(result['dividing_surface_indices']==10)
    logz[:,0]+=.5*s
    result=canonical_variational_path_flux(s,V,logz,temperatures_K=T,log_reactant_partition=q)
    assert np.all(result['log_rates']<=result['log_surface_rates'][10])
    assert result['dividing_surface_arc'][0]!=0


def test_endpoint_or_invalid_input_is_not_a_rate():
    with pytest.raises(ValueError,match='endpoint'):
        canonical_variational_path_flux([-1,0,1],[0,1,2],np.zeros((3,1)),temperatures_K=[300],log_reactant_partition=[0])
    with pytest.raises(ValueError,match='matching'):
        canonical_variational_path_flux([-1,0,1],[0,1,0],np.zeros((3,2)),temperatures_K=[300],log_reactant_partition=[0])


def test_invalid_excited_bath_is_routed_without_changing_or_deleting_channels():
    from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
    from dataclasses import replace
    nf=solve_transition_state_normal_form(TransitionStateField([-100.,60.],np.zeros((2,)*3),np.zeros((2,)*4)))
    key=(1,1,1,1);poly=dict(nf.polynomial);poly[key]=-150.
    nf=replace(nf,polynomial=poly)
    basis=np.array([[0],[1]])
    original=dict(nf.polynomial)
    route=fixed_saddle_or_path_route(nf,basis,(-.5,.5))
    assert route['route']=='canonical_variational_path'
    assert route['channels_removed'] is False and nf.polynomial==original
    harmonic=solve_transition_state_normal_form(TransitionStateField([-100.,60.],np.zeros((2,)*3),np.zeros((2,)*4)))
    assert fixed_saddle_or_path_route(harmonic,basis,(-.5,.5))['route']=='canonical_sctst'
