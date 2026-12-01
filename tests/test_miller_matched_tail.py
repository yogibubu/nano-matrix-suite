"""Infinite matched harmonic cones on the existing Miller canonical owner."""
import numpy as np
import pytest
from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
from matrix_kinetics.advanced_tunneling import miller_hdc_thermal_flux
from matrix_kinetics.rates import HC_OVER_KB_CM_K


def nf(n=1):
    w=np.r_[-100.,200.+37*np.arange(n)]
    return solve_transition_state_normal_form(TransitionStateField(w,np.zeros((n+1,)*3),
        np.zeros((n+1,)*4),barrier_energy_cm=1000.,basis_id='harmonic-cone-control'))


@pytest.mark.parametrize('modes',[1,2,3])
def test_infinite_harmonic_bath_exact_independent_of_boundary(modes):
    model=nf(modes);T=np.array([100.,300.,600.]);beta=HC_OVER_KB_CM_K/T
    common=dict(action_interval=[-2.,2.],temperatures_K=T,log_reactant_partition=np.zeros(3),
        reactant_floor_cm=0.,method='enumeration',action_points=513)
    rows=[miller_hdc_thermal_flux(model,**common,max_total_quanta=n,occupation_tail='matched_spt')
          for n in [1,2,4]]
    for row in rows[1:]:np.testing.assert_allclose(row['rates_s1'],rows[0]['rates_s1'],rtol=1e-13)
    finite=miller_hdc_thermal_flux(model,**common,max_total_quanta=1)
    excitation=np.exp(-beta[:,None]*(200+37*np.arange(modes))[None,:])
    ratio=np.prod(1-excitation,axis=1)**-1/(1+excitation.sum(axis=1))
    np.testing.assert_allclose(rows[0]['rates_s1']/finite['rates_s1'],ratio,rtol=1e-13)
    assert rows[0]['occupation_tail_details']['infinite_occupation_support']
    assert not rows[0]['global_rate_claimed']


def test_bad_tail_policy_and_reference_rejected():
    common=dict(action_interval=[-1.,1.],temperatures_K=[300.],log_reactant_partition=[0.],
        max_total_quanta=2,reactant_floor_cm=0.,method='enumeration')
    with pytest.raises(ValueError):miller_hdc_thermal_flux(nf(),**common,occupation_tail='invented')
    with pytest.raises(ValueError):miller_hdc_thermal_flux(nf(),**common,
        occupation_tail='matched_spt',tail_reference_action=2.)


def test_default_tail_does_not_restrict_legacy_action_interval():
    f=miller_hdc_thermal_flux(nf(),action_interval=[1.,2.],temperatures_K=[300.],
        log_reactant_partition=[0.],max_total_quanta=2,reactant_floor_cm=0.,method='enumeration')
    assert f['occupation_tail']=='none'


def test_anchor_budget_is_not_silently_reduced():
    with pytest.raises(MemoryError):
        miller_hdc_thermal_flux(nf(3),action_interval=[-1.,1.],temperatures_K=[300.],
            log_reactant_partition=[0.],max_total_quanta=4,reactant_floor_cm=0.,
            method='wang_landau',occupation_tail='matched_spt',maximum_enumerated_states=10)


def test_frozen_flux_observable_matches_independent_action_integral():
    from matrix_kinetics.advanced_tunneling import miller_hdc_frozen_observables
    from matrix_kinetics.rates import C_CM_S
    T=np.array([100.,300.,600.]);model=nf()
    sampled=miller_hdc_frozen_observables(model,action_interval=[-2.,2.],
        temperatures_K=T,max_total_quanta=4,reactant_floor_cm=0.,
        energies_cm=np.linspace(800,2500,341),action_order=128,
        sampling_controls=dict(energy_bins=12,window_bins=12,ladders=4,
            adaptation_steps=300000,measurement_steps=100000,burn_in_steps=10000,
            target_log_modification_factor=.001,observable_stride=64),seed=78123)
    exact=miller_hdc_thermal_flux(model,action_interval=[-2.,2.],temperatures_K=T,
        max_total_quanta=4,reactant_floor_cm=0.,log_reactant_partition=np.zeros(3),
        method='enumeration',action_points=513)
    factor=C_CM_S*np.exp(-HC_OVER_KB_CM_K/T*sampled['energy_origin_cm'])
    rates=sampled['scaled_thermal_flux']*factor
    error=sampled['scaled_thermal_flux_standard_error']*factor
    from scipy.special import expit
    beta=HC_OVER_KB_CM_K/T
    upper=C_CM_S/beta*expit(4*np.pi)*np.exp(-beta[:,None]*(1300+200*np.arange(5))[None,:]).sum(axis=1)
    target=exact['rates_s1']+upper
    assert np.all(abs(rates-target)<5*error+.003*target)
    assert not sampled['adaptive_samples_used']
    assert sampled['scaled_thermal_flux'].dtype.kind=='f'
    assert not sampled['sampling'].diagnostics['energy_range_truncated']
    assert sampled['cumulative_probability'].shape==(341,)
    assert np.all(sampled['cumulative_probability']>=0)


def test_frozen_probability_saturates_above_negative_quadratic_branch():
    from matrix_kinetics.advanced_tunneling import miller_hdc_frozen_observables
    from scipy.special import expit
    quartic=np.zeros((2,)*4);quartic[0,0,0,0]=-5.
    model=solve_transition_state_normal_form(TransitionStateField([-100.,200.],
        np.zeros((2,)*3),quartic,barrier_energy_cm=1000.,basis_id='negative-C'))
    out=miller_hdc_frozen_observables(model,action_interval=[-2.,2.],temperatures_K=[300.],
        max_total_quanta=4,reactant_floor_cm=0.,energies_cm=[0.,1e6],
        sampling_controls=dict(energy_bins=12,window_bins=12,ladders=4,
            adaptation_steps=300000,measurement_steps=100000,burn_in_steps=10000,
            target_log_modification_factor=.001,observable_stride=64),seed=78123)
    # The frozen owner normalizes to the isolated ground bin; its total DOS
    # count is itself a Monte Carlo estimate. A constant probability observable
    # must reproduce that SAME sampled count, not an exact enumeration target.
    sampled_count=np.sum(out['sampling'].density_of_states)
    assert out['cumulative_probability'][-1]==pytest.approx(sampled_count*expit(4*np.pi),rel=1e-12)
