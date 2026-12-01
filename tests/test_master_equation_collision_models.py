import numpy as np
import pytest
from scipy.special import logsumexp
from matrix_kinetics.master_equation import (StateMeasure,PairNormalizedExponentialOperator,
    lennard_jones_collision_frequency,bath_collision_frequency,equilibrium_population,
    resolved_bath_operator)


def independent_pairs(state,temperature,alpha,frequency):
    order=np.argsort(state.energy_cm);inverse=np.argsort(order)
    energy=state.energy_cm[order];pi=state.thermal_log_weights(temperature)[order]
    n=state.size;normal=np.zeros(n)
    for h in range(n):
        terms=[0.]
        for l in range(h):
            decay=-(energy[h]-energy[l])/alpha
            terms.extend([decay,decay+pi[h]-pi[l]])
        normal[h]=logsumexp(terms)
    logs=np.full((n,n),-np.inf)
    for h in range(n):
        for l in range(h):
            value=-(energy[h]-energy[l])/alpha-normal[h]
            logs[l,h]=value
            logs[h,l]=value+pi[h]-pi[l]
    matrix=frequency*np.exp(logs)
    matrix-=np.diag(matrix.sum(axis=0))
    return matrix[np.ix_(inverse,inverse)]


@pytest.mark.parametrize('temperature,alpha',[(50,70),(300,200),(1500,450)])
def test_pair_normalization_matches_independent_dense_reference(temperature,alpha):
    energy=np.array([950,50,450,650,250],float)
    state=StateMeasure('A',energy,[100]*5,2*np.log(1+energy/100),'zero',('SAM',))
    model=PairNormalizedExponentialOperator(state,temperature,alpha,7)
    expected=independent_pairs(state,temperature,alpha,7)
    vector=np.linspace(-2,3,5)
    np.testing.assert_allclose(model.dense_matrix(),expected,atol=1e-13)
    np.testing.assert_allclose(model@vector,expected@vector,atol=1e-12)
    np.testing.assert_allclose(model.rmatvec(vector),expected.T@vector,atol=1e-12)
    np.testing.assert_allclose(model.rmatvec(np.ones(5)),0,atol=1e-13)
    np.testing.assert_allclose(model@equilibrium_population([state],temperature),0,atol=1e-13)


def test_pair_signed_log_fallback_and_zero_frequency():
    state=StateMeasure('A',[0,1,2],[1]*3,[0,600,1200],'zero',('SAM',))
    model=PairNormalizedExponentialOperator(state,300,1,7)
    assert not model._fast
    vector=np.array([-2.,3.,-4.]);expected=independent_pairs(state,300,1,7)
    np.testing.assert_allclose(model@vector,expected@vector,atol=1e-11)
    np.testing.assert_allclose(model.rmatvec(vector),expected.T@vector,atol=1e-11)
    zero=PairNormalizedExponentialOperator(state,300,1,0)
    np.testing.assert_array_equal(zero@vector,0)


def test_pair_resolved_wrapper_uses_selected_normalization():
    state=StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))
    model=resolved_bath_operator(state,300,alpha_cm=200,energy_frequency_s1=7,
                                energy_model='pair_normalized')
    direct=PairNormalizedExponentialOperator(state,300,200,7)
    np.testing.assert_allclose(model.operator@np.arange(3),direct@np.arange(3))
    with pytest.raises(ValueError,match='unknown'):
        resolved_bath_operator(state,300,alpha_cm=200,energy_frequency_s1=7,energy_model='missing')


def test_lennard_jones_frequency_mixing_and_pressure_scaling():
    parameters=dict(well_mass_amu=49,bath_mass_amu=28,well_sigma_angstrom=4,bath_sigma_angstrom=3,
                    well_epsilon_K=200,bath_epsilon_K=100)
    rate=lennard_jones_collision_frequency(300,1000,.4,**parameters)
    t=300/np.sqrt(200*100)
    omega=1.16145/t**.14874+.52487*np.exp(-.7732*t)+2.16178*np.exp(-2.43787*t)
    hard=bath_collision_frequency(300,1000,.4,well_mass_amu=49,bath_mass_amu=28,
                                 collision_diameter_angstrom=3.5)
    assert rate==pytest.approx(hard*omega)
    assert lennard_jones_collision_frequency(300,2000,.4,**parameters)==pytest.approx(2*rate)
    parameters['bath_epsilon_K']=-1
    with pytest.raises(ValueError):
        lennard_jones_collision_frequency(300,1000,.4,**parameters)


def test_chemical_mode_product_channels_close_population_loss():
    from matrix_kinetics.master_equation import MasterEquationBuilder,BathCoupledEquation
    state=StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))
    chemical=MasterEquationBuilder([state],300).add_sink('A','P',[.1]*3).add_sink('A','Q',[.2]*3).build()
    model=BathCoupledEquation(chemical,[('A',PairNormalizedExponentialOperator(state,300,200,100))])
    result=model.chemical_modes()
    assert result.valid
    np.testing.assert_allclose(result.product_rates_s1['P'],[.1],atol=1e-12)
    np.testing.assert_allclose(result.product_rates_s1['Q'],[.2],atol=1e-12)
    np.testing.assert_allclose(result.rates_s1.sum(axis=0)+sum(result.product_rates_s1.values()),0,atol=1e-12)


def test_canonical_rate_normalization_preserves_flux_closure_and_original_dynamics():
    from matrix_kinetics.master_equation import MasterEquationBuilder,BathCoupledEquation,canonicalize_mode_rates
    from scipy.special import logsumexp
    state=StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))
    chemical=MasterEquationBuilder([state],300).add_sink('A','P',[.1]*3).build()
    result=BathCoupledEquation(chemical,[('A',PairNormalizedExponentialOperator(state,300,200,100))]).chemical_modes()
    logq=logsumexp(state.thermal_log_weights(300))
    canonical=canonicalize_mode_rates(result,[state],300,[logq-np.log(2)],energy_reference='zero')
    np.testing.assert_allclose(canonical.rates_s1,result.rates_s1*2)
    np.testing.assert_allclose(canonical.product_rates_s1['P'],[.2],atol=1e-12)
    np.testing.assert_allclose(result.product_rates_s1['P'],[.1],atol=1e-12)
    with pytest.raises(ValueError,match='references'):
        canonicalize_mode_rates(result,[state],300,[logq],energy_reference='other zero')


def test_unconverged_eigenmodes_are_not_returned_as_chemical_rates(monkeypatch):
    from matrix_kinetics.master_equation import MasterEquationBuilder,BathCoupledEquation
    from matrix_kinetics.master_equation import solvers
    from scipy.sparse.linalg import ArpackNoConvergence
    n=129
    state=StateMeasure('A',np.arange(n)*10+5,[10]*n,np.zeros(n),'zero',('SAM',))
    chemical=MasterEquationBuilder([state],300).add_sink('A','P',[.1]*n).build()
    def incomplete(*args,**kwargs):
        raise ArpackNoConvergence('budget exhausted',np.array([-.1]),np.ones((n,1)))
    monkeypatch.setattr(solvers,'eigsh',incomplete)
    result=BathCoupledEquation(chemical,[]).chemical_modes()
    assert not result.valid
    assert result.rates_s1 is None
    assert 'iteration budget' in result.reason


def test_eigenmode_only_solves_defer_reachability_graph_construction():
    from matrix_kinetics.master_equation import MasterEquationBuilder,BathCoupledEquation
    state=StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))
    chemical=MasterEquationBuilder([state],300).add_sink('A','P',[.1]*3).build()
    model=BathCoupledEquation(chemical,[('A',PairNormalizedExponentialOperator(state,300,200,100))])
    assert model._connectivity is None
    assert model.chemical_modes().valid
    assert model._connectivity is None
    result=model.stationary([1,0,0])
    assert model._connectivity is not None
    assert result.sink_flux['P']==pytest.approx(1)


def test_single_state_pair_kernel_has_only_null_collisions():
    state=StateMeasure('A',[50],[100],[0],'zero',('SAM',))
    model=PairNormalizedExponentialOperator(state,300,200,100)
    np.testing.assert_array_equal(model@np.ones(1),[0])


def test_mixture_normalizes_joint_proposals_and_retains_full_tails():
    from matrix_kinetics.master_equation.collision_models import PairNormalizedMixtureOperator
    from matrix_kinetics.master_equation import StateMeasure
    states=StateMeasure('A',[50,150,250,350],[100]*4,np.log([1,2,4,8]),'zero',('SAM',))
    alpha=np.array([80.,300.]);weights=np.array([.7,.3]);frequency=1500.
    kernel=PairNormalizedMixtureOperator(states,300,alpha,weights,frequency)
    energy=states.energy_cm;thermal=np.exp(states.thermal_log_weights(300))
    # Independent literal pair-normalization formula, no recurrence reuse.
    downward=np.exp(-(energy[None,:]-energy[:,None])[:,:,None]/alpha)@weights
    factors=np.ones(4)
    for high in range(1,4):
        factors[high]=1/(1+sum(downward[low,high]*(1+thermal[high]/thermal[low]) for low in range(high)))
    expected=np.zeros((4,4))
    for high in range(1,4):
        for low in range(high):
            expected[low,high]=frequency*factors[high]*downward[low,high]
            expected[high,low]=expected[low,high]*thermal[high]/thermal[low]
    np.fill_diagonal(expected,-expected.sum(axis=0))
    np.testing.assert_allclose(kernel.dense_matrix(),expected,rtol=3e-14,atol=1e-12)
    vector=np.array([.7,-.2,.4,2.])
    np.testing.assert_allclose(kernel@vector,expected@vector,rtol=3e-14,atol=1e-12)
    np.testing.assert_allclose(kernel.rmatvec(vector),expected.T@vector,rtol=3e-14,atol=1e-12)
    np.testing.assert_allclose(kernel@thermal,0,atol=1e-11)


def test_recursive_down_exact_normalization_including_elastic_proposals():
    from matrix_kinetics.master_equation.collision_models import RecursiveDownExponentialOperator
    from matrix_kinetics.master_equation import StateMeasure
    states=StateMeasure('A',[50,150,250,350],[100]*4,np.log([1,2,4,8]),'zero',('SAM',))
    frequency=1500.;alpha=80.
    kernel=RecursiveDownExponentialOperator(states,300,alpha,frequency)
    matrix=kernel.dense_matrix();energy=states.energy_cm;thermal=np.exp(states.thermal_log_weights(300))
    # Native recursion guarantees total attempted probability one including
    # the elastic event at every source energy.
    np.testing.assert_allclose(-matrix.diagonal()/frequency+np.exp(kernel._log_pair),1,atol=2e-15)
    for high in range(1,4):
        for low in range(high):
            expected=frequency*np.exp(kernel._log_pair[high]-(energy[high]-energy[low])/alpha)
            assert matrix[low,high]==pytest.approx(expected,rel=2e-14)
            assert matrix[high,low]==pytest.approx(expected*thermal[high]/thermal[low],rel=2e-14)
    vector=np.array([.7,-.2,.4,2.])
    np.testing.assert_allclose(kernel@vector,matrix@vector,rtol=3e-14,atol=1e-12)
    np.testing.assert_allclose(kernel.rmatvec(vector),matrix.T@vector,rtol=3e-14,atol=1e-12)


def test_unseparated_chemical_modes_do_not_expose_unqualified_rate_matrices():
    from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation
    states=StateMeasure('A',[50,150],[100,100],[0,0],'zero',('SAM',))
    model=BathCoupledEquation(MasterEquationBuilder([states],300).add_sink('A','P',[2,10]).build(),[])
    result=model.chemical_modes()
    assert not result.valid and result.separation_ratio==pytest.approx(5)
    assert result.rates_s1 is None and result.product_rates_s1 is None
    for parameters in (dict(minimum_separation=-1),dict(residual_tolerance=0),dict(residual_tolerance=float('nan'))):
        with pytest.raises(ValueError,match='positive finite'):model.chemical_modes(**parameters)
