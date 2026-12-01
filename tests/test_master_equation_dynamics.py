from pathlib import Path
import importlib
import sys
import types
import numpy as np
import pytest
from scipy.sparse import csc_matrix
from matrix_kinetics.master_equation import (StateMeasure,MasterEquationBuilder,BathCoupledEquation,
    ExponentialDownOperator,equilibrium_population,rates_from_crp)
from matrix_kinetics.master_equation.dynamics import (evolve,prepare_population,absorption_probabilities,
    resolved_product_observable,bound_population)
from matrix_kinetics.master_equation.driving import (add_radiative_transitions,add_gvpt2_radiation,
    add_association_reservoir)


def state():
    return StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))


def resident_trinity():
    name='_master_equation_reference_trinity'
    if name not in sys.modules:
        package=types.ModuleType(name)
        package.__path__=[str(Path(__file__).resolve().parents[1]/'packages/matrix-trinity/src/matrix_trinity')]
        sys.modules[name]=package
    return (importlib.import_module(name+'.gvpt2_rates'),importlib.import_module(name+'.radiative_cascade'))


def test_driven_sparse_dynamics_and_integrated_sinks_match_closed_form():
    s=StateMeasure('A',[50],[100],[0],'zero',('SAM',))
    eq=MasterEquationBuilder([s],300).add_sink('A','P',[2]).add_sink('A','Q',[1]).build()
    times=np.array([0,.1,1,4.])
    result=evolve(eq,[1],times,source=[4])
    expected=4/3+(1-4/3)*np.exp(-3*times)
    np.testing.assert_allclose(result.populations[:,0],expected,atol=2e-14)
    total=1+4*times-expected
    np.testing.assert_allclose(result.integrated_observables['P'][:,0],total*2/3,atol=2e-14)
    np.testing.assert_allclose(result.integrated_observables['Q'][:,0],total/3,atol=2e-14)
    assert result.maximum_conservation_error<1e-14


def test_driven_matrix_free_dynamics_matches_thermal_closed_form():
    s=state();pi=equilibrium_population([s],300)
    chemical=MasterEquationBuilder([s],300).add_sink('A','P',[2]*3).build()
    eq=BathCoupledEquation(chemical,[('A',ExponentialDownOperator(s,300,200,10))])
    times=np.array([0,.1,1,4.])
    result=evolve(eq,pi,times,source=4*pi)
    total=2-np.exp(-2*times)
    np.testing.assert_allclose(result.populations,total[:,None]*pi[None,:],atol=1e-12)
    assert result.maximum_conservation_error<1e-12


def test_resolved_product_counts_and_external_allocation_close_scalar_yield():
    s=state();rates=np.array([1.,2.,3.])
    eq=MasterEquationBuilder([s],300).add_sink('A','P',rates).build()
    initial=np.array([.2,.3,.5]);times=np.array([0,.1,1.])
    allocation=csc_matrix([[1,.5,0],[0,.5,1]])
    resolved=resolved_product_observable(eq,'P',allocation)
    result=evolve(eq,initial,times,resolved_products=['P'],observables={'product_bins':resolved})
    expected=initial[None,:]*(1-np.exp(-times[:,None]*rates))
    np.testing.assert_allclose(result.integrated_observables['resolved:P'],expected,atol=2e-14)
    np.testing.assert_allclose(result.integrated_observables['product_bins'],expected@allocation.T,atol=2e-14)
    np.testing.assert_allclose(result.integrated_observables['P'][:,0],expected.sum(axis=1),atol=2e-14)
    with pytest.raises(ValueError,match='sum to one'):
        resolved_product_observable(eq,'P',allocation*.5)
    with pytest.raises(ValueError,match='real'):
        evolve(eq,initial,times,observables={'bad':allocation.astype(complex)*(1+1j)})


def test_preparations_preserve_state_counts_windows_and_well_weights():
    a=state();b=StateMeasure('B',a.energy_cm,a.width_cm,a.log_counts+np.log(2),a.reference,a.sectors)
    p=prepare_population([a,b],energy_window_cm=(100,300),well_weights={'A':.25,'B':.75})
    np.testing.assert_allclose(p,[0,.1,.15,0,.3,.45])
    np.testing.assert_allclose(prepare_population([a,b],temperature_K=300),equilibrium_population([a,b],300))
    with pytest.raises(ValueError,match='no available'):
        prepare_population([a],energy_window_cm=(1000,2000))
    angular=StateMeasure('J',[100,100,200],[50]*3,np.log([1,2,3]),'zero',('SAM','rotation'),[0,.5,1])
    np.testing.assert_array_equal(prepare_population([angular],j_values=[.5]),[0,1,0])


def test_eventual_absorption_and_finite_bound_population_remain_distinct():
    s=state();eq=MasterEquationBuilder([s],300).add_sink('A','P',[1,2,3]).build()
    initial=np.array([.2,.3,.5]);result=absorption_probabilities(eq,initial)
    assert result['probabilities']['P']==pytest.approx(1)
    assert result['mean_residence_time_s']==pytest.approx(.2+.3/2+.5/3)
    trajectory=evolve(eq,initial,[0,.1,1])
    bound=bound_population(eq,trajectory,{'A':200})
    np.testing.assert_allclose(bound['A'],trajectory.populations[:,:2].sum(axis=1))
    assert bound['A'][-1]>0
    assert result['probabilities']['P']>bound['A'][-1]


def test_gvpt2_radiation_reuses_resident_reference_and_matches_cascade():
    reference_module,cascade_module=resident_trinity()
    energies=np.array([0.,100.,300.]);pairs=np.array([[2,1],[1,0],[2,0]])
    A=np.array([2.,1.,.5])
    reference=reference_module.GVPT2RateReference(np.arange(3)[:,None],energies,pairs,A,np.ones(3,bool),'ESALC-I:reference')
    s=StateMeasure('A',energies,[1]*3,[0]*3,'zero',('SAM',),kind='levels')
    builder=MasterEquationBuilder([s],300)
    coupling=add_gvpt2_radiation(builder,'A',reference)
    times=[0,.1,1,50]
    trajectory=evolve(builder.build(),[0,0,1],times,observables={'photons':coupling.emission_observable})
    resident=cascade_module.solve_downward_cascade(energies,pairs,A,[0,0,1],times_s=times)
    np.testing.assert_allclose(trajectory.integrated_observables['photons'][-1],resident.integrated_photon_yields,atol=1e-12)
    np.testing.assert_allclose(trajectory.populations[-1],resident.terminal_population,atol=1e-12)
    emitted=trajectory.integrated_observables['photons']@coupling.photon_wavenumbers_cm
    np.testing.assert_allclose(emitted,300-trajectory.populations@energies,atol=1e-10)


def test_thermal_photon_field_obeys_einstein_balance_with_degeneracy():
    s=StateMeasure('A',[0,100],[1,1],np.log([1,3]),'zero',('SAM',),kind='levels')
    builder=MasterEquationBuilder([s],300)
    coupling=add_radiative_transitions(builder,'A',[[0,1]],[1],radiation_temperature_K=300,level_degeneracies=[1,3])
    eq=builder.build();pi=equilibrium_population([s],300)
    assert coupling.upward_rates_s1[0]/coupling.downward_rates_s1[0]==pytest.approx(3*np.exp(-1.438776877*100/300))
    assert eq.diagnostics()['detailed_balance_relative']<1e-14
    np.testing.assert_allclose(evolve(eq,[1,0],[0,5]).populations[-1],pi,atol=1e-12)


def test_nonthermal_field_energy_ledger_and_nonreversible_solver_guard():
    s=StateMeasure('A',[0,100,300],[1]*3,[0]*3,'zero',('SAM',),kind='levels')
    builder=MasterEquationBuilder([s],300)
    coupling=add_radiative_transitions(builder,'A',[[0,1],[1,2],[0,2]],[1,2,.5],photon_occupations=[.2,1,3])
    eq=builder.build();times=[0,.1,1,3]
    result=evolve(eq,[0,0,1],times,observables={'emission':coupling.emission_observable,'absorption':coupling.absorption_observable})
    photon_energy=(result.integrated_observables['emission']-result.integrated_observables['absorption'])@coupling.photon_wavenumbers_cm
    np.testing.assert_allclose(photon_energy,300-result.populations@s.energy_cm,atol=1e-10)
    with pytest.raises(ValueError,match='reversible'):
        BathCoupledEquation(eq,[]).chemical_modes()


def test_exact_degeneracy_is_supported_for_resolved_levels_not_crp_density():
    s=StateMeasure('A',[0,0,100],[1]*3,[0]*3,'zero',('SAM',),kind='levels')
    builder=MasterEquationBuilder([s],300)
    add_radiative_transitions(builder,'A',[[0,2],[1,2]],[1,1])
    result=evolve(builder.build(),[0,0,1],[0,20])
    np.testing.assert_allclose(result.populations[-1],[.5,.5,0],atol=1e-12)
    with pytest.raises(ValueError,match='energy grains'):
        rates_from_crp(s,[1,1,1])
    with pytest.raises(ValueError,match='resolved'):
        add_radiative_transitions(MasterEquationBuilder([state()],300),'A',[[0,1]],[1])


def test_association_reservoir_recovers_thermodynamic_equilibrium():
    s=state();builder=MasterEquationBuilder([s],300)
    exchange=add_association_reservoir(builder,'A',[1e-12,2e-12,3e-12],reactant_log_partition_per_cm3=35,
        concentrations_cm3=[2e8,5e7],return_channel='return')
    eq=builder.build();result=eq.stationary(exchange.source_cm3_s)
    expected=np.exp(s.thermal_log_weights(300)-35)*1e16
    np.testing.assert_allclose(result.population,expected,rtol=1e-14)
    assert exchange.source_cm3_s.sum()==pytest.approx(exchange.capture_rate_cm3_molecule_s*1e16)


def test_directed_transition_endpoints_are_validated():
    builder=MasterEquationBuilder([state()],300)
    with pytest.raises(ValueError): builder.add_directed_transitions('A','A',[0],[0],[1])
    with pytest.raises(ValueError): builder.add_directed_transitions('A','A',[-1],[1],[1])
    with pytest.raises(ValueError): builder.add_directed_transitions('A','A',[0.],[1.],[1])
