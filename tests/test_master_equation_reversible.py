import numpy as np
import pytest
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation
from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K,C_CM_S
from matrix_kinetics.master_equation.reversible import reversible_dense_factor


def measure(name,n=160,multiplicity=1.):
    energy=np.arange(n)*10.+5
    return StateMeasure(name,energy,np.full(n,10.),HC_OVER_KB_CM_K*energy/300+np.log(multiplicity),'zero',('SAM','rotation'))


def complete_bath(builder,state,rate=100.):
    i,j=np.triu_indices(state.size,1)
    return builder.add_thermal_pairs(state.well,i,j,np.full(len(i),rate/state.size))


def test_dense_slow_mode_and_gap_have_known_complete_graph_solution():
    s=measure('A');b=complete_bath(MasterEquationBuilder([s],300),s)
    q=b.add_sink('A','P',np.full(s.size,.1)).build()
    cse=BathCoupledEquation(q,[]).chemical_modes(maximum_iterations=30)
    assert cse.valid
    np.testing.assert_allclose(cse.eigenvalues_s1,[-.1,-100.1],rtol=1e-10)
    np.testing.assert_allclose(cse.product_rates_s1['P'],[.1],atol=1e-12)


def test_dense_two_well_modes_match_exact_chemical_aggregate():
    a,b=measure('A',80),measure('B',80,2.)
    builder=MasterEquationBuilder([a,b],300)
    for block in (a,b):complete_bath(builder,block)
    flux=.03*np.exp(a.log_counts)/(10*C_CM_S)
    builder.add_isomerization('A','B',np.arange(80),np.arange(80),flux)
    q=builder.add_sink('A','P',np.full(80,.1)).add_sink('B','Q',np.full(80,.2)).build()
    cse=BathCoupledEquation(q,[]).chemical_modes(maximum_iterations=50)
    assert cse.valid
    np.testing.assert_allclose(cse.rates_s1,[[-.13,.015],[.03,-.215]],atol=2e-12)
    np.testing.assert_allclose(cse.product_rates_s1['P'],[.1,0],atol=2e-12)
    np.testing.assert_allclose(cse.product_rates_s1['Q'],[0,.2],atol=2e-12)


def test_reversible_factor_memory_bound_and_nonreversible_fallback():
    s=measure('A',12);q=complete_bath(MasterEquationBuilder([s],300),s).add_sink('A','P',np.ones(12)).build()
    weights=np.exp(s.thermal_log_weights(300));f=reversible_dense_factor(q.generator,weights)
    assert f is not None
    source=np.arange(1.,13.)
    np.testing.assert_allclose(f.solve_population(source),np.linalg.solve(-q.generator.toarray(),source),rtol=1e-12)
    assert reversible_dense_factor(q.generator,weights,maximum_bytes=1) is None
    bad=q.generator.copy();bad[0,1]*=2
    assert reversible_dense_factor(bad,weights) is None


def test_directed_network_keeps_generic_stationary_solution():
    s=measure('A',3);b=MasterEquationBuilder([s],300)
    b.add_directed_transitions('A','A',[0,1,2],[1,2,0],[1,2,3])
    q=b.add_sink('A','P',[.1,.2,.3]).build();source=np.ones(3)
    np.testing.assert_allclose(q.stationary(source).population,np.linalg.solve(-q.generator.toarray(),source),rtol=1e-12)


def test_chunk_assembly_copies_inputs_and_sums_duplicate_transfers():
    s=measure('A',3);b=MasterEquationBuilder([s],300)
    source=np.array([0,0]);target=np.array([1,1]);rates=np.array([2.,3.])
    b.add_directed_transitions('A','A',source,target,rates)
    source[:]=2;target[:]=0;rates[:]=100
    q=b.add_sink('A','P',[1,1,1]).build()
    assert q.generator[1,0]==5
    q2=b.build();np.testing.assert_allclose(q.generator.toarray(),q2.generator.toarray())


def test_fully_injected_disconnected_closed_component_is_still_rejected():
    s=measure('A',3);q=MasterEquationBuilder([s],300).add_sink('A','P',[1,0,1]).build()
    with pytest.raises(ValueError,match='closed component'):q.stationary([1,1,1])
