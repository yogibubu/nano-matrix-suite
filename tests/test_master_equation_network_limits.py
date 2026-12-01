import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder
from matrix_kinetics.master_equation.limits import thermal_network_limit,multiwell_pressure_limits


def network():
    blocks=[StateMeasure(name,[50,150],[100,100],np.log(count),'zero',('SAM',))
            for name,count in [('A',[1,3]),('B',[2,4])]]
    builder=MasterEquationBuilder(blocks,300)
    builder.add_isomerization('A','B',[0,1],[0,1],[1e-10,2e-10])
    builder.add_sink('A','P',[.2,2]);builder.add_sink('B','Q',[.5,1])
    return builder.build()


def test_multiwell_thermal_limit_matches_increasing_intrawell_collision_rates():
    chemical=network();limit=thermal_network_limit(chemical);embedding=limit['state_embedding']
    reduced=limit['equation'];source=np.array([1.,0,0,0]);well_source=np.array([1.,0])
    target=reduced.stationary(well_source)
    errors=[]
    for frequency in (1e3,1e5,1e7):
        builder=MasterEquationBuilder(chemical.blocks,300)
        for b in chemical.blocks:
            builder.add_thermal_pairs(b.well,[0],[1],[frequency])
        collision=builder.build()
        # Independent literal sparse full generator, solved directly here.
        actual=spsolve(-(chemical.generator+collision.generator),source)
        errors.append(max(abs(sum(actual[:2])-target.population[0]),abs(sum(actual[2:])-target.population[1])))
    assert errors[2]<errors[1]/50 and errors[1]<errors[0]/50
    assert errors[-1]<1e-7
    assert reduced.diagnostics()['conservation_relative']<1e-14
    assert reduced.diagnostics()['detailed_balance_relative']<1e-14
    assert np.allclose(embedding.sum(axis=0),1)


def test_multiwell_limits_close_all_product_probabilities():
    result=multiwell_pressure_limits(network(),[1,0,0,0])
    for key in ('zero_bath','complete_intrawell_thermalization'):
        assert sum(result[key]['probabilities'].values())==pytest.approx(1)
        assert result[key]['closure']<1e-12
    assert result['zero_bath']['probabilities']!=result['complete_intrawell_thermalization']['probabilities']
