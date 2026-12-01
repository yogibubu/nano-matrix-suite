import numpy as np
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder
from matrix_kinetics.master_equation.conformers import group_conformers


def test_automatic_lumpable_conformers_are_compressed_with_zero_leakage():
    blocks=[StateMeasure(name,[50,150],[100,100],np.log([factor,2*factor]),'zero',('SAM',))
            for name,factor in [('A',1),('B',2),('C',3)]]
    builder=MasterEquationBuilder(blocks,300)
    builder.add_isomerization('A','B',[0,1],[0,1],[1e-9,2e-9])
    builder.add_isomerization('B','C',[0,1],[0,1],[3e-9,6e-9])
    for block in blocks:builder.add_sink(block.well,'P',[.2,.4])
    result=group_conformers(builder.build(),observation_time_s=2)
    assert len(result.groups)==1 and result.reduction.qualified
    roundoff=64*np.finfo(float).eps*max(abs(builder.build().generator.diagonal()))*2
    assert result.reduction.population_error_bound<roundoff
    assert result.search_complete
    np.testing.assert_allclose(np.exp(result.reduction.equation.blocks[0].log_counts),[6,12])


def test_automatic_grouping_retains_incompatible_dynamics_and_honors_budget():
    blocks=[StateMeasure(name,[50],[100],[0],'zero',('SAM',)) for name in ('A','B','C')]
    builder=MasterEquationBuilder(blocks,300)
    for i,block in enumerate(blocks):builder.add_sink(block.well,'P',[i+1])
    result=group_conformers(builder.build(),observation_time_s=1,maximum_candidates=1)
    assert len(result.groups)==3 and not result.search_complete
    assert result.candidate_evaluations==1
