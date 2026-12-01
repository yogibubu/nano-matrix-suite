import numpy as np
import pytest
from matrix_kinetics.master_equation.capture_matching import replace_resolved_entrance
from matrix_kinetics.master_equation.capture_matching import inherit_reactant_partition


def test_native_partition_reuses_exact_measure_without_changing_counts():
    source=dict(energy_reference='ground',temperatures_K=[200.,250.,298.,500.],
        capture=dict(partition_energy_reference='ground',reactant_log_partition_per_cm3=[2.,3.,4.,5.],crp=[1.,7.]))
    target=dict(energy_reference='ground',temperatures_K=[298.,200.],
        capture=dict(partition_energy_reference='ground',reactant_log_partition_per_cm3=[9.,9.],crp=[8.,2.]),
        product_channels=[dict(crp=[3.,4.])])
    result=inherit_reactant_partition(target,source,provenance=dict(source='native SCT-SCTST'))
    assert result['capture']['reactant_log_partition_per_cm3']==[4.,2.]
    assert result['capture']['crp']==target['capture']['crp']
    assert result['product_channels']==target['product_channels']
    assert target['capture']['reactant_log_partition_per_cm3']==[9.,9.]
    with pytest.raises(ValueError,match='exact temperatures'):
        inherit_reactant_partition(dict(target,temperatures_K=[300.]),source,provenance=dict(source='native'))
    with pytest.raises(ValueError,match='energy origins'):
        inherit_reactant_partition(dict(target,energy_reference='other'),source,provenance=dict(source='native'))


def test_entrance_replacement_preserves_common_molecular_inputs_and_exact_J():
    request=dict(schema='matrix.kinetics.master_equation.request.v1',energy_reference='ground',temperatures_K=[298.],
        wells=[dict(energy_cm=[1.,3.,1.,3.],width_cm=[2.]*4,J=[0.,0.,1.,1.])],
        capture=dict(partition_energy_reference='ground',crp=[0.]*4,reactant_log_partition_per_cm3=[7.]),
        product_channels=[dict(crp=[2.]*4)])
    e=np.arange(0.,9.);counts=np.array([np.ones(len(e)),np.ones(len(e))*3])
    result=replace_resolved_entrance(request,e,[0.,1.],counts,[0.],[1.],provenance=dict(reference='ground'))
    np.testing.assert_allclose(result['capture']['crp'],[1.,1.,3.,3.])
    assert result['product_channels']==request['product_channels']
    assert result['capture']['reactant_log_partition_per_cm3']==[7.]
    assert request['capture']['crp']==[0.]*4
    with pytest.raises(ValueError,match='physical J'):
        replace_resolved_entrance(request,e,[0.],counts[:1],[0.],[1.],provenance=dict(reference='ground'))
    with pytest.raises(ValueError,match='commensurate'):
        replace_resolved_entrance(request,e*.7,[0.,1.],counts,[0.],[1.],provenance=dict(reference='ground'))


def test_disjoint_entrance_channels_remain_additive_after_internal_convolution():
    request=dict(schema='matrix.kinetics.master_equation.request.v1',energy_reference='ground',temperatures_K=[298.],
        wells=[dict(energy_cm=[1.,3.,5.,1.,3.,5.],width_cm=[2.]*6,J=[0.,0.,0.,1.,1.,1.])],
        capture=dict(partition_energy_reference='ground',crp=[0.]*6,reactant_log_partition_per_cm3=[7.]),
        product_channels=[dict(name='carbon-product',crp=[2.]*6),dict(name='oxygen-product',crp=[3.]*6)])
    e=np.arange(0.,13.);ch=np.array([e**2,2*e]);oh=np.array([e,3*e**2])
    def convert(counts):
        return replace_resolved_entrance(request,e,[0.,1.],counts,[0.,2.,4.],[1.,2.,.5],
            provenance=dict(reference='ground',sectors='nonrotational excitations only'))
    total,left,right=convert(ch+oh),convert(ch),convert(oh)
    np.testing.assert_allclose(total['capture']['crp'],np.array(left['capture']['crp'])+right['capture']['crp'],rtol=1e-14)
    assert total['product_channels']==request['product_channels']
    assert total['capture']['reactant_log_partition_per_cm3']==[7.]


@pytest.mark.parametrize('change', ['partition','well','exit','origin','barrier','channel_source'])
def test_native_handoff_rejects_changes_to_molecular_physics(change):
    from copy import deepcopy
    from matrix_kinetics.master_equation.capture_matching import audit_native_molecular_handoff
    source=dict(energy_reference='ground',temperatures_K=[298.],
        wells=[dict(energy_cm=[0.,2.],density=[1.,4.])],
        capture=dict(partition_energy_reference='ground',reactant_log_partition_per_cm3=[7.],crp=[1.,2.]),
        product_channels=[dict(name='exit',crp=[3.,4.])],
        provenance=dict(barrier_reference=dict(barrier=6.7),native_channel_reference=dict(source='saved')))
    target=deepcopy(source)
    target['capture']['crp']=[5.,8.]
    assert audit_native_molecular_handoff(source,target)['partition_exact']
    if change=='partition':target['capture']['reactant_log_partition_per_cm3'][0]+=0.01
    elif change=='well':target['wells'][0]['density'][0]+=1
    elif change=='exit':target['product_channels'][0]['crp'][0]+=1
    elif change=='origin':target['capture']['partition_energy_reference']='shifted'
    elif change=='barrier':target['provenance']['barrier_reference']['barrier']+=1
    else:target['provenance']['native_channel_reference']['source']='other'
    with pytest.raises(ValueError,match='native'):
        audit_native_molecular_handoff(source,target)
