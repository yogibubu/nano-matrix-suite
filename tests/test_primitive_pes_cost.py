import numpy as np
import pytest
from matrix_architect.primitive_pes_cost import PESCostPolicy,minimize_primitive_pes_cost

def test_cost_selection_and_group_removal_preserve_signal_and_freezing():
 rng=np.random.default_rng(32);n,d,c=24,2,4
 e=rng.normal(size=(n,c));g=rng.normal(size=(n,d,c));h=rng.normal(size=(n,d,d,c));h=(h+h.swapaxes(1,2))/2
 coeff=np.array([.3,.2,0.,0.]);y=e@coeff;dy=g@coeff;ddy=np.einsum('nijk,k->nij',h,coeff)
 limits={k:dict(rms=1e-7,maximum=1e-6) for k in ('energy','gradient','hessian')}
 options=dict(candidates=range(18),calibration=range(18,24),error_limits=limits,
  policy=PESCostPolicy(energy_scale=1.,gradient_scale=1.,hessian_scale=1.,batch_size=2,minimum_points=2))
 r=minimize_primitive_pes_cost(e,g,h,y,dy,ddy,[(0,),(0,1),(0,1,2),(0,1,2,3)],**options)
 assert r['accepted'];assert len(r['selected_eg'])<18
 assert r['selected_hessians']==[]
 assert set(r['selected_hessians'])<=set(r['selected_eg'])
 assert 2 not in r['retained_columns'] and 3 not in r['retained_columns']
 np.testing.assert_allclose(r['fits'][-1].coefficients,coeff,atol=1e-7)
 np.testing.assert_array_equal(r['fits'][0].coefficients,r['fits'][1].coefficients)
 # Ranking is unchanged if target values change; only its stopping may change.
 changed=minimize_primitive_pes_cost(e,g,h,y*2,dy*2,ddy*2,[(0,),(0,1),(0,1,2),(0,1,2,3)],**options)
 assert r['acquisition'][0]==changed['acquisition'][0]
 assert all(a['point']<18 for a in r['acquisition'])

def test_inadequate_support_is_not_accepted_and_partitions_are_disjoint():
 e=np.ones((8,1));g=np.zeros((8,1,1));h=np.zeros((8,1,1,1));y=np.arange(8.)
 limits={k:dict(rms=1e-8,maximum=1e-8) for k in ('energy','gradient','hessian')}
 options=dict(error_limits=limits,policy=PESCostPolicy(batch_size=2,minimum_points=2))
 r=minimize_primitive_pes_cost(e,g,h,y,g[:,:,0],h[:,:,:,0],[(0,)],candidates=range(6),calibration=range(6,8),**options)
 assert not r['accepted']
 with pytest.raises(ValueError,match='Disjoint'):
  minimize_primitive_pes_cost(e,g,h,y,g[:,:,0],h[:,:,:,0],[(0,)],candidates=range(6),calibration=range(5,8),**options)

def test_model_jet_control_prevents_calibration_invisible_coupling_removal():
    rng=np.random.default_rng(17);n=16;e=rng.normal(size=(n,2));g=rng.normal(size=(n,1,2));h=np.zeros((n,1,1,2))
    e[12:,:]*=1e-12;g[12:,:,:]*=1e-12;coeff=np.array([.3,.2]);y=e@coeff;dy=g@coeff;ddy=np.full((n,1,1),np.nan)
    options=dict(candidates=range(12),calibration=range(12,16),error_limits={k:dict(rms=1e-7,maximum=1e-6) for k in ('energy','gradient')},policy=PESCostPolicy(energy_scale=1.,gradient_scale=1.,hessian_scale=1.,batch_size=2,minimum_points=2))
    loose=minimize_primitive_pes_cost(e,g,h,y,dy,ddy,[(0,),(0,1,2)],**options)
    guarded=minimize_primitive_pes_cost(e,g,h,y,dy,ddy,[(0,),(0,1,2)],compression_control_design=np.eye(2),**options)
    assert loose['accepted'] and guarded['accepted']
    assert 1 not in loose['retained_columns'] and 1 in guarded['retained_columns']
    np.testing.assert_allclose(guarded['fits'][0].coefficients,coeff,atol=1e-8)
