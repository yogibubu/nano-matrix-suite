from dataclasses import replace
import numpy as np
from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
from matrix_kinetics.primary_channel_policy import plan_primary_channels


def form(freq):
    n=len(freq)
    return solve_transition_state_normal_form(TransitionStateField(freq,np.zeros((n,)*3),np.zeros((n,)*4),basis_id='test-fixed-basis'))


def test_harmonic_bath_uses_same_certified_core():
    nf=form([-100.,60.]);states=np.arange(4)[:,None]
    result=plan_primary_channels(nf,states)
    assert result['route']=='certified_local_sctst'
    assert result['primary_modes']==[0]
    assert result['all_supplied_states_retained']


def test_failed_core_promotes_mode_without_deleting_or_clipping():
    nf=form([-100.,60.]);poly=dict(nf.polynomial);poly[(1,1,1,1)]=-150.;nf=replace(nf,polynomial=poly)
    original=dict(nf.polynomial);states=np.arange(3)[:,None]
    result=plan_primary_channels(nf,states)
    assert result['route']=='coupled_primary_scattering'
    assert result['promoted_transverse_modes']==[1]
    assert result['primary_modes']==[0,1]
    assert result['bath_state_count']==3
    assert result['minimum_action_slope_at_zero_cm']<0
    assert not result['negative_slopes_clipped'] and nf.polynomial==original


def test_tail_failure_does_not_invent_transverse_primary():
    nf=form([-100.,60.]);poly=dict(nf.polynomial);poly[(2,2,0,0)]=200.;nf=replace(nf,polynomial=poly)
    result=plan_primary_channels(nf,np.array([[0],[1]]),action_interval=(-1.,1.))
    assert result['route']=='sctst_with_tail_continuation'
    lo,hi=result['certified_common_core_interval']
    assert -.25<lo<0<hi<.25
    assert not result['requires_coupled_primary_surface']


def test_near_degenerate_mode_group_is_preserved():
    nf=form([-100.,60.,65.]);poly=dict(nf.polynomial);poly[(1,1,1,1,0,0)]=-150.;nf=replace(nf,polynomial=poly)
    result=plan_primary_channels(nf,np.array([[0,0],[1,0],[0,1]]))
    assert result['promoted_transverse_modes']==[1,2]


def test_registered_miller_owner_dispatches_qualified_coupled_fallback(tmp_path,monkeypatch):
    import json
    import pytest
    from dataclasses import asdict
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    import matrix_trinity.transition_state as ts
    import matrix_kinetics.coupled_workflow as coupled
    from matrix_kinetics.tunneling_workflow import run_advanced_tunneling_workflow
    native=SonicVPT2Input(np.diag([-100/CM_PER_HARTREE,(200/HESSIAN_EIGENVALUE_TO_CM)**2]),
        np.zeros((2,)*3),np.zeros((2,)*4),np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete')
    request=vibronic_json_value(dict(schema='matrix.kinetics.advanced_tunneling_request.v1',method='miller',
        basis_id='synthetic-esalc-i',saddle_field=asdict(native),electronic_barrier_cm=1000.,
        energies_cm=[1050.,1100.,1150.],bath_states=[[0],[1],[2]],transmission={'action_interval':[-2.,2.]}))
    nf=form([-100.,60.]);poly=dict(nf.polynomial);poly[(1,1,1,1)]=-150.
    nf=replace(nf,polynomial=poly,field=replace(nf.field,basis_id=request['basis_id']))
    monkeypatch.setattr(ts,'solve_transition_state_normal_form',lambda *a,**k:nf)
    source=tmp_path/'coupled.json';source.write_text(json.dumps(dict(parent_basis_id=request['basis_id'],primary_modes=[0,1])))
    out=tmp_path/'coupled_result.json';out.write_text(json.dumps(dict(molecular_rate_qualified=False)))
    seen=[]
    monkeypatch.setattr(coupled,'run_coupled_operator_request',lambda p:(seen.append(p) or out))
    request['coupled_operator_request']=str(source)
    result=run_advanced_tunneling_workflow(request)
    assert result['requested_method']=='miller'
    assert result['method']=='coupled_primary_scattering'
    assert result['primary_channel_plan']['primary_modes']==[0,1]
    assert seen==[source]
    request['thermal_flux']={}
    with pytest.raises(ValueError,match='explicit HDC'):
        run_advanced_tunneling_workflow(request)
    del request['thermal_flux']
    request['rate_integration']={}
    with pytest.raises(ValueError,match='own its statistical completion'):
        run_advanced_tunneling_workflow(request)
    del request['rate_integration']
    source.write_text(json.dumps(dict(parent_basis_id='different molecule',primary_modes=[0,1])))
    with pytest.raises(ValueError,match='share the molecular basis'):
        run_advanced_tunneling_workflow(request)
