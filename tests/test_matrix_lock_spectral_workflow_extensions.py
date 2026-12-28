"""Bounded regression for channel profiles, competing maps and review provenance."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

from matrix_rovib import (voigt_response,SpectralProfileContext,fit_native_spectral_profile,
    build_assignment_review,record_assignment_decision,reviewed_assignment_report,
    compare_assignment_hypotheses,read_lam_rotation_surface)

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/reports/lock_initial_assignment_20261020'


class Lines:
    variables=[dict(name='center',path='center')]
    def evaluate(self,x):
        return np.array([x[0],x[0]+.18]),np.ones((2,1)),np.array([1.+.1*x[0],.6]),np.array([[.1],[0.]])
    def promote_accepted(self,x):pass


def test_voigt_and_instrument_analytic_response():
    x=np.linspace(-1,1,151)
    p,dx,ds,dg=voigt_response(x,.12,.07)
    h=1e-6
    for derivative,plus,minus in [(dx,voigt_response(x+h,.12,.07)[0],voigt_response(x-h,.12,.07)[0]),
        (ds,voigt_response(x,.12+h,.07)[0],voigt_response(x,.12-h,.07)[0]),
        (dg,voigt_response(x,.12,.07+h)[0],voigt_response(x,.12,.07-h)[0])]:
        np.testing.assert_allclose(derivative,(plus-minus)/(2*h),rtol=1e-7,atol=1e-8)
    names=['amplitude','gaussian_sigma_MHz','lorentz_hwhm_MHz','baseline','slope_per_MHz','frequency_offset_MHz']
    variables=Lines.variables+[dict(path='profile.'+n) for n in names]
    context=SpectralProfileContext(Lines(),x,dict(instrument=dict(gaussian_sigma_MHz=.03,offsets_MHz=[-.03,.02],weights=[1,2])),variables)
    values=np.array([.02,2.,.12,.07,.05,.01,.003]);analytical=context.evaluate(values)['jacobian']
    for i in range(len(values)):
        step=np.eye(len(values))[i]*h
        numeric=(context.evaluate(values+step)['values']-context.evaluate(values-step)['values'])/(2*h)
        np.testing.assert_allclose(analytical[:,i],numeric,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError):voigt_response(x,0.,.1)


def native_profile_configuration():
    from matrix_rovib.spectral_profile import _NativeLines
    original=json.loads((EVIDENCE/'result.json').read_text())
    request=json.loads((EVIDENCE/'configuration.json').read_text())['fit_request']
    # Five physical native lines in separate recorded windows; no fake centroids.
    request['observations']=original['refinement']['observations'][:5]
    for v in request['variables']:v['initial']=0.
    request['options']={'tracking':'overlap','jacobian_scheme':'analytic'}
    request['profile_weight_mode']='fixed'
    surface=read_lam_rotation_surface(EVIDENCE/'surface.npz')
    native=_NativeLines(surface,request)
    x0=np.array([v['initial'] for v in native.variables]);truth=x0.copy();truth[0]=.02;truth[1]=.01
    centers=native.evaluate(truth)[0]
    x=np.unique(np.concatenate([np.linspace(f-.7,f+.7,51) for f in centers]))
    profile=dict(parameters=dict(amplitude=2.,gaussian_sigma_MHz=.07,lorentz_hwhm_MHz=.02,baseline=.03),
        instrument=dict(gaussian_sigma_MHz=.015,offsets_MHz=[-.01,.01],weights=[1,1]))
    variables=native.variables+[dict(name='amp',path='profile.amplitude'),dict(name='width',path='profile.gaussian_sigma_MHz'),dict(name='base',path='profile.baseline')]
    context=SpectralProfileContext(native,x,profile,variables)
    # Set normalization on the declared initial model before evaluating truth.
    context.evaluate(np.r_[x0,2.,.07,.03])
    signal=context.evaluate(np.r_[truth,2.,.07,.03])['values']
    channels=[dict(id=f'c{i}',frequency_MHz=float(f),signal=float(y),uncertainty=.002,
        role='validation' if i%29==0 else 'training') for i,(f,y) in enumerate(zip(x,signal,strict=True))]
    # Validation values are deliberately changed and must not enter the objective.
    for c in channels:
        if c['role']=='validation':c['signal']+=10.
    config=dict(schema='matrix.lock.spectral_profile_fit.v1',fit_request=request,
        profile={**profile,'channels':channels},max_nfev=20,variables=[
            dict(name='amp',path='profile.amplitude',initial=1.9,scale=1.),
            dict(name='width',path='profile.gaussian_sigma_MHz',initial=.075,scale=.05),
            dict(name='base',path='profile.baseline',initial=.02,scale=.1)])
    return surface,config


def test_native_profile_recovers_physics_and_excludes_validation():
    surface,config=native_profile_configuration();result=fit_native_spectral_profile(surface,config)
    assert result['success'],result['fit']['convergence']
    assert abs(result['parameters']['R.offset.0.0']-.02)<1e-5
    assert abs(result['parameters']['R.offset.1.1']-.01)<1e-5
    assert result['fit']['rms_signal']<1e-5
    assert max(abs(c['residual']) for c in result['channels'] if c['role']=='validation')>9.
    bad=deepcopy(config);bad['fit_request']['covariance_MHz2']=[[1.]]
    with pytest.raises(ValueError,match='peak-frequency covariance'):fit_native_spectral_profile(surface,bad)


def candidate_fixture():
    def line(cid,lower,upper,f):
        return dict(id=cid,frequency_MHz=f,family='f',uncertainty_MHz=.5,relative_intensity=1.,
            lower=dict(state_id=lower,J=0,reference_index=0),upper=dict(state_id=upper,J=1,reference_index=0))
    cat=[line('a','s0','s1',10.),line('b','s0','s2',10.1),line('c','s3','s4',20.)]
    rows=[dict(peak=dict(id='p',frequency_MHz=10.,uncertainty_MHz=.01),status='ambiguous',catalogue_id='a',transition=cat[0],
            candidates=[dict(catalogue_id='a',global_cost_increase=0.),dict(catalogue_id='b',global_cost_increase=1.)]),
        dict(peak=dict(id='q',frequency_MHz=20.,uncertainty_MHz=.01),status='accepted',catalogue_id='c',transition=cat[2],candidates=[dict(catalogue_id='c',global_cost_increase=0.)])]
    report=dict(rows=rows,search=dict(ambiguity_cost=4.),accepted_count=1)
    return cat,report


def test_competing_maps_same_data_restart_and_no_forced_choice(monkeypatch):
    import matrix_rovib.assignment_refinement as refinement
    catalogue,report=candidate_fixture();calls=[]
    def fit(surface,request,assigned,reference,stages,**kwargs):
        calls.append(assigned);score=0. if assigned['rows'][0]['catalogue_id']=='a' else 12.
        return dict(status='completed',completed=True,stages=[dict(fit=dict(chi_square=score))])
    monkeypatch.setattr(refinement,'refine_exploratory_assignments',fit)
    progress=[];kwargs=dict(surface='surface',fit_request={},assignment_report=report,catalogue=catalogue,
        reference=None,stages=[dict(name='one',max_nfev=2)],_checkpoint_callback=progress.append)
    result=compare_assignment_hypotheses(**kwargs)
    assert result['status']=='discriminated' and result['selected_assignments']=={'p':'a','q':'c'}
    assert all([r['peak']['id'] for r in c['rows'] if r['status']=='accepted']==['p','q'] for c in calls)
    count=len(calls);compare_assignment_hypotheses(**kwargs,_resume=progress[-1]);assert len(calls)==count
    truncated=compare_assignment_hypotheses(**kwargs,maximum_hypotheses=1)
    assert truncated['selected_identity'] is None and not truncated['search_complete']
    report['rows'][0]['candidates'].append(dict(catalogue_id=None,global_cost_increase=2.))
    assert compare_assignment_hypotheses(**kwargs)['selected_identity'] is None


def test_review_decisions_hashes_and_no_line_reuse():
    cat,assignments=candidate_fixture()
    result=dict(schema='matrix.lock.assignment_workflow_result.v1',assignments=assignments,catalogue=cat,refinement=None)
    review=build_assignment_review(result)
    chosen=record_assignment_decision(review,peak_id='p',catalogue_id='b',reason='Combination differences')
    assert not review['events'] and chosen['events'][0]['previous_review_sha256']==review['review_sha256']
    export=reviewed_assignment_report(chosen);assert len(export['observations'])==2
    bad=deepcopy(chosen);bad['rows'][0]['peak']['frequency_MHz']=9.
    with pytest.raises(ValueError,match='hash mismatch'):reviewed_assignment_report(bad)
    with pytest.raises(ValueError):record_assignment_decision(review,peak_id='p',catalogue_id='c',reason='outside candidates')
    with pytest.raises(ValueError):record_assignment_decision(review,peak_id='p',catalogue_id='a',reason='')


def test_native_spin_profile_components_response():
    from matrix_rovib.spectral_profile import _NativeLines
    evidence=ROOT/'docs/reports/lock_assignment_completion_20261020'
    config=json.loads((evidence/'spin_config.json').read_text())
    surface=read_lam_rotation_surface(EVIDENCE/'surface.npz')
    from matrix_rovib import run_assignment_workflow
    proposals=run_assignment_workflow(surface,{**config,'stages':[]})
    from matrix_rovib.assignment_search import assignments_to_observations
    request=deepcopy(config['fit_request']);request['observations']=assignments_to_observations(proposals['assignments'])[:3]
    request['temperature_K']=5.;model=_NativeLines(surface,request)
    x=np.array([v['initial'] for v in model.variables]);frequencies,jac,strength,ds=model.evaluate(x)
    assert len(frequencies)==3 and strength.sum()>0
    for i in range(len(x)):
        step=np.eye(len(x))[i]*1e-4
        plus=model.evaluate(x+step);minus=model.evaluate(x-step)
        np.testing.assert_allclose(jac[:,i],(plus[0]-minus[0])/2e-4,atol=2e-6)
        np.testing.assert_allclose(ds[:,i],(plus[2]-minus[2])/2e-4,atol=2e-6)


def test_profile_correlated_channel_covariance_and_cli(tmp_path):
    from matrix_cli.cli import main
    surface,config=native_profile_configuration()
    n=len(config['profile']['channels']);sigma=.002
    # Positive definite correlated channel covariance, deliberately stored backwards.
    ids=[r['id'] for r in config['profile']['channels']]
    config['profile']['covariance']=(sigma**2*(.9*np.eye(n)+.1*np.ones((n,n))))[::-1,::-1].tolist()
    config['profile']['covariance_labels']=ids[::-1]
    path=tmp_path/'request.json';output=tmp_path/'result.json'
    path.write_text(json.dumps(config))
    assert main(['lock','profile-fit',str(path),'--surface',str(EVIDENCE/'surface.npz'),'--out',str(output)],repo_root=ROOT)==0
    result=json.loads(output.read_text())
    assert result['success'] and result['fit']['rms_signal']<1e-5
    assert result['fit']['rank']==5


def test_lock_studio_review_panel_and_job_action(tmp_path,monkeypatch):
    pytest.importorskip('PySide6');monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication, QMessageBox
    from matrix_gui.project import open_matrix_project
    from matrix_gui.registry import matrix_tool_window
    from matrix_gui.windows import create_tool_window
    from matrix_gui.actions import lock_assignment_workflow_action
    from matrix_gui.atomic_io import atomic_json_write
    # Unexpected loading errors must fail this automated check, not leave a
    # modal dialog waiting indefinitely on an unattended compute host.
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: pytest.fail(str(args[2])))
    app=QApplication.instance() or QApplication([])
    state=open_matrix_project(workdir=tmp_path/'workspace')
    window=create_tool_window(matrix_tool_window('rotational'),state,lambda _:None)
    panel=window.assignment_review_panel
    panel.source.setText(str(EVIDENCE/'result.json'));panel.config.setText(str(EVIDENCE/'configuration.json'))
    panel.load();app.processEvents()
    assert panel.peaks.rowCount()==38 and panel.parameters.rowCount()==2
    assert panel.review is not None
    review=panel.review
    decision=record_assignment_decision(review,peak_id='p1',catalogue_id=None,reason='Leave ambiguous pending further data')
    path=atomic_json_write(tmp_path/'review.json',decision)
    panel.source.setText(str(path));panel.load();assert len(panel.review['events'])==1
    action=lock_assignment_workflow_action(state,configuration=EVIDENCE/'configuration.json',
        surface=EVIDENCE/'surface.npz',output=tmp_path/'assignment.json')
    assert action.label=='LOCK assign'
    with pytest.raises(ValueError):lock_assignment_workflow_action(state,configuration=EVIDENCE/'configuration.json',
        surface=EVIDENCE/'surface.npz',output=EVIDENCE/'configuration.json')
    window.close()
