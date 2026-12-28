import json
import pytest
from matrix_trinity.dvr_path_acquisition import ElectronicAcquisitionBudget,acquire_vertical_dvr_points


def test_prior_electronic_work_and_failed_attempts_consume_the_same_budget(tmp_path):
    p=tmp_path/'budget.json'
    b=ElectronicAcquisitionBudget(p,{'0':3,'1':3},total_limit=5,previous_counts={'0':2})
    b.reserve('0')
    with pytest.raises(RuntimeError,match='exhausted'):b.reserve('0')
    resumed=ElectronicAcquisitionBudget(p,{'0':3,'1':3},total_limit=5)
    resumed.reserve('1');resumed.reserve('1')
    with pytest.raises(RuntimeError,match='exhausted'):resumed.reserve('1')
    assert json.loads(p.read_text())['used']=={'0':3,'1':2}


def test_restart_cannot_increase_the_approved_budget_or_add_points(tmp_path):
    p=tmp_path/'budget.json'
    b=ElectronicAcquisitionBudget(p,{'0':2},total_limit=2)
    with pytest.raises(ValueError,match='cannot be changed'):
        ElectronicAcquisitionBudget(p,{'0':3},total_limit=3)
    with pytest.raises(ValueError,match='outside'):b.reserve('1')


def test_vertical_stage_uses_standard_adapter_and_reuses_identical_points(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import matrix_link.scan as scan
    calls=[]
    def evaluate(source,points,backend,**kwargs):
        calls.append(points[0])
        return (scan.PointEvaluationResult(points[0].index,points[0].displacement,energy_hartree=-1.,execution={'state_ids':[1,2]}),)
    monkeypatch.setattr(scan,'run_qm_scan_points',evaluate)
    backend=SimpleNamespace(gradient_mode='energy',electronic_state=1,excited_states=2)
    points={'0':dict(coordinates_angstrom=[[0.,0.,0.]],Q_actual=.2,energy_hartree=-1.1)}
    result=acquire_vertical_dvr_points(root=tmp_path,points=points,source_xyzin='source.xyzin',backend=backend,maximum_jobs=1)
    assert result['status']=='VERTICAL_POINTS_COMPLETE_PENDING_FIT'
    acquire_vertical_dvr_points(root=tmp_path,points=points,source_xyzin='source.xyzin',backend=backend,maximum_jobs=1)
    assert len(calls)==1
    points['0']['coordinates_angstrom'][0][0]=.01
    with pytest.raises(ValueError,match='geometry differs'):
        acquire_vertical_dvr_points(root=tmp_path,points=points,source_xyzin='source.xyzin',backend=backend,maximum_jobs=1)


def test_failed_vertical_manifold_does_not_authorize_another_job(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import matrix_link.scan as scan
    monkeypatch.setattr(scan,'run_qm_scan_points',lambda *a,**k:(scan.PointEvaluationResult(0,0.,energy_hartree=-1.,execution={'state_ids':[1]}),))
    backend=SimpleNamespace(gradient_mode='energy',electronic_state=1,excited_states=2)
    points={'0':dict(coordinates_angstrom=[[0.,0.,0.]],Q_actual=0.,energy_hartree=-1.1)}
    with pytest.raises(RuntimeError,match='complete approved state manifold'):
        acquire_vertical_dvr_points(root=tmp_path,points=points,source_xyzin='x',backend=backend,maximum_jobs=1)
    with pytest.raises(RuntimeError,match='budget exhausted'):
        acquire_vertical_dvr_points(root=tmp_path,points=points,source_xyzin='x',backend=backend,maximum_jobs=1)
