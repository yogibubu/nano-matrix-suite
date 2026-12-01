import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_gf import plan_tabulated_refinement


def cut(identity='a',family='a',severity=1):
    q=np.linspace(-3,3,17)
    return dict(id=identity,family=family,coordinates=q,potential=50*q*q,kinetic_coefficient=50.,
        qualification=dict(qualified=False,domain_passed=False,boundary_passed=False,
            domain_changes=[dict(energy=severity,moments=.1,observables=[.01])]*2,
            energy_tolerance=1e-3,moment_tolerance=1e-4,observable_tolerances=[1e-4],boundary_tolerance=1e-6))


def test_budget_is_strict_and_proposals_remain_complete():
    decision=plan_tabulated_refinement([cut(str(i)) for i in range(10)],max_points=17)
    assert decision['planned_new_points']==16
    assert len(decision['selected'])==2
    assert len(decision['deferred'])==8
    assert all(len(row['coordinates'])==8 for row in decision['selected'])
    assert plan_tabulated_refinement([cut()],max_points=7)['selected']==[]


def test_family_turns_prevent_one_family_consuming_pilot():
    decision=plan_tabulated_refinement([cut('a1','a',100),cut('a2','a',99),cut('b','b',1)],max_points=16)
    assert [s['id'] for s in decision['selected']]==['a1','b']
    assert all('no spectral sensitivity' in s['weight_source'] for s in decision['selected'])


def test_existing_points_never_requested_and_domain_levels_are_nested():
    source=cut();a=plan_tabulated_refinement([source],max_points=8)['selected'][0]
    assert set(a['coordinates']).isdisjoint(source['coordinates'])
    assert {-6.,-5.,-4.,4.,5.,6.}<=set(a['coordinates'])
    source['qualification']['qualified']=True
    assert plan_tabulated_refinement([source],max_points=8)['already_qualified']==['a']


@pytest.mark.parametrize('budget',[-1,1.5,True])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError,match='max_points'):
        plan_tabulated_refinement([cut()],max_points=budget)


def test_duplicate_ids_and_invalid_weights_rejected():
    with pytest.raises(ValueError,match='unique'):
        plan_tabulated_refinement([cut(),cut()],max_points=16)
    source=cut();source['weight']=0
    with pytest.raises(ValueError,match='weights'):
        plan_tabulated_refinement([source],max_points=16)


def test_targeted_cartesian_extension_preserves_chart_and_energies():
    path=Path(__file__).parents[1]/'examples/lock/molecular_tensor_validation/extend_sampling.py'
    spec=importlib.util.spec_from_file_location('sampling_extension',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    samples=[dict(component=0,path_index=i,dimensionless_transverse_coordinates=[q],
                  geometry_angstrom=[[q,i,0.],[q+1.,i,0.]]) for i in range(2) for q in [-1.,0.,1.]]
    plan=dict(samples=samples,components=[dict(component=0)],path_coordinates_sqrt_amu_angstrom=[0.,1.],dimensionless_grid=[-1.,0.,1.])
    energy=dict(energies_hartree=list(range(6)),electronic_model='declared method')
    extended,record=module.extend_one_mode_sampling(plan,energy,requests={(0,1):[-2.,2.]})
    assert extended['samples'][:6]==samples
    assert record['energies_hartree']==[*range(6),None,None]
    assert len(plan['samples'])==6
    assert all(s['path_index']==1 for s in extended['samples'][6:])
    np.testing.assert_allclose(extended['samples'][-1]['geometry_angstrom'],[[2.,1.,0.],[3.,1.,0.]])
    with pytest.raises(ValueError,match='existing charts'):
        module.extend_one_mode_sampling(plan,energy,requests={(0,9):[2.]})


def test_runner_budget_guard_and_rigid_geometry_reuse():
    path=Path(__file__).parents[1]/'examples/lock/molecular_tensor_validation/acquire_extension.py'
    spec=importlib.util.spec_from_file_location('sampling_runner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.validate_acquisition_budget(48,48)
    for limit in [47,-1,None,True]:
        with pytest.raises(ValueError):
            module.validate_acquisition_budget(48,limit)
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]])
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    assert module.geometry_key(xyz)==module.geometry_key(xyz@rotation+5.)
    assert module.geometry_key(xyz)!=module.geometry_key(xyz*1.01)
    from matrix_link.scan import QMScanBackend,_gaussian_route
    for intrep in [False,True]:
        route=module.gaussian_numerical_route(intrep=intrep)
        backend=QMScanBackend(name='gdv',method='B3LYP',basis='def2TZVP',route=route,
            gaussian_accuracy_tier='protocol' if intrep else 'final')
        composed=_gaussian_route(backend)
        assert 'B3LYP/def2TZVP' in composed
        assert 'SCF=' in composed and 'UltraFineGrid' in composed


def test_recovery_accounts_for_failures_controls_and_cumulative_cap():
    path=Path(__file__).parents[1]/'examples/lock/molecular_tensor_validation/acquire_extension.py'
    spec=importlib.util.spec_from_file_location('sampling_recovery',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    samples=[dict(geometry_angstrom=[[0.,0.,0.],[d,0.,0.]]) for d in [1.,1.,2.]]
    plan=dict(samples=samples,adaptive_acquisition_history=[dict(total_budget=5,new_points=3,cut_ids=[])])
    source=dict(energies_hartree=[-1.,-1.,None])
    recovered,energy=module.prepare_recovery(plan,source,control_indices=[0],max_new_points=2)
    assert recovered['adaptive_acquisition_history'][-1]['new_points']==2
    assert energy['energies_hartree']==[None,None,None]
    assert len(energy['independent_recovery_controls'])==1
    assert source['energies_hartree']==[-1.,-1.,None]
    assert not module.assess_recovery_controls(recovered,energy)['qualified']
    energy['energies_hartree']=[-1.+1e-8,-1.+1e-8,-2.]
    assert module.assess_recovery_controls(recovered,energy)['qualified']
    energy['energies_hartree'][0]=energy['energies_hartree'][1]=-1.+1e-5
    assert not module.assess_recovery_controls(recovered,energy)['qualified']
    with pytest.raises(ValueError,match='budget'):
        module.prepare_recovery(plan,source,control_indices=[0],max_new_points=1)
    plan['adaptive_acquisition_history'][0]['total_budget']=4
    with pytest.raises(ValueError,match='budget'):
        module.prepare_recovery(plan,source,control_indices=[0],max_new_points=2)


def test_sparse_outer_survey_uses_only_two_new_samples_per_cut():
    decision=plan_tabulated_refinement([cut(str(i)) for i in range(39)],max_points=65,
        domain_factors=(2.,),shape_points=0)
    assert decision['planned_new_points']==64
    assert len(decision['deferred'])==7
    assert all(row['coordinates']==[-6.,6.] for row in decision['selected'])


def test_physical_unit_change_does_not_change_acquisition_coordinates():
    source=cut();baseline=plan_tabulated_refinement([source],max_points=8)
    source['potential']*=10;source['kinetic_coefficient']*=10
    source['qualification']['energy_tolerance']*=10
    for entry in source['qualification']['domain_changes']:
        entry['energy']*=10
    changed=plan_tabulated_refinement([source],max_points=8)
    assert changed['selected'][0]['coordinates']==baseline['selected'][0]['coordinates']


def test_campaign_cumulative_budget_resume_and_hash_validation(tmp_path,monkeypatch):
    folder=Path(__file__).parents[1]/'examples/lock/molecular_tensor_validation'
    monkeypatch.syspath_prepend(str(folder))
    spec=importlib.util.spec_from_file_location('adaptive_batch',folder/'plan_adaptive.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    q=cut()['coordinates']
    plan=dict(components=[dict(component=0,frequencies_cm_1=[100.,100.])],
        path_coordinates_sqrt_amu_angstrom=[0.,1.],dimensionless_grid=q.tolist(),
        samples=[dict(component=0,path_index=i,dimensionless_transverse_coordinates=[float(x)],
                      geometry_angstrom=[[float(x),float(i),0.]]) for i in range(2) for x in q])
    plan['components'][0]['frequencies_cm-1']=plan['components'][0].pop('frequencies_cm_1')
    energy=dict(electronic_model='test',energies_hartree=[50.*x*x/219474.6313705 for _ in range(2) for x in q])
    p=tmp_path/'sampling_plan.json';e=tmp_path/'energies.json';r=tmp_path/'qualification.json'
    def write_sources():
        p.write_text(json.dumps(plan));e.write_text(json.dumps(energy))
        r.write_text(json.dumps(dict(source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (p,e)},
            cuts=[dict(component=0,path_index=i,numerical=cut()['qualification']) for i in range(2)])))
    write_sources()
    first=module.plan_batch(p,e,r,tmp_path/'batch1',batch_points=8,total_budget=8)
    assert first['planned_new_points']==8
    plan=json.loads((tmp_path/'batch1/sampling_plan.json').read_text())
    energy=dict(electronic_model='test',energies_hartree=[50.*s['dimensionless_transverse_coordinates'][0]**2/219474.6313705 for s in plan['samples']])
    write_sources()
    second=module.plan_batch(p,e,r,tmp_path/'batch2',batch_points=8,total_budget=8)
    assert second['planned_new_points']==0 and second['remaining_budget']==0
    with pytest.raises(ValueError,match='budget cannot change'):
        module.plan_batch(p,e,r,tmp_path/'increased',batch_points=8,total_budget=16)
    from acquire_extension import geometry_key
    key=geometry_key(plan['samples'][0]['geometry_angstrom'])
    energy['independent_recovery_controls']={key:dict(sample_index=0,energy_hartree=-1.)}
    write_sources()
    stopped=module.plan_batch(p,e,r,tmp_path/'stopped',batch_points=8,total_budget=8)
    assert stopped['stopped'] and stopped['stop_reason']=='independent_qc_controls_failed'
    assert stopped['planned_new_points']==0
    assert not (tmp_path/'stopped/sampling_plan.json').exists()
    with pytest.raises(ValueError,match='not be overwritten'):
        module.plan_batch(p,e,r,tmp_path/'stopped',batch_points=8,total_budget=8)
    e.write_text(e.read_text()+' ')
    with pytest.raises(ValueError,match='does not match'):
        module.plan_batch(p,e,r,tmp_path/'stale',batch_points=8,total_budget=8)
