from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
import pytest

from matrix_rovib.thermal_rovibrational_workflow import (
    prepare_trinity_thermal_bundle, run_thermal_rovibrational_workflow,
    REQUEST_SCHEMA, A_CM_DEBYE)


def bundle(tmp_path, *, explicit=False, phase=1.):
    gv = SimpleNamespace(states=[(0,),(1,)], frequencies_cm=np.array([1000.]),
                         deperturbed_cm=np.array([0.,1000.]), blocks=[])
    rv = SimpleNamespace(ground_b_cm=np.array([3.,2.,1.]), alpha_cm=np.zeros((1,3)))
    dipole=np.zeros((3,2,2)); dipole[0,0,1]=dipole[0,1,0]=phase
    C=np.zeros((3,2,2),complex)
    C[0,0,1]=.3j*phase; C[0,1,0]=-.3j*phase
    return prepare_trinity_thermal_bundle(gv,rv,dipole,tmp_path,
        coordinate_id='synthetic-Eckart',field_sha256={'field':'a'*64},
        spin_weights_K_parity=np.ones((2,2)),moment_basis='diabatic_products',
        coriolis_treatment='explicit' if explicit else 'vpt2_alpha',
        diabatic_rotational_constants_cm=np.array([[3.,2.,1.]]*2) if explicit else None,
        coriolis_matrices_cm=C if explicit else None)


def request(path, out, monkeypatch):
    monkeypatch.setattr('platform.node',lambda:'qualified-test-host')
    return dict(schema=REQUEST_SCHEMA,bundle=str(path),outdir=str(out),
        allowed_compute_hosts=['qualified-test-host'],temperature_K=300.,j_max=1,
        memory_budget_bytes=16*1024**2,population_energy_source='calculated')


def test_absolute_Einstein_factor_and_PQR_branches(tmp_path, monkeypatch):
    path=bundle(tmp_path/'bundle'); req=request(path,tmp_path/'out',monkeypatch)
    result=run_thermal_rovibrational_workflow(req)
    lines=json.loads((tmp_path/'out/lines.json').read_text())['lines']
    selected=[r for r in lines if r['lower_J']==0 and r['lower_label']==[0,0,0]
              and r['upper_label']==[1,0,1]]
    assert len(selected)==1
    row=selected[0]
    assert row['wavenumber_cm']==pytest.approx(1003.)
    assert row['strength_D2']==pytest.approx(1.)
    # 3.13619e-7 is the independent conventional cm^-1 / Debye A factor.
    assert A_CM_DEBYE==pytest.approx(3.13619e-7,rel=1e-5)
    assert row['A_s_inverse']==pytest.approx(A_CM_DEBYE*1003.**3/3)
    branches={r['upper_J']-r['lower_J'] for r in lines if r['upper_label'][0]==1}
    assert branches=={-1,0,1}
    assert not result['thermal_domain_converged']


def test_resume_expanded_J_without_recomputing_blocks(tmp_path,monkeypatch):
    path=bundle(tmp_path/'bundle'); req=request(path,tmp_path/'out',monkeypatch)
    first=run_thermal_rovibrational_workflow(req)
    saved=tmp_path/'out/blocks/J_0000.npz'; before=saved.read_bytes()
    req['j_max']=2
    second=run_thermal_rovibrational_workflow(req)
    assert second['resumed_J_blocks']==[0,1]
    assert saved.read_bytes()==before
    assert second['finite_partition_sum']>first['finite_partition_sum']


def test_new_dipole_control_reuses_identical_hamiltonian_blocks(tmp_path,monkeypatch):
    import hashlib
    path=bundle(tmp_path/'bundle');req=request(path,tmp_path/'out',monkeypatch)
    first=run_thermal_rovibrational_workflow(req)
    momentfile=path.parent/'moments.npz'
    with np.load(momentfile) as data:arrays={k:data[k] for k in data.files}
    arrays['moments_debye']*=1.1
    np.savez_compressed(momentfile,**arrays)
    manifest=json.loads(path.read_text());manifest['sha256']['moments.npz']=hashlib.sha256(momentfile.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    second=run_thermal_rovibrational_workflow(req)
    assert second['resumed_J_blocks']==[0,1]
    assert first['checkpoint_identity']==second['checkpoint_identity']
    assert first['lines_sha256']!=second['lines_sha256']


def test_explicit_coriolis_basis_phase_invariance(tmp_path,monkeypatch):
    outputs=[]
    for phase in (1.,-1.):
        path=bundle(tmp_path/str(phase),explicit=True,phase=phase)
        req=request(path,tmp_path/f'out{phase}',monkeypatch);req['j_max']=2
        run_thermal_rovibrational_workflow(req)
        lines=json.loads((Path(req['outdir'])/'lines.json').read_text())['lines']
        outputs.append(sorted((r['wavenumber_cm'],r['absorption_cm_per_molecule']) for r in lines))
    assert np.allclose(outputs[0],outputs[1],rtol=1e-9,atol=1e-25)


def test_host_memory_and_population_gates(tmp_path,monkeypatch):
    path=bundle(tmp_path/'bundle'); req=request(path,tmp_path/'out',monkeypatch)
    req['allowed_compute_hosts']=[]
    with pytest.raises(RuntimeError,match='host identity'):
        run_thermal_rovibrational_workflow(req)
    req['allowed_compute_hosts']=['qualified-test-host'];req['memory_budget_bytes']=1
    with pytest.raises(MemoryError): run_thermal_rovibrational_workflow(req)
    req['memory_budget_bytes']=16*1024**2;req['population_energy_source']='measured'
    with pytest.raises(ValueError,match='calculated population'):
        run_thermal_rovibrational_workflow(req)


def test_tampered_property_surface_rejected(tmp_path,monkeypatch):
    path=bundle(tmp_path/'bundle');req=request(path,tmp_path/'out',monkeypatch)
    (path.parent/'moments.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        run_thermal_rovibrational_workflow(req)


def test_protocol_registered_and_owner_callable():
    from matrix_core import load_keymaker_protocol_library
    library=load_keymaker_protocol_library()
    manifest=library.resolve_action('prediction_assignment','lock.thermal_rovibrational_absorption')
    assert manifest.protocol_id=='trinity-lock-thermal-absorption.v1'
    assert manifest.owner_api=='matrix_rovib.thermal_rovibrational_workflow'


def test_forbid_alpha_plus_explicit_coriolis(tmp_path):
    gv=SimpleNamespace(states=[(0,)],frequencies_cm=[1.],deperturbed_cm=[0.],blocks=[])
    rv=SimpleNamespace(ground_b_cm=[3.,2.,1.],alpha_cm=np.zeros((1,3)))
    with pytest.raises(ValueError,match='cannot be combined'):
        prepare_trinity_thermal_bundle(gv,rv,np.zeros((3,1,1)),tmp_path,
            coordinate_id='synthetic',field_sha256={'f':'a'*64},spin_weights_K_parity=[[1.,1.]],
            moment_basis='diabatic_products',coriolis_treatment='vpt2_alpha',
            coriolis_matrices_cm=np.zeros((3,1,1)))


def test_both_endpoint_transformation(tmp_path):
    U=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
    gv=SimpleNamespace(states=[(1,0),(0,1)],frequencies_cm=[1000.,1005.],
        deperturbed_cm=[1000.,1005.],blocks=[dict(indices=[0,1],basis_to_root=[0,1],
        eigenvectors=U,hamiltonian_cm=np.array([[1000.,2.],[2.,1005.]]))])
    rv=SimpleNamespace(ground_b_cm=[3.,2.,1.],alpha_cm=np.zeros((2,3)))
    M=np.zeros((3,2,2));M[1]=np.diag([1.,-1.])
    path=prepare_trinity_thermal_bundle(gv,rv,M,tmp_path,coordinate_id='test',
        field_sha256={'f':'a'*64},spin_weights_K_parity=np.ones((2,2)),
        moment_basis='assigned_eigenstates',coriolis_treatment='vpt2_alpha')
    with np.load(path.parent/'moments.npz') as data:
        assert np.allclose(data['moments_debye'][1],U@M[1]@U.T)
        assert abs(data['moments_debye'][1,0,1])==pytest.approx(1.)


def test_window_observable_sums_before_ratio(tmp_path,monkeypatch):
    path=bundle(tmp_path/'bundle');req=request(path,tmp_path/'out',monkeypatch)
    req['comparisons']=[dict(name='same-band',numerator=dict(upper_parent=1,lower_parent=0),
                            denominator=dict(upper_parent=1,lower_parent=0),observed_ratio=1.)]
    result=run_thermal_rovibrational_workflow(req)
    assert result['comparisons'][0]['ratio']==pytest.approx(1.)
    assert result['comparisons'][0]['numerator_lines']>1


def test_automatic_model_and_editable_domain_plan(tmp_path):
    from matrix_rovib.thermal_rovibrational_workflow import (
        prepare_automatic_trinity_thermal_bundle,plan_thermal_rovibrational_request)
    gv=SimpleNamespace(states=[(0,),(1,)],frequencies_cm=[1000.],deperturbed_cm=[0.,1000.],blocks=[])
    rv=SimpleNamespace(mode_frequencies_cm=np.array([1000.]),equilibrium_b_cm=np.array([3.,2.,1.]),
        ground_b_cm=np.array([3.,2.,1.]),alpha_cm=np.zeros((1,3)),
        metric_first_cm=np.zeros((4,4,1)),metric_second_diagonal_cm=np.zeros((4,4,1)),
        delta_components_cm=np.zeros((1,3,3)))
    M=np.zeros((3,2,2));M[0,0,1]=M[0,1,0]=1.
    path=prepare_automatic_trinity_thermal_bundle(gv,rv,np.zeros((1,1,1)),M,tmp_path/'bundle',
        coordinate_id='synthetic',field_sha256={'f':'a'*64},spin_weights_K_parity=np.ones((2,2)),
        moment_basis='diabatic_products')
    assert json.loads(path.read_text())['coriolis_treatment']=='explicit'
    comparisons=[dict(name='line',numerator=dict(lower_J=2,upper_J=3),denominator=dict(lower_J=2,upper_J=3))]
    options=dict(temperature_K=300.,allowed_compute_hosts=['qualified'],memory_budget_bytes=16*1024**2,comparisons=comparisons)
    default=plan_thermal_rovibrational_request(path,tmp_path/'out',**options)
    assert default['j_max']==3
    assert default['automatic_choices']['editable']
    assert plan_thermal_rovibrational_request(path,tmp_path/'out',j_max=7,**options)['j_max']==7
