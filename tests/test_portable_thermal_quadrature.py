"""Portable execution preserves original factors, sources and recurrences."""
import hashlib
import json
import numpy as np
import pytest
from matrix_trinity.correlated_thermal_workflow import run_correlated_thermal_workflow
from matrix_trinity.portable_thermal_quadrature import (
    export_thermal_quadrature,load_thermal_quadrature,run_portable_thermal_quadrature)


def reference():
    x=np.array([[0.,1.],[1.,0.]]);p=np.array([[0.,-1.],[1.,0.]])
    h0=np.array([[0.,5.],[5.,350.]])
    hf=np.diag([18000.,18250.,19100.,19300.]);hf[0,3]=hf[3,0]=20.
    mu=np.zeros((2,3,2,2))
    for s in range(2):
        for a in range(3):mu[s,a]=(1.+.1*s+.2*a)*np.eye(2)+.03*x
    return dict(schema='matrix.trinity.coupled_thermal_request.v5',pes_model='AH',temperature_K=300.,
        final_curvature_policy='retain_in_local_response',
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',
            electronic_state_labels=['s1','s2'],source_sha256={'fixture':'0'*64},
            electronic_origins_cm=[18000.,19100.]),
        initial=dict(frequencies_cm=[800.],linear_cm=[.01],dvr_hamiltonian_cm=h0.tolist(),
            dvr_mixed_potential_cm=[(.2*x).tolist()],dvr_mixed_momentum_imag_cm=[(.1*p).tolist()]),
        final=dict(potential_cm=[[[810.]],[[790.]]],kinetic_cm=[[[800.]],[[800.]]],
            linear_couplings_cm=[[[35.,1.],[1.,-20.]]],dvr_hamiltonian_cm=hf.tolist(),
            dvr_mixed_potential_cm=[(.3*np.kron(np.eye(2),x)).tolist()],
            dvr_mixed_momentum_imag_cm=[(.2*np.kron(np.eye(2),p)).tolist()]),
        optical=dict(dvr_dipoles_au=mu.tolist(),sam_derivatives_au=[[[.03,.01,.02],[.01,.04,.02]]],
            representation='diabatic'),
        motion_partition=dict(all_quantum_modes=['sam','lam'],harmonic_bath_modes=['sam'],dvr_modes=['lam']),
        qualifications={k:'PASS' for k in ('fit','kinetic','dvr_basis','dvr_domain',
            'joint_transport','joint_electronic_phase','single_counted_partition')},
        controls=dict(grid_cm=list(np.arange(16000.,22001.,10.)),sigma_cm=50.,weights=[1,1],
            budgets=[1,2],maximum_states=10000,maximum_bytes=10**8,maximum_steps=160,
            checkpoint_steps=4,relative_l1_tolerance=1e-10,basis_relative_l1_tolerance=1e-4,
            partition_relative_tolerance=1e-5,purification_steps=80,purification_check_steps=2,
            purification_tolerance=1e-12))


@pytest.fixture
def prepared(tmp_path):
    request=reference(); cache=tmp_path/'original'
    original=run_correlated_thermal_workflow(request,checkpoint_directory=cache)
    parent=original['configuration_sha256']; parts=cache/parent/'budget_2_parts'
    exported=export_thermal_quadrature(request,2,parts,tmp_path/'bundle')
    return request,original,parts,exported


def test_portable_source_reuses_complete_original_channels_without_actions(prepared,monkeypatch):
    request,original,parts,exported=prepared
    from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
    def forbidden(*args,**kwargs):raise AssertionError('completed numerical work was restarted')
    monkeypatch.setattr(CoupledDVRThermalOperator,'_matvec',forbidden)
    monkeypatch.setattr(np.linalg,'eigh',forbidden)
    task=dict(schema='matrix.sati.portable_thermal_task.v1',action='run',
        manifest=exported['manifest'],manifest_sha256=exported['manifest_sha256'],channels=[0,1,2])
    updates=[]
    result=run_portable_thermal_quadrature(task,checkpoint_directory=parts,status_callback=updates.append)
    np.testing.assert_array_equal(result['density_au2_per_cm'],original['density_au2_per_cm'])
    assert sum(bool(x.get('checkpoint_reused')) for x in updates)==3
    assert not result['full_spectrum_qualified']
    assert result['status']=='partial_optical_channels_only'
    assert len(exported['original_recurrences_verified'])>=3


def test_portable_operators_and_partial_sum_match_independent_dense_eigensystem(prepared,tmp_path):
    request,original,parts,exported=prepared
    h,sources,grid,record=load_thermal_quadrature(exported['manifest'],exported['manifest_sha256'])
    dense=h@np.eye(h.shape[0]);e,u=np.linalg.eigh(dense)
    strength=np.sum(abs(u.T@sources.toarray())**2,axis=1)/record['partition_ratio']
    exact=np.exp(-.5*((grid[:,None]-e)/50.)**2)@strength/(np.sqrt(2*np.pi)*50.)
    total=np.zeros_like(grid)
    for channel in (2,0,1):
        result=run_portable_thermal_quadrature(dict(schema='matrix.sati.portable_thermal_task.v1',
            action='run',manifest=exported['manifest'],manifest_sha256=exported['manifest_sha256'],
            channels=[channel]),checkpoint_directory=tmp_path/'portable')
        total+=result['density_au2_per_cm']
    np.testing.assert_allclose(total,exact,atol=2e-12,rtol=2e-10)
    np.testing.assert_allclose(total,original['density_au2_per_cm'],atol=2e-12,rtol=2e-10)


def test_export_requires_qualified_original_packet_and_original_plan(tmp_path):
    r=reference()
    with pytest.raises(ValueError,match='unchanged original plan'):
        export_thermal_quadrature(r,3,tmp_path,tmp_path/'bad')
    with pytest.raises(ValueError,match='original Gibbs checkpoint'):
        export_thermal_quadrature(r,2,tmp_path,tmp_path/'absent')
    r['qualifications']={}
    with pytest.raises(ValueError,match='qualified original DVR producer'):
        export_thermal_quadrature(r,2,tmp_path,tmp_path/'unqualified')


def test_corrupt_portable_artifact_is_rejected(prepared):
    *_,exported=prepared
    from pathlib import Path
    p=Path(exported['manifest']).parent/'operators.npz'
    with p.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='numeric artifact checksum'):
        load_thermal_quadrature(exported['manifest'],exported['manifest_sha256'])
    with pytest.raises(ValueError,match='manifest checksum'):
        load_thermal_quadrature(exported['manifest'],'0'*64)


def test_original_source_identity_cannot_be_rebound(prepared,tmp_path):
    request,original,parts,exported=prepared
    p=next(parts.glob('channel_0_complete.json'));record=json.loads(p.read_text())
    record['identity']='0'*64;p.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='original recurrence'):
        export_thermal_quadrature(request,2,parts,tmp_path/'bad-source')


def test_keymaker_portable_route_is_a_partial_task(prepared,tmp_path):
    from pathlib import Path
    from matrix_gui.keymaker_cli import run
    *_,parts,exported=prepared
    task=dict(schema='matrix.sati.portable_thermal_task.v1',action='run',
        manifest=exported['manifest'],manifest_sha256=exported['manifest_sha256'],channels=[1])
    inp=tmp_path/'task.json';out=tmp_path/'result.json';inp.write_text(json.dumps(task))
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out),
        '--coupled-thermal-checkpoints',str(parts)])==0
    result=json.loads(out.read_text());assert result['status']=='partial_optical_channels_only'
    assert len(result['keymaker_protocol_sha256'])==64
