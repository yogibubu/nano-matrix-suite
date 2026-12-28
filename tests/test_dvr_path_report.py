"""Figures must use total potentials and preserve character across root swaps."""
import json
import socket
import numpy as np
import pytest
from matrix_gaussian import td_tracking
from matrix_trinity.dvr_path_report import report_relaxed_dvr_path, HARTREE_EV


def test_report_tracks_root_swap_and_includes_ground_relaxation(tmp_path,monkeypatch):
    q=[0.,1.]
    status={'approved_amplitudes':q,
        'symmetry_reduction':{'status':'PASS','independent_indices':[0,1]},'points':{}}
    for i in range(2):
        xyz=[[0.,0.,float(i)]]
        status['points'][str(i)]={'status':'PASS','coordinates_angstrom':xyz}
        root=tmp_path/'vertical_states'/f'Q{i:02d}'
        directory=root/f'point_{i:04d}'; directory.mkdir(parents=True)
        vectors=np.array([[1.,0.,0.,0.],[0.,0.,0.,1.]])
        if i:vectors=vectors[::-1]
        np.savez(directory/'gaussian_state_fingerprints.npz',state_ids=[1,2],
            vectors=vectors,excitation_energies_hartree=[.1,.2] if i==0 else [.25,.16],
            representation=[td_tracking.REPRESENTATION],state_source_file=[str(directory/'state.fchk')])
        (root.with_suffix('.json')).write_text(json.dumps({'result':{'status':'completed'},
            'source_coordinates_angstrom':xyz,'source_S0_energy_hartree':-1.+.1*i}))
    (tmp_path/'path_status.json').write_text(json.dumps(status))
    monkeypatch.setattr(td_tracking,'_aligned_ao_pair',lambda *args:(np.eye(2),)*4)
    request={'authorized_host':socket.gethostname(),'run_directory':str(tmp_path),
        'path_report':{'state_labels':['a','b'],'reference_state_ids':[1,2],
            'display_states':['a','b'],'output_directory':str(tmp_path/'report')}}
    result=report_relaxed_dvr_path(request)
    assert result['points'][1]['roots']==[2,1]
    table=np.loadtxt(tmp_path/'report/independent_points.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(table[1,1:],np.array([.1,.16,.15])*HARTREE_EV)
    assert (tmp_path/'report/out_of_plane_potentials.pdf').is_file()
    assert 'not a qualified analytic DVR fit' in result['connecting_lines']
    pointfile=tmp_path/'vertical_states/Q01.json'
    data=json.loads(pointfile.read_text());data['source_coordinates_angstrom'][0][0]=.01
    pointfile.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='do not match'):report_relaxed_dvr_path(request)


def test_reporting_cannot_trigger_acquisition_or_run_on_the_wrong_host(tmp_path):
    from matrix_trinity.relaxed_dvr_path_workflow import run_relaxed_dvr_path_workflow
    with pytest.raises(RuntimeError,match='authorized compute host'):
        run_relaxed_dvr_path_workflow({'authorized_host':'wrong'},report_only=True)
    with pytest.raises(ValueError,match='not both'):
        run_relaxed_dvr_path_workflow({},report_only=True,prepare_only=True)


def test_character_continuation_does_not_certify_an_adiabatic_scalar_potential():
    from matrix_trinity.dvr_path_report import audit_profile_state_order
    points=[dict(Q_angstrom_sqrt_amu=0.,roots=[1,2],energies_hartree=[-100.,-99.8,-99.7]),
        dict(Q_angstrom_sqrt_amu=.5,roots=[2,1],energies_hartree=[-99.99,-99.69,-99.79])]
    audit=audit_profile_state_order(points,['La','auxiliary'])
    assert audit['requires_explicit_adiabatic_or_diabatic_branch_choice']
    assert {r['state'] for r in audit['branch_changes']}=={'La','auxiliary'}
    assert not audit['energies_modified']
    assert not audit['automatic_reassignment']
    assert not audit['scalar_PES_qualification_inferred']
