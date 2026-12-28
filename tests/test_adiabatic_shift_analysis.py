import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matrix_trinity.adiabatic_shift_analysis import huang_rhys_factors


def model(shift=(2.,-1.), rotation=None):
    return SimpleNamespace(initial_frequencies_cm=np.array([500.,900.]),
        final_frequencies_cm=np.array([500.,900.]),mode_map=np.eye(2) if rotation is None else rotation,
        final_shift_dimensionless=np.array(shift))


def test_hr_factors_in_initial_normal_basis_and_reorganization():
    result=huang_rhys_factors(model())
    np.testing.assert_array_equal(result['huang_rhys'],[2.,.5])
    assert result['reorganization_cm']==1450.
    assert result['zero_temperature_FC_origin_fraction']==pytest.approx(np.exp(-2.5))
    np.testing.assert_array_equal(huang_rhys_factors(model(shift=(-2.,1.)))['huang_rhys'],[2.,.5])


def test_distorted_and_nonorthogonal_models_are_not_given_poisson_assignments():
    altered=model();altered.final_frequencies_cm[0]+=10.
    with pytest.raises(ValueError,match='parallel AS'):huang_rhys_factors(altered)
    with pytest.raises(ValueError,match='parallel AS'):huang_rhys_factors(model(rotation=np.diag([1.,1.01])))


def test_standard_keymaker_analysis_uses_the_archived_fields(tmp_path):
    from matrix_gui.keymaker_cli import run
    field=dict(initial=dict(frequencies_cm=[500.,900.],linear_cm=[1.,2.]),
        final=dict(potential_cm=[np.diag([500.,900.]).tolist()],kinetic_cm=[np.diag([500.,900.]).tolist()],
            linear_couplings_cm=[[[-999.]],[[902.]]],dvr_hamiltonian_cm=[[30000.]]),
        optical=dict(dvr_dipoles_au=[[[[1.]],[[0.]],[[0.]]]],sam_derivatives_au=np.zeros((2,1,3)).tolist()))
    # The standard harmonic converter also requires the explicit scalar DVR
    # factors and complete zero mixed arrays, even in a harmonic diagnostic.
    field['initial'].update(dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=np.zeros((2,1,1)).tolist(),
        dvr_mixed_momentum_imag_cm=np.zeros((2,1,1)).tolist())
    field['final'].update(dvr_mixed_potential_cm=np.zeros((2,1,1)).tolist(),
        dvr_mixed_momentum_imag_cm=np.zeros((2,1,1)).tolist())
    p=tmp_path/'fields.json';p.write_text(json.dumps(field))
    request=dict(schema='matrix.sati.adiabatic_shift_analysis_request.v1',fields_json=str(p),
        fields_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),coordinate_basis_id='independent-test',state_labels=['s'])
    q=tmp_path/'request.json';q.write_text(json.dumps(request));out=tmp_path/'result.json'
    assert run(['--adiabatic-shift-analysis',str(q),'--adiabatic-shift-analysis-output',str(out)])==0
    result=json.loads(out.read_text());np.testing.assert_allclose(result['states'][0]['huang_rhys'],[2.,.5],atol=2e-12)


def test_ground_vpt2_preparation_preserves_original_and_resumed_checkpoints(tmp_path,monkeypatch):
    from matrix_trinity import ground_vpt2_control as owner
    monkeypatch.setattr(owner.socket,'getfqdn',lambda:'oracle.sns.it')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *a,**k:json.dumps({'source_commit':'verified'}))
    source=tmp_path/'source.chk';source.write_bytes(b'complete-saved-checkpoint')
    request=dict(schema='matrix.sati.ground_vpt2_control_request.v1',authorized_host='oracle.sns.it',
        gaussian_launcher='/verified/bin/gdv',runtime_source_commit='verified',source_checkpoint=str(source),
        source_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),mode_count=3,
        output_directory=str(tmp_path/'job'),method_route='PBEPBE/ChkBasis IOp(3/76=0800002000)',processors=2,memory='1GB')
    result=owner.prepare_ground_vpt2_control(request)
    assert result['electronic_submissions']==0 and result['maximum_normal_displacements']==6
    deck=Path(result['input']).read_text();assert 'IOp(3/76=0800002000)' in deck and 'Modes=1-3' in deck
    clone=Path(result['private_checkpoint']);clone.write_bytes(b'resumed-computation')
    owner.prepare_ground_vpt2_control(request)
    assert clone.read_bytes()==b'resumed-computation'
    assert source.read_bytes()==b'complete-saved-checkpoint'
