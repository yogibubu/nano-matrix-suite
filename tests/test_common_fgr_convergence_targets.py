"""Numerical criteria must not alter the pooled finite-Hamiltonian rate."""
import json
import numpy as np
import pytest
from benchmarks.vibronic_4pyrone_spectra.qualify_common_fgr_convergence import run


def test_named_precision_targets_preserve_rates_and_previous_reports(tmp_path):
    root=tmp_path;directory=root/'acceptors';directory.mkdir()
    reference=root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34';reference.mkdir()
    (reference/'result.json').write_text(json.dumps(dict(SOC_cm=1.,gaussian_sigma_cm=10.,gap_final_minus_initial_cm=0.)))
    hashes={'S0':'toy-s0','T1':'toy-t1'}
    (root/'preparation.json').write_text(json.dumps(dict(field_hashes=hashes)))
    configurations=np.arange(3)[:,None]
    np.savez(directory/'prepared.npz',original_configurations=configurations,identity='toy')
    doorway=directory/'doorways.npz'
    np.savez(doorway,amplitudes=np.array([[1.],[0.],[0.]]),initial_energies_cm=[0.],
             source_identity='toy-source',preparation_identity='toy')
    for seed,energy in enumerate((9.2,9.6,10.,10.,10.4,10.8),1):
        path=directory/f'p20-s{seed}.npz'
        np.savez(path,energies=[energy,30.,50.],vectors=np.eye(3),original_configurations=configurations)
        path.with_suffix('.json').write_text(json.dumps(dict(field_hashes=hashes,samples=16,
            control_hash='toy-control',reference_sample_identity='toy-reference',proposal_hash=None)))
    args=(root,directory,20,list(range(1,7)),[1,2,3],doorway)
    run(*args)
    previous=root/'all27-convergence/acceptors-p20-n6.json'
    old=json.loads(previous.read_text());old_bytes=previous.read_bytes()
    controls=[]
    for i,fraction in enumerate((.98,.99)):
        path=directory/f'control-{i}.npz';controls.append(path)
        np.savez(path,amplitudes=np.array([[fraction],[0.],[0.]]),initial_energies_cm=[0.],
                 source_identity=f'control-{i}',preparation_identity='toy')
    run(*args,sampling_tolerance=.05,stability_tolerance=.10,basis_tolerance=.05,
        bias_tolerance=.05,protocol_label='final5pct',source_controls=controls,precision_scope='final')
    new=json.loads((root/'all27-convergence/acceptors-p20-n6-final5pct.json').read_text())
    np.testing.assert_array_equal(new['pooled_rates_s_1'],old['pooled_rates_s_1'])
    assert previous.read_bytes()==old_bytes
    assert not old['sampling_gate_passed']
    assert new['sampling_gate_passed'] and new['nested_basis_gate_passed']
    assert new['convergence_targets']['statistical_standard_error']==.05
    assert new['precision_scope']=='final'
    assert new['source_basis_control_gate_passed']
    np.testing.assert_allclose(np.array(new['source_basis_controls'][0]['rates_s_1'])/
                               new['pooled_source_replica_rates_s_1'][-1],.98**2)
    assert not new['full_molecular_rate_converged']


def test_changed_targets_require_explicit_separate_label(tmp_path):
    args=(tmp_path,tmp_path,20,[1,2,3,4],[1],tmp_path/'missing.npz')
    with pytest.raises(ValueError):run(*args,sampling_tolerance=.05)
    with pytest.raises(ValueError):run(*args,sampling_tolerance=-.1,protocol_label='invalid')
    with pytest.raises(ValueError):run(*args,precision_scope='final')
