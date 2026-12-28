"""All-source inventory probes remain separate from physical window populations."""
from pathlib import Path
import json
import socket
import sys
import numpy as np
import pytest
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'benchmarks/mode_blocks'),str(root/'benchmarks/gvpt2_rates')]


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Numerical cascade control runs on Oracle')
@pytest.mark.parametrize('workflow_name',['qualify_window_cascade','qualify_batched_window_cascade'])
def test_all_source_probe_and_physical_two_photon_window(tmp_path,workflow_name):
    import importlib
    workflow=importlib.import_module(workflow_name)
    prepare_all_source_model,compare_windows=workflow.prepare_all_source_model,workflow.compare_windows
    model=tmp_path/'model';model.mkdir();energy=np.array([0.,1000.,2000.])
    np.savez(model/'reference.npz',energies_cm=energy,identity='harmonic')
    original=(model/'reference.npz').read_bytes()
    acquisition=prepare_all_source_model(model,tmp_path/'probe',2100.,1e-10)
    with np.load(acquisition/'preparation.npz') as z:
        np.testing.assert_array_equal(z['initial_population'],np.ones(3)/3)
    with pytest.raises(ValueError,match='Target must be below'):prepare_all_source_model(model,tmp_path/'bad',2100.,.5)
    cascade=tmp_path/'cascade';cascade.mkdir()
    (cascade/'status.json').write_text('{"cascade_probabilities_qualified":true}')
    (cascade/'saved_order_audit').mkdir()
    (cascade/'saved_order_audit/verification.json').write_text('{"verified":true,"exhaustive":true}')
    np.savez(cascade/'source_000001.npz',identity='harmonic',lower=[0],rates=[[1.],[1.]])
    np.savez(cascade/'source_000002.npz',identity='harmonic',lower=[0,1],rates=[[0.,1.],[0.,1.]])
    output=tmp_path/'results';compare_windows(model,cascade,[1000.,2000.],2100.,output)
    report=json.loads((output/'report.json').read_text())
    assert report['all_downward_sources_complete'] and report['all_used_moments_guarded']
    for row in report['comparisons']:
        expected=1. if row['preparation_window_cm'][0]==900. else 2.
        assert row['explicit']['photons']==pytest.approx(expected)
        assert row['statistical']['photons']==pytest.approx(expected)
        assert row['photon_profile_relative_L1']==pytest.approx(0.,abs=1e-14)
    with np.load(output/'resolved_graph.npz') as z:assert len(z['pairs'])==2
    assert (model/'reference.npz').read_bytes()==original
