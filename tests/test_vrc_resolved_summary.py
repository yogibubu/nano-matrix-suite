"""Checkpoint analysis retains failures and rejects a transient flat tail."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import pytest

pytestmark = pytest.mark.skipif(socket.getfqdn().lower() != 'mac-2.homenet.telecomitalia.it',
    reason='trajectory analysis is restricted to MAC-STUDIO')
SCRIPT = Path(__file__).resolve().parents[1]/'docs/papers/vrc_tst/revised_marked/trajectories_20261209/summarize_resolved.py'


def build(tmp_path, traces, drifts, missing=0):
    source = tmp_path/'launch'; source.mkdir()
    propagation = tmp_path/'propagation'; propagation.mkdir()
    rows = [dict(index=i, geometry_tag=f'saved-{i}') for i in range(len(traces)+missing)]
    (source/'launches.json').write_text(json.dumps(dict(identity=dict(potential_id='same-pes',temperature=298.),launches=rows)))
    for row, trace, drift in zip(rows, traces, drifts):
        folder = propagation/f"pair{row['index']}"; folder.mkdir()
        result = dict(identity=dict(potential_id='same-pes',launch_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()),
            index=row['index'],dt_fs=.125,trace=trace,maximum_energy_drift_hartree=drift,
            minimum_contact_angstrom=2.,energy_gate_pass=drift<1e-5)
        (folder/'result_16.json').write_text(json.dumps(result))
    subprocess.run([sys.executable,str(SCRIPT),str(source),'--steps','16','--propagation',str(propagation)],
        check=True,capture_output=True,text=True)
    return json.loads((propagation/'summary_16.json').read_text())


def test_missing_and_failed_trajectories_are_not_censored(tmp_path):
    report = build(tmp_path, [[1]*16,[0]*16], [2e-6,0.], missing=1)
    assert report['requested'] == 3 and report['completed'] == 2
    assert report['last_quarter_mean'] == .5
    assert len(report['missing']) == 1 and len(report['failed_energy_indices']) == 1
    assert not report['converged']


def test_flat_tail_does_not_hide_a_time_dependent_transmission(tmp_path):
    report = build(tmp_path, [[1]*8+[0]*8]*16, [0.]*16)
    assert report['tail_range'] == 0.
    assert report['last_quarter_standard_error'] == 0.
    assert report['paired_window_difference'] == -1.
    assert not report['provisional_plateau_check']
    assert not report['converged']
