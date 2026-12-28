#!/usr/bin/env python3
"""Freeze 50 equally spaced frames from replica 1; no cluster selection."""
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

import numpy as np
from prepare_gdv_sample100 import make_input
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

assert socket.getfqdn() == 'oracle.sns.it'
previous, root = map(Path, sys.argv[1:])
assert not root.exists(), 'preserve an existing campaign'
old = json.loads((previous/'sample_plan.json').read_text())
sampling = Path(old['old_sampling_directory'])
trajectory = sampling/'frames/replica_1.npz'
assert hashlib.sha256(trajectory.read_bytes()).hexdigest() == old['trajectory_sha256']['1']
with np.load(trajectory) as data:
    frames = data['frames_bohr']
assert frames.shape[0] == 1000
indices = list(range(9, 1000, 20))
assert len(indices) == 50 and np.all(np.diff(indices) == 20)
root.mkdir()
for name in ['inputs', 'seeds', 'references', 'code', 'tests']:
    (root/name).mkdir()
seed = Path('/local/scratch/home/enzo/indole-gdv-h20-20261224/centroids/vacuum_MD.chk')
shutil.copyfile(seed, root/'seeds/VAC.chk')
shutil.copyfile(previous/'references/VAC.npz', root/'references/VAC.npz')
with np.load(root/'references/VAC.npz') as data:
    assert len(data['amplitudes']) == 8
    np.testing.assert_allclose(data['coordinates_bohr'], frames[0,:16], atol=1e-8, rtol=0)
template = (previous/'inputs/F0008.gjf').read_text()
template = template.replace('TDA=(Read,', 'TDA=(').replace(' Guess=Read', '')
template = template.replace('C001; all waters', 'uniform time sample; all waters')
rows = []
hosts = ['Oracle', 'MAC-STUDIO', 'NEO']
for k, idx in enumerate(indices):
    point = f'F{idx:04d}'
    frame = frames[idx]/ANGSTROM_TO_BOHR
    charges = np.tile(tip3p_fb_parameters().charges_e, (len(frame)-16)//3)
    text = make_input(template, frame, charges, checkpoint='state.chk', seed='../../seeds/VAC.chk')
    (root/'inputs'/f'{point}.gjf').write_text(text)
    rows.append(dict(id=point, frame_index=idx, local_index=idx, replica=1,
        time_in_production_ps=(idx+1)*.1, weight=.02, stratum='replica-1',
        cluster='VAC', reference_semantics='isolated solute electronic reference, not a solvent cluster',
        host=hosts[k%3], charge_count=len(charges),
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), existing_control=None))
# Preserve the completed native calculation of this identical environment on NEO.
reuse = next(x for x in rows if x['id'] == 'F0909')
other = next(x for x in rows if x['host'] == 'NEO' and x['id'] != 'F0909')
reuse['host'], other['host'] = other['host'], reuse['host']
plan = dict(old, authorization='user: one replica, 50 time-spaced points, Oracle/Mac Studio/NEO',
    application_protocol_id='solution-uniform-time-electronic-sampling.v1',
    selection='replica 1 only; indices 9+20*k for k=0..49; uniform 2 ps spacing, no clustering',
    sample_size=50, new_qm_budget_maximum=50, selected_replica=1,
    sampling_interval_ps=2., sample_weights='all 1/50', no_electronic_selection=True,
    new_sampling_or_clustering=False, seed=None,
    trajectory_sha256={'1':old['trajectory_sha256']['1']},
    membership_sha256=None, strata=[dict(id='replica-1', population_frames=1000,
    population_weight=1., sampled_frames=50)],
    seed_sha256={'VAC':hashlib.sha256(seed.read_bytes()).hexdigest()},
    reference_sha256={'VAC':old['reference_sha256']['VAC']},
    hosts={'Oracle':'oracle.sns.it','MAC-STUDIO':'mac-2.homenet.telecomitalia.it','NEO':'neo.sns.it'},
    configurations=rows, previous_campaign=str(previous))
assert abs(sum(x['weight'] for x in rows)-1) < 1e-12
(root/'sample_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
print(json.dumps(dict(status='PASS', points=50, interval_ps=2.,
    hosts={h:sum(x['host']==h for x in rows) for h in plan['hosts']},
    existing_native_reused='F0909 on NEO')))
