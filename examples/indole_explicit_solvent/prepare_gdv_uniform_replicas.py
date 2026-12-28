#!/usr/bin/env python3
"""Extend the verified uniform-time design to the other saved MD replicas."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket

import numpy as np
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters
from prepare_gdv_sample100 import make_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_campaign', type=Path)
    parser.add_argument('output_parent', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('prepare on the qualified Oracle compute host')
    reference = args.reference_campaign
    old = json.loads((reference/'sample_plan.json').read_text())
    original = json.loads((Path(old['previous_campaign'])/'sample_plan.json').read_text())
    sampling = Path(original['old_sampling_directory'])
    template = (reference/'inputs/F0009.gjf').read_text()
    template = template.replace('TDA=(Read,', 'TDA=(').replace(' Guess=Read', '')
    with np.load(reference/'references/VAC.npz') as data:
        solute = data['coordinates_bohr'].copy()
    for replica in (2, 3, 4):
        root = args.output_parent/f'indole-tda-uniform50-r{replica}-20261225'
        if root.exists():
            raise FileExistsError('preserve existing campaign: '+str(root))
        trajectory = sampling/f'frames/replica_{replica}.npz'
        digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
        if digest != original['trajectory_sha256'][str(replica)]:
            raise ValueError('saved MD trajectory fingerprint changed')
        with np.load(trajectory) as data:
            frames = data['frames_bohr'].copy()
        if frames.shape[0] != 1000:
            raise ValueError('the existing 100 ps production trajectory is required')
        np.testing.assert_allclose(frames[:, :16], np.broadcast_to(solute, frames[:, :16].shape), atol=1e-8, rtol=0)
        for name in ('inputs', 'seeds', 'references', 'code'):
            (root/name).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference/'seeds/VAC.chk', root/'seeds/VAC.chk')
        shutil.copyfile(reference/'references/VAC.npz', root/'references/VAC.npz')
        rows = []
        # Execution allocation alone differs: one Oracle, three Mac and two NEO workers.
        cycle = ('Oracle', 'MAC-STUDIO', 'NEO', 'MAC-STUDIO', 'NEO')
        for k, local in enumerate(range(9, 1000, 20)):
            global_index = (replica-1)*1000+local
            point = f'F{global_index:04d}'
            frame = frames[local]/ANGSTROM_TO_BOHR
            charges = np.tile(tip3p_fb_parameters().charges_e, (len(frame)-16)//3)
            text = make_input(template, frame, charges, checkpoint='state.chk', seed='../../seeds/VAC.chk')
            (root/'inputs'/f'{point}.gjf').write_text(text)
            rows.append(dict(id=point, frame_index=global_index, local_index=local,
                replica=replica, time_in_production_ps=(local+1)*.1, weight=.02,
                stratum=f'replica-{replica}', cluster='VAC',
                reference_semantics='isolated solute electronic reference, not a solvent cluster',
                host=cycle[k%5], charge_count=len(charges),
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), existing_control=None))
        plan = dict(old, authorization='user: 50 equally spaced snapshots also from replicas 2, 3 and 4',
            selection=f'replica {replica} only; local indices 9+20*k for k=0..49; uniform 2 ps spacing, no clustering',
            selected_replica=replica, population_frames=1000,
            trajectory_sha256={str(replica):digest},
            strata=[dict(id=f'replica-{replica}',population_frames=1000,population_weight=1.,sampled_frames=50)],
            configurations=rows, verified_reference_campaign=str(reference))
        (root/'sample_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
        dispatch = dict(hosts=plan['hosts'], workers={'Oracle':1,'MAC-STUDIO':3,'NEO':2},
            assignments={r['id']:r['host'] for r in rows},
            frozen_plan_sha256=hashlib.sha256((root/'sample_plan.json').read_bytes()).hexdigest())
        (root/'dispatch.json').write_text(json.dumps(dispatch,indent=2)+'\n')
        print(json.dumps(dict(root=str(root),replica=replica,frames=len(rows),plan_sha256=dispatch['frozen_plan_sha256'])))


if __name__ == '__main__':
    main()
