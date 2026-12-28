#!/usr/bin/env python3
"""Finite GDV controls from the existing KeyMaker indole cluster membership.

Two predeclared controls per group: median and maximum descriptor distance from
its sampled representative. Selection uses no electronic energy or PMM error.
This does not rerun clustering, dynamics or the reference calculations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
BOHR_TO_ANGSTROM = 1.0/ANGSTROM_TO_BOHR
HOSTS = {'C001': 'MAC-STUDIO', 'C004': 'MAC-STUDIO',
         'C002': 'NEO', 'C005': 'NEO', 'C003': 'Oracle', 'C006': 'Oracle'}
REFROOTS = {'MAC-STUDIO': '/Users/vincenzobarone/Compute/indole-gdv-h20-20261224/centroids',
            'Oracle': '/local/scratch/home/enzo/indole-gdv-h20-20261224/centroids',
            'NEO': '/home/vbarone/runs/indole-gdv-h20-20261224/centroids'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clusters', type=Path)
    p.add_argument('reference_inputs', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    if (root/'control_plan.json').exists():
        raise RuntimeError('Control plan already exists; preserve and reuse it')
    record = json.loads((args.clusters/'representatives.json').read_text())
    with np.load(args.clusters/'cluster_data.npz', allow_pickle=False) as z:
        features, labels, frame_ids = z['descriptors'], z['frame_labels'], z['frame_ids']
    (root/'inputs').mkdir(exist_ok=True)
    (root/'frames').mkdir(exist_ok=True)
    frames, replica_index = [], []
    for source in record['sources']:
        path = Path(source['trajectory'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['trajectory_sha256']:
            raise ValueError('MD trajectory hash changed')
        with np.load(path, allow_pickle=False) as z:
            x = z['frames_bohr'].copy()
        np.testing.assert_array_equal(x[:, :16], np.broadcast_to(x[0, :16], x[:, :16].shape))
        np.savez_compressed(root/'frames'/f"replica_{source['replica']}.npz", frames_bohr=x)
        frames.append(x); replica_index.extend([source['replica']]*len(x))
    offsets = np.cumsum([0]+[len(x) for x in frames])
    controls, batches = [], {h: [] for h in REFROOTS}
    for k, group in enumerate(record['groups']):
        tag = group['id']
        assert tag == f'C{k+1:03d}', 'Original cluster order must remain unchanged'
        representative = int(np.flatnonzero(frame_ids == group['representative_frame'])[0])
        members = np.flatnonzero(labels == k)
        candidates = members[members != representative]
        distance = np.mean((features[candidates]-features[representative])**2, axis=1)**.5
        order = np.lexsort((candidates, distance))
        picks = [('median', int(candidates[order[(len(order)-1)//2]])),
                 ('periphery', int(candidates[order[-1]]))]
        if picks[0][1] == picks[1][1]:
            raise ValueError('two distinct nonrepresentative controls required')
        host = HOSTS[tag]
        original = (args.reference_inputs/f'{tag}.gjf').read_text()
        header, body = original.split('\n0 1\n', 1)
        lines = body.splitlines()
        solute = lines[:16]
        charge_start = 17
        while not lines[charge_start].strip(): charge_start += 1
        end = charge_start
        while lines[end].strip(): end += 1
        pc = np.array([list(map(float, s.split())) for s in lines[charge_start:end]])
        charge_triplet = pc[:3, 3]
        assert np.allclose(pc[:, 3].reshape(-1, 3), charge_triplet, atol=1e-14, rtol=0)
        for kind, idx in picks:
            replica = int(np.searchsorted(offsets, idx, side='right'))
            local = idx-int(offsets[replica-1])
            frame = frames[replica-1][local]*BOHR_TO_ANGSTROM
            np.testing.assert_allclose(frame[:16], np.array([s.split()[1:] for s in solute], float), atol=1e-10, rtol=0)
            q = np.tile(charge_triplet, (len(frame)-16)//3)
            name = f'{tag}_{kind}'
            h = header.splitlines()
            h = [line if not line.lower().startswith('%chk=') else f'%Chk={name}.chk' for line in h]
            h = [f'%NProcShared={dict(Oracle=16, NEO=8, **{"MAC-STUDIO": 4})[host]}'
                 if line.lower().startswith('%nprocshared=') else line for line in h]
            h.insert(0, f'%OldChk={REFROOTS[host]}/{tag}.chk')
            h = [line.replace('TDA=(', 'TDA=(Read,')+' Guess=Read' if line.startswith('#') else line for line in h]
            rows = [' '.join(f'{v:.16e}' for v in [*xyz, charge]) for xyz, charge in zip(frame[16:], q)]
            text = '\n'.join(h)+'\n\n0 1\n'+'\n'.join(solute)+'\n\n'+'\n'.join(rows)+'\n\n'+'\n'.join(lines[end+1:])+'\n\n'
            (root/'inputs'/f'{name}.gjf').write_text(text)
            batches[host].append(text)
            controls.append(dict(id=name, cluster=tag, role=kind, frame_index=idx,
                                 frame_id=str(frame_ids[idx]), replica=replica, local_index=local,
                                 host=host, charge_count=len(q),
                                 descriptor_distance_angstrom=float(np.sqrt(np.mean((features[idx]-features[representative])**2)))))
    for host, batch in batches.items():
        (root/'inputs'/f'controls_{host}.gjf').write_text('--Link1--\n'.join(batch))
    np.savez_compressed(root/'membership.npz', labels=labels, frame_ids=frame_ids,
                        replica_indices=np.array(replica_index),
                        representative_indices=np.array([np.flatnonzero(frame_ids == g['representative_frame'])[0] for g in record['groups']]))
    plan = dict(protocol_id='solution-anharmonic-ensemble-pmm.v1', owner='APOC', backend_owner='LINK',
                method='GDV TDA-H20/jun-cc-pVTZ',
                selection='two per cluster, median and maximum distance from representative in frozen CYPHER descriptors',
                full_ensemble_frames=len(labels), controls=controls,
                no_electronic_selection=True, numerical_settings='unchanged from completed GDV H20 references',
                sources=record['sources'], population_weights=[g['probability'] for g in record['groups']])
    (root/'control_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps(dict(frames=len(labels), controls=len(controls), output=str(root))))


if __name__ == '__main__':
    main()
