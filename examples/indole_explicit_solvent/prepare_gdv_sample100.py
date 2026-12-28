#!/usr/bin/env python3
"""Freeze a probability sample of 100 of the existing 4000 MD environments."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket

import numpy as np
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

HOSTS = {'C001': 'MAC-STUDIO', 'C004': 'MAC-STUDIO',
         **{f'C{i:03d}': 'Oracle' for i in [2, 3, 5, 6]}}


def select_stratified(labels, replicas, *, size=100, seed=20261225):
    """SRS without replacement within cluster/replica; minimum two per stratum."""
    labels, replicas = np.asarray(labels), np.asarray(replicas)
    if labels.shape != replicas.shape or labels.ndim != 1:
        raise ValueError('one cluster and replica label per frame required')
    groups = [(int(c), int(r), np.flatnonzero((labels == c) & (replicas == r)))
              for c in np.unique(labels) for r in np.unique(replicas)
              if np.any((labels == c) & (replicas == r))]
    counts = np.array([len(g[2]) for g in groups])
    allocation = np.minimum(counts, 2)
    if not allocation.sum() <= size <= len(labels):
        raise ValueError('sample budget cannot represent all strata')
    # Allocate the remaining seats proportionally to population, with a
    # deterministic largest-deficit rule and capacity constraint.
    ideal = counts/counts.sum()*size
    while allocation.sum() < size:
        deficit = ideal-allocation
        deficit[allocation == counts] = -np.inf
        allocation[int(np.argmax(deficit))] += 1
    rng = np.random.Generator(np.random.PCG64(seed))
    rows, strata = [], []
    for (cluster, replica, members), number in zip(groups, allocation):
        tag = f'C{cluster+1:03d}'
        selected = sorted(map(int, rng.choice(members, int(number), replace=False)))
        weight = len(members)/len(labels)/int(number)
        stratum = f'{tag}:replica-{replica}'
        strata.append(dict(id=stratum, cluster=tag, replica=replica,
            population_frames=len(members), population_weight=len(members)/len(labels),
            sampled_frames=int(number)))
        rows.extend(dict(frame_index=i, cluster=tag, replica=replica,
            stratum=stratum, weight=weight) for i in selected)
    if len({row['frame_index'] for row in rows}) != size:
        raise ValueError('sample is not unique')
    return rows, strata


def make_input(template, coordinates_angstrom, charges, *, checkpoint, seed, threads=8):
    """Reuse the verified native eight-root route, replacing only the bath."""
    header, body = template.split('\n0 1\n', 1)
    lines = body.splitlines()
    start = 16
    while not lines[start].strip():
        start += 1
    end = start
    while lines[end].strip():
        end += 1
    solute = np.array([line.split()[1:] for line in lines[:16]], float)
    np.testing.assert_allclose(coordinates_angstrom[:16], solute, atol=1e-10, rtol=0)
    if (len(coordinates_angstrom)-16) != len(charges) or abs(sum(charges)) > 1e-10:
        raise ValueError('complete neutral water point charges required')
    rows = [line for line in header.splitlines() if not line.lower().startswith('%oldchk=')]
    for i, line in enumerate(rows):
        if line.lower().startswith('%chk='):
            rows[i] = '%Chk='+checkpoint
        elif line.lower().startswith('%nprocshared='):
            rows[i] = f'%NProcShared={threads}'
        elif line.startswith('#'):
            if ('IOp(3/76=0800002000)' not in line or
                    'TDA=(Singlets,NStates=8,Root=1,Conver=8)' not in line or
                    'SCF=(Conver=10,MaxCycle=100)' not in line):
                raise ValueError('qualified H20 eight-state route required')
            rows[i] = line.replace('TDA=(', 'TDA=(Read,')+' Guess=Read'
    rows.insert(0, '%OldChk='+seed)
    bath = [' '.join(f'{value:.16e}' for value in [*point, charge])
            for point, charge in zip(coordinates_angstrom[16:], charges)]
    return ('\n'.join(rows)+'\n\n0 1\n'+'\n'.join(lines[:16])+'\n\n'
            +'\n'.join(bath)+'\n\n'+'\n'.join(lines[end+1:])+'\n\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sampling', type=Path)
    parser.add_argument('qualified_references', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('trajectory preparation runs only on verified Oracle')
    root = args.output.resolve()
    if (root/'sample_plan.json').exists():
        raise RuntimeError('preserve the frozen sample plan')
    root.mkdir(exist_ok=True, parents=True)
    for directory in ['inputs', 'seeds', 'references', 'code']:
        (root/directory).mkdir(exist_ok=True)
    sampling, previous = args.sampling.resolve(), args.qualified_references.resolve()
    old_plan = json.loads((sampling/'control_plan.json').read_text())
    with np.load(sampling/'membership.npz') as data:
        labels, replicas, frame_ids = (data[key] for key in ['labels', 'replica_indices', 'frame_ids'])
    if len(labels) != 4000 or set(labels) != set(range(6)) or set(replicas) != {1, 2, 3, 4}:
        raise ValueError('the frozen six-cluster/four-replica ensemble is required')
    rows, strata = select_stratified(labels, replicas)
    old_controls = {row['frame_index']: row for row in old_plan['controls']}
    source_hashes, seed_hashes, reference_hashes = {}, {}, {}
    for tag in HOSTS:
        source = previous/'seeds'/f'{tag}.chk'
        shutil.copyfile(source, root/'seeds'/f'{tag}.chk')
        seed_hashes[tag] = hashlib.sha256(source.read_bytes()).hexdigest()
        ref = sampling/'references'/tag/'reference.npz'
        shutil.copyfile(ref, root/'references'/f'{tag}.npz')
        reference_hashes[tag] = hashlib.sha256(ref.read_bytes()).hexdigest()
    vacuum = sampling/'reference_isolated/reference.npz'
    shutil.copyfile(vacuum, root/'references/VAC.npz')
    reference_hashes['VAC'] = hashlib.sha256(vacuum.read_bytes()).hexdigest()
    for replica in range(1, 5):
        path = sampling/'frames'/f'replica_{replica}.npz'
        source_hashes[str(replica)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            frames = data['frames_bohr']
        global_indices = np.flatnonzero(replicas == replica)
        local_indices = {int(g): i for i, g in enumerate(global_indices)}
        for row in rows:
            if row['replica'] != replica:
                continue
            idx, tag = row['frame_index'], row['cluster']
            frame = frames[local_indices[idx]]/ANGSTROM_TO_BOHR
            point = f'F{idx:04d}'
            charges = np.tile(tip3p_fb_parameters().charges_e, (len(frame)-16)//3)
            template = (previous/'templates'/f'{tag}.gjf').read_text()
            text = make_input(template, frame, charges, checkpoint='state.chk',
                              seed=f'../../seeds/{tag}.chk')
            inp = root/'inputs'/f'{point}.gjf'
            inp.write_text(text)
            row.update(id=point, frame_id=str(frame_ids[idx]), local_index=local_indices[idx],
                host=HOSTS[tag], charge_count=len(charges),
                input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                existing_control=old_controls.get(idx, {}).get('id'))
    plan = dict(application_protocol_id='solution-stratified-electronic-sampling.v1',
        sampling_protocol_id='solution-anharmonic-ensemble-pmm.v1',
        authorization='user: procedi con 100 configurazioni', sample_size=100,
        population_frames=4000, seed=20261225, generator='numpy.PCG64',
        selection='SRS without replacement within cluster x replica; minimum two, remaining seats proportional',
        no_electronic_selection=True, states=8, threads_per_job=8, workers_per_host=2,
        method='GDV TDA-H20/jun-cc-pVTZ', solvent='all TIP3P-FB waters as fixed charges',
        hosts={'Oracle': 'oracle.sns.it', 'MAC-STUDIO': 'mac-2.homenet.telecomitalia.it'},
        trajectory_sha256=source_hashes, membership_sha256=hashlib.sha256((sampling/'membership.npz').read_bytes()).hexdigest(),
        seed_sha256=seed_hashes, reference_sha256=reference_hashes,
        strata=strata, configurations=rows, old_sampling_directory=str(sampling),
        new_qm_budget_maximum=100, new_sampling_or_clustering=False)
    assert abs(sum(row['weight'] for row in rows)-1) < 1e-12
    (root/'sample_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps(dict(configurations=len(rows), strata=len(strata),
        by_host={host:sum(row['host'] == host for row in rows) for host in plan['hosts']},
        reused_control_candidates=sum(row['existing_control'] is not None for row in rows)), indent=2))


if __name__ == '__main__':
    main()
