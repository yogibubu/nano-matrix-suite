#!/usr/bin/env python3
"""Compare available qualified relaxed densities on the frozen TDA controls.

VAC, PCM and local densities contract the same member-minus-centroid AO field.
Missing densities are reported, never filled with unrelaxed approximations.
Only exact electrostatic integrals and saved densities are used on snapshots.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matrix_apoc.electrostatic_pmm import (
    cached_coulomb_ao_operator, relaxed_local_excitation_change,
)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

EV = 27.211386245988


def metrics(rows, state, model, *, common=False):
    usable = [row for row in rows if row[state][model] is not None
              and (not common or all(row[state][m] is not None for m in ['VAC','PCM','local']))]
    errors = [row[state][model]-row[state]['direct_tda_ev'] for row in usable]
    return dict(controls=len(usable), ids=[row['id'] for row in usable],
                MAE_ev=sum(map(abs, errors))/len(errors) if errors else None,
                mean_signed_error_ev=sum(errors)/len(errors) if errors else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign', type=Path)
    p.add_argument('--direct-controls', type=Path,
                   help='the collected twelve native TDA controls, without new electronic jobs')
    args = p.parse_args(); root = args.campaign.resolve()
    plan = json.loads((root/'plan.json').read_text())
    import socket
    if socket.getfqdn() != plan['compute_host']:
        raise RuntimeError('numerical analysis must run on the verified compute host')
    sampling = Path(plan['source_sampling_directory'])
    selection = json.loads((sampling/'control_plan.json').read_text())
    control_file = args.direct_controls or sampling/'exact_electrostatic/direct_controls.json'
    direct = json.loads(control_file.read_text())
    if direct.get('status') != 'COMPLETE' or direct.get('controls') != 12:
        raise ValueError('the complete predeclared twelve-control dataset is required')
    native = {row['id']:row for row in direct['results']}
    with np.load(root/'basis/basis.npz') as z:
        transform = z['native_to_integral']; coordinates = z['coordinates_bohr']
    from pyscf import gto
    molecule = gto.loads((root/'basis/molecule.json').read_text())
    overlap = molecule.intor_symmetric('int1e_ovlp')
    np.testing.assert_allclose(molecule.atom_coords(), coordinates, atol=1e-8, rtol=0)
    densities, certificates = {}, {}
    for tag in plan['references']:
        bank = root/tag/'root_01/qualified.json'
        if not bank.exists():
            continue
        targets = json.loads(bank.read_text())['target_roots']
        for state, index in targets.items():
            certificate = root/tag/f'root_{index:02d}/qualified.json'
            if not certificate.exists():
                continue
            data = json.loads(certificate.read_text())
            if data['native_label'] != 'ALPHA CI DENSITY MATRIX' or not data['geometry_and_state_identity_qualified']:
                raise ValueError('only qualified relaxed state densities can enter this comparison')
            with np.load(certificate.parent/'density.npz') as z:
                ground = transform @ z['ground_density_native'] @ transform.T
                excited = transform @ z['relaxed_density_native'] @ transform.T
            relaxed_local_excitation_change(np.zeros_like(overlap), ground, excited[None], overlap)
            densities[tag,state] = (ground, excited[None])
            certificates[tag+':'+state] = data['source_sha256']
    with np.load(sampling/'membership.npz') as z:
        labels, representatives, replicas = z['labels'], z['representative_indices'], z['replica_indices']
    indices = sorted(set(representatives.tolist()+[c['frame_index'] for c in selection['controls']]))
    operators = {}; triplet = tip3p_fb_parameters().charges_e
    for replica in np.unique(replicas):
        with np.load(sampling/'frames'/f'replica_{replica}.npz') as z:
            frames = z['frames_bohr']
        group = np.flatnonzero(replicas == replica)
        for local, index in enumerate(group):
            if int(index) not in indices:
                continue
            xyz = frames[local]/(ANGSTROM_TO_BOHR*.529177210903)
            np.testing.assert_allclose(xyz[:len(coordinates)], coordinates, atol=1e-7, rtol=0)
            bath = xyz[len(coordinates):]
            q = np.tile(triplet, len(bath)//3)
            op, key = cached_coulomb_ao_operator(molecule, bath, q, root/'ao_potential_cache')
            operators[int(index)] = op
            print('Cached/reused AO field', int(index), key, flush=True)
    rows = []
    for control in selection['controls']:
        if control['id'] not in native:
            continue
        index = control['frame_index']; centroid = int(representatives[int(labels[index])])
        delta = operators[index]-operators[centroid]
        row = dict(id=control['id'], cluster=control['cluster'])
        for state in ['Lb','La']:
            values = dict(direct_tda_ev=native[control['id']][state+'_direct_fluctuation_ev'])
            for model, tag in [('VAC','VAC'),('PCM','PCM'),('local',control['cluster'])]:
                density = densities.get((tag,state))
                values[model] = (float(relaxed_local_excitation_change(delta,*density,overlap)[0]*EV)
                                 if density is not None else None)
            row[state] = values
        rows.append(row)
    report = dict(application_protocol_id='apoc-relaxed-electrostatic-pmm.v5',
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        approximation='first-order relaxed-density response with common accurate centroid anchors',
        new_snapshot_qm_jobs=0, controls=len(rows), source_certificates=certificates,
        results=rows,
        available_support={s:{m:metrics(rows,s,m) for m in ['VAC','PCM','local']} for s in ['Lb','La']},
        common_support={s:{m:metrics(rows,s,m,common=True) for m in ['VAC','PCM','local']} for s in ['Lb','La']},
        state_space_convergence='not inferred from target densities; all relaxed densities in each prefix are required')
    out = root/'analysis'; out.mkdir(exist_ok=True)
    (out/'relaxed_reference_controls.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['available_support','common_support']}),flush=True)


if __name__ == '__main__':
    main()
