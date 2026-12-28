#!/usr/bin/env python3
"""Exact electrostatic PMM versus dipolar PMM and predeclared native controls.

Electronic states are the saved isolated-solute GDV states. All cached fields
are independent of labels and representatives. Only Gaussian integrals and
small-matrix algebra are evaluated, never SCF or excited-state response jobs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from matrix_apoc.electrostatic_pmm import (coulomb_ao_operator, project_tda_one_body,
                                         project_ground_and_tda_one_body, diagonalize_pmm)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

EV = 27.211386245988
MODEL = 'isolated-solute-exact-coulomb-pmm.v3'


def evaluate(item):
    root_text, index, replica, local, include_ground = item
    model = 'isolated-solute-exact-coulomb-ground-pmm.v4' if include_ground else MODEL
    root = Path(root_text)
    out = root/('exact_electrostatic_s0' if include_ground else 'exact_electrostatic')
    out.mkdir(exist_ok=True)
    cache = out/'cache'; cache.mkdir(exist_ok=True)
    target = cache/f'frame_{index:05d}.npz'
    context = root/'reference_exact'
    identity = hashlib.sha256((context/'reference.npz').read_bytes()+
                              (context/'molecule.json').read_bytes()).hexdigest()
    with np.load(root/'frames'/f'replica_{replica}.npz') as z:
        xyz = z['frames_bohr'][local]/(ANGSTROM_TO_BOHR*.529177210903)
    q = np.tile(tip3p_fb_parameters().charges_e, (len(xyz)-16)//3)
    identity = hashlib.sha256((identity+model).encode()+xyz.tobytes()+q.tobytes()).hexdigest()
    if target.exists():
        with np.load(target) as z:
            if str(z['identity_sha256']) != identity:
                raise ValueError('preserve the existing cache: physical inputs differ')
        return index
    from pyscf import gto
    mol = gto.loads((context/'molecule.json').read_text())
    with np.load(context/'reference.npz') as z:
        ref = {k: z[k] for k in z.files}
    params = {k: ref[k] for k in ['coefficients', 'amplitudes', 'occupied', 'virtual']}
    project = project_ground_and_tda_one_body if include_ground else project_tda_one_body
    base = np.r_[0., ref['excitation_energies_hartree']] if include_ground else ref['excitation_energies_hartree']
    t = time.monotonic()
    ao = coulomb_ao_operator(mol, xyz[16:], q)
    perturbation = project(ao, **params)
    e, u = diagonalize_pmm(base, perturbation)
    origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_mass_list())
    d = origin-xyz[16:]
    field = np.einsum('p,pk,p->k', q, d, np.linalg.norm(d, axis=1)**-3)
    # V_electron = -phi(O) + E(O).(r-O). The constant cancels in excitation space.
    ao_dipole = np.einsum('k,kmn->mn', field, ref['position_integrals'])
    vd = project(ao_dipole, **params)
    ed, ud = diagonalize_pmm(base, vd)
    ground, dipole_ground = (float(e[0]), float(ed[0])) if include_ground else (0., 0.)
    if include_ground:
        e, ed = e[1:]-ground, ed[1:]-dipole_ground
    temporary = target.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, identity_sha256=np.array(identity),
            model=np.array(model), frame_index=np.array(index),
            excitation_energies_ev=e*EV, eigenvectors=u,
            perturbation_hartree=perturbation, dipole_energies_ev=ed*EV,
            dipole_eigenvectors=ud, dipole_perturbation_hartree=vd,
            ground_eigenvalue_hartree=np.array(ground),
            dipole_ground_eigenvalue_hartree=np.array(dipole_ground),
            elapsed_seconds=np.array(time.monotonic()-t))
    temporary.replace(target)
    return index


def reduce(root, include_ground=False):
    out = root/('exact_electrostatic_s0' if include_ground else 'exact_electrostatic')
    model = 'isolated-solute-exact-coulomb-ground-pmm.v4' if include_ground else MODEL
    with np.load(root/'membership.npz') as z:
        labels, representatives = z['labels'], z['representative_indices']
    with np.load(root/'reference_exact/reference.npz') as z:
        vacuum = z['excitation_energies_hartree']*EV
    plan = json.loads((root/'control_plan.json').read_text())
    direct = json.loads((out/'direct_controls.json').read_text())
    by_id = {row['id']: row for row in direct['results']}
    rows = []
    for control in plan['controls']:
        i = control['frame_index']; rep = int(representatives[int(labels[i])])
        if control['id'] not in by_id:
            continue
        native = by_id[control['id']]
        with np.load(out/'cache'/f'frame_{i:05d}.npz') as member:
            with np.load(out/'cache'/f'frame_{rep:05d}.npz') as center:
                row = dict(id=control['id'], cluster=control['cluster'])
                for state, index in [('Lb', 1), ('La', 0)]:
                    actual = native[state+'_direct_fluctuation_ev']
                    exact = float(member['excitation_energies_ev'][index]-center['excitation_energies_ev'][index])
                    dipole = float(member['dipole_energies_ev'][index]-center['dipole_energies_ev'][index])
                    row[state] = dict(direct_tda_ev=actual, exact_pmm_ev=exact,
                        dipolar_pmm_ev=dipole, mulliken_pmm_ev=native[state+'_PMM_fluctuation_ev'],
                        exact_error_ev=exact-actual, dipolar_error_ev=dipole-actual,
                        exact_character=float(abs(member['eigenvectors'][index+int(include_ground), index+int(include_ground)])))
        rows.append(row)
    metrics = {state: {model: sum(abs(row[state][field]-row[state]['direct_tda_ev'])
        for row in rows)/len(rows) for model, field in [
            ('exact_coulomb_MAE_ev', 'exact_pmm_ev'), ('dipolar_MAE_ev', 'dipolar_pmm_ev'),
            ('mulliken_MAE_ev', 'mulliken_pmm_ev')]} for state in ['Lb', 'La']}
    result = dict(model=model, electronic_reference='isolated solute', retained_roots=8+int(include_ground),
        include_ground_state=include_ground, reference_state_space_unchanged=not include_ground,
        new_scf_jobs=0, new_tda_jobs=0,
        controls_completed=len(rows), status='COMPLETE' if len(rows) == 12 else 'PENDING',
        metrics=metrics, controls=rows)
    # Full reduction is possible only when the physical per-frame cache is complete.
    paths = [out/'cache'/f'frame_{i:05d}.npz' for i in range(len(labels))]
    if all(p.exists() for p in paths):
        from matrix_cypher.electronic_ensemble import anchor_cached_electronic_values
        exact, dipole = [], []
        for p in paths:
            with np.load(p) as z:
                exact.append(z['excitation_energies_ev'][[1, 0]])
                dipole.append(z['dipole_energies_ev'][[1, 0]])
        old = json.loads((root/'results/summary.json').read_text())
        anchors = np.array([[c[s+'_TDA_centroid_excitation_ev'] for s in ['Lb', 'La']]
                            for c in old['clusters']])
        for name, values in [('exact', exact), ('dipolar', dipole)]:
            reduced = anchor_cached_electronic_values(values, labels, representatives, anchors)
            result[name+'_ensemble'] = dict(
                centroid_only_shift_ev=(reduced['centroid_only_mean']-vacuum[[1, 0]]).tolist(),
                corrected_shift_ev=(reduced['corrected_mean']-vacuum[[1, 0]]).tolist(),
                cluster_mean_fluctuations_ev=reduced['cluster_mean_fluctuations'].tolist(),
                cluster_sd_ev=reduced['cluster_standard_deviations'].tolist())
    (out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'controls'}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--all-frames', action='store_true')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    p.add_argument('--reduce-only', action='store_true')
    p.add_argument('--include-ground-state', action='store_true')
    args = p.parse_args(); root = args.run_directory
    if not args.reduce_only:
        with np.load(root/'membership.npz') as z:
            replica, representatives = z['replica_indices'], z['representative_indices']
        if args.all_frames:
            indices = list(range(args.start, len(replica) if args.stop is None else args.stop))
        else:
            plan = json.loads((root/'control_plan.json').read_text())
            indices = sorted(set(representatives.tolist()+[c['frame_index'] for c in plan['controls']]))
        items = [(str(root), i, int(replica[i]), int(np.count_nonzero(replica[:i] == replica[i])),
                  args.include_ground_state) for i in indices]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                for index in executor.map(evaluate, items):
                    print('Cached exact electrostatic frame', index, flush=True)
        else:
            for item in items:
                print('Cached exact electrostatic frame', evaluate(item), flush=True)
    reduce(root, args.include_ground_state)


if __name__ == '__main__':
    main()
