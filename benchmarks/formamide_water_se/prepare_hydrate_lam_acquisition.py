"""Freeze a finite four-dihedral E/G/H acquisition in a native integration chart.

The request supplies the topology, reference and all samples. No electronic
jobs or adaptive samples are generated here. MORPHEUS coordinates remain the
separate native ORACLE/SMITH ESALC selection.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Frozen request changed: ' + str(path))
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Verified remote compute host required')
    from matrix_gaussian import read_gaussian_fchk
    from matrix_dvr.internal_tree import InternalTreeChart
    req=json.loads(args.request.read_text())
    root=Path(req['output']); root.mkdir(parents=True, exist_ok=True)
    source=Path(req['reference_fchk']); f=read_gaussian_fchk(source)
    if list(f.atomic_numbers) != [6,8,7,1,1,1,1,8,1]:
        raise ValueError('Hydrate atom identity/order mismatch')
    tree=InternalTreeChart(tuple(req['order']), tuple(map(tuple,req['references'])))
    original=np.asarray(f.cartesian_coordinates_bohr)*.529177210903
    q0=tree.values(original); x0=tree.geometry(q0)
    a=original-original.mean(0); b=x0-x0.mean(0)
    u,_,vt=np.linalg.svd(a.T@b); rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    reference_error=float(np.max(abs(a@rot-b)))
    if reference_error > 1e-8:
        raise ValueError('Physical reference changed in integration chart')
    active=np.array(req['active_indices'],dtype=int)
    if len(set(active)) != 4 or any(tree.primitives[k].kind != 'dihedral' for k in active):
        raise ValueError('Four independent physical dihedrals required')
    points=[]; failures=[]
    bonded={tuple(sorted(p)) for p in req['bonded_pairs']}
    for index, item in enumerate(req['samples']):
        angles=np.radians(item['angles_deg']); values=q0.copy(); values[active]+=angles
        x=tree.geometry(values)
        distances=[(float(np.linalg.norm(x[i]-x[j])),[j,i])
                   for i in range(9) for j in range(i) if (j,i) not in bonded]
        closest=min(distances)
        if closest[0] < req['minimum_nonbond_distance_A']:
            failures.append(dict(id=f'p{index:03d}',reason='Nonbonded collision',closest=closest))
        points.append(dict(id=f'p{index:03d}',q=angles.tolist(),role=item['role'],
                           geometry_A=x.tolist(),minimum_nonbond_distance_A=closest[0]))
    if len(points) != req['QM_budget'] or sum(p['role']=='held_out' for p in points)<2:
        raise ValueError('Sample budget / independent validation allocation mismatch')
    periodic_error=0.
    for k in active:
        values=q0.copy(); values[k]+=2*np.pi
        periodic_error=max(periodic_error,float(abs(tree.geometry(values)-x0).max()))
    if periodic_error>1e-10:
        failures.append(dict(reason='Integration chart periodicity failure'))
    freeze(root/'chart.json',dict(tree=tree.to_dict(),reference_values=q0.tolist(),
        active_indices=active.tolist(),active_primitives_one_based=[
            [i+1 for i in tree.primitives[k].atoms] for k in active],
        reference_sha256=sha(source),reference_geometry_error_A=reference_error,
        periodicity_error_A=periodic_error,
        parity_policy='No independent-H parity imposed; any molecular reflection includes its actual atom permutation'))
    plan=dict(protocol_id='dvr-sparse-analytic-fit.v1',
        status='failed_preflight' if failures else 'qualified', failures=failures,
        authorization=req['authorization'],atoms=['C','O','N','H','H','H','H','O','H'],
        QM_budget=req['QM_budget'],training=sum(p['role']=='training' for p in points),
        held_out=sum(p['role']=='held_out' for p in points),points=points,
        workers=req['workers'],cores_per_job=req['cores_per_job'],
        memory_GB_per_job=req['memory_GB_per_job'],gdv_directory=req['gdv_directory'],
        method_route='revdsdpbep86d3/Gen 5D 7F NoSymm SCF=(Conver=10) Integral=SuperFineGrid Freq=NoRaman',
        observables=['energy','Cartesian_gradient','Cartesian_Hessian','dipole','dipole_derivatives'],
        reference_fchk_sha256=sha(source),wait_for_existing_running_jobs=False,
        fitting_policy='Joint E/G/H analytic periodic fit and transverse response; held-out qualification before DVR. No QM grid refinement.',
        reference_policy=req['reference_policy'],
        source_domain_note='Samples constrain the analytic field; broad-domain and wavefunction-tail validation remain mandatory. No qualified extrapolation is implied.',
        chart_sha256=sha(root/'chart.json'))
    freeze(root/'acquisition_plan.json',plan)
    freeze(root/'request.json',dict(frozen_plan_sha256=sha(root/'acquisition_plan.json'),
        source_request_sha256=sha(args.request),preparation_driver_sha256=sha(__file__)))
    for src,dest in [(source,root/'reference.fchk'),(Path(req['basis_file']),root/'jun-cc-pVTZ.gbs')]:
        if dest.exists() and sha(dest)!=sha(src):
            raise ValueError('Refusing to replace existing source: '+str(dest))
        if not dest.exists(): shutil.copy2(src,dest)
    print(json.dumps(dict(root=str(root),budget=len(points),failures=failures,
        training=plan['training'],held_out=plan['held_out'],host=os.uname().nodename)))
    if failures: raise RuntimeError('No acquisition authorized from failed geometry preflight')


if __name__=='__main__':
    main()
