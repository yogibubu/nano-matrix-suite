"""Frozen same-geometry native one-hole root searches for molecular capture.

Reuses matrix-pyscf's reference replay, spherical-AO transport, multistart
search and force qualification. No nuclear geometry or training role changes.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

from two_molecular_reactions import host_identity


def prepare(case_path, root, *, fragment_reference_root=None, workers=8, threads=2):
    import numpy as np
    from pyscf import lib
    from matrix_pyscf.single_hole_reference import transport_linear_orbital
    from matrix_pyscf import single_hole_reference, single_hole_multistart, reference_replay, reference_precision
    from matrix_core import atomic_json_write, sha256_file, CalculationResources
    from matrix_gui.calculation_gateway import prepare_gateway_command
    host = host_identity()
    case = json.loads(case_path.read_text())
    c = json.loads((root/'construction.json').read_text())
    q = json.loads((root/'electronic/request.json').read_text())
    open_indices = [i for i,f in enumerate(case['fragments']) if f['multiplicity'] > 1]
    if len(open_indices) != 1 or case['fragments'][open_indices[0]]['multiplicity'] != 2:
        raise ValueError('declare one doublet linear fragment for this one-hole protocol')
    fi = open_indices[0]
    reference_root=root if fragment_reference_root is None else Path(fragment_reference_root)
    fragment_checkpoint = reference_root/f'electronic/results/fragment_{fi}/reference.chk'
    mol = lib.chkfile.load_mol(str(fragment_checkpoint))
    mo = lib.chkfile.load(str(fragment_checkpoint), 'mcscf/mo_coeff')
    nc = int(lib.chkfile.load(str(fragment_checkpoint), 'mcscf/ncore'))
    fm, columns = transport_linear_orbital(mol, mo[:,nc], mol.atom_coords(), axial_angles=(0., np.pi/2))
    metric = columns.T@fm.intor_symmetric('int1e_ovlp')@columns
    if np.allclose(metric, np.eye(2), atol=1e-6, rtol=0):
        character = 'pi'
    elif np.allclose(metric, np.ones((2,2)), atol=1e-6, rtol=0):
        character = 'sigma'
    else:
        raise ValueError('isolated SOMO does not define a pure Sigma or real Pi component')
    jobs = []
    for source in q['jobs']:
        p = root/'electronic/results'/source['id']
        job = dict(id=source['id'], role=source['role'], source_result=str(p/'result.json'),
            source_checkpoint=str(p/'reference.chk'), result_sha256=sha256_file(p/'result.json'),
            checkpoint_sha256=sha256_file(p/'reference.chk'))
        if source['role'] == 'separated_fragment':
            job['reuse_qualified_source'] = True
        else:
            job.update(single_hole_fragment_reference=dict(checkpoint=str(fragment_checkpoint),
                sha256=sha256_file(fragment_checkpoint),
                fragment_atoms_zero_based=[a-1 for a in c['fragment_atoms'][fi]],
                orbital_character=character, minimum_pair_subspace_overlap=.8),
                single_hole_multistart=dict(angles=[np.pi/4,np.pi/2,3*np.pi/4],maximum_cycles=80))
        jobs.append(job)
    implementation = [Path(m.__file__) for m in (single_hole_reference, single_hole_multistart,
                        reference_replay, reference_precision)]+[Path(__file__).resolve()]
    request = dict(schema='matrix.vrc.molecular-root-replay.v1', host=host['fqdn'],
        coordinate_file_sha256=sha256_file(root/'complex.xyzin'),
        electronic_request_sha256=sha256_file(root/'electronic/request.json'),
        orbital_character=character, new_nuclear_geometries=0, source_roles_unchanged=True,
        implementation_sha256={str(p):sha256_file(p) for p in implementation}, jobs=jobs)
    path=root/'root_replay_request.json'
    if path.exists() and json.loads(path.read_text()) != request:
        raise ValueError('existing root replay has a different scientific request')
    atomic_json_write(path,request,allow_nan=False)
    plan=prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable,str(Path(__file__).resolve()),str(case_path),str(root),'--run'),
        backend='PySCF exact one-hole determinant root/force replay',input_path=path,
        resources=CalculationResources(1,threads,12.,concurrent_jobs=workers),host=host['fqdn'],workdir=root)
    atomic_json_write(root/'root_replay_plan.json',plan.launch_plan.to_dict(),allow_nan=False)
    print(json.dumps(dict(case=case['id'],orbital_character=character,jobs=len(jobs),new_nuclear_geometries=0)),flush=True)


def launch(root):
    import os,subprocess
    from matrix_core import (CalculationLaunchPlan,authorize_calculation_launch,
        write_calculation_authorization_bundle,CALCULATION_AUTHORIZATION_BUNDLE_ENV,
        atomic_json_write,sha256_file)
    host=host_identity()
    plan=CalculationLaunchPlan.from_dict(json.loads((root/'root_replay_plan.json').read_text()))
    if plan.host.lower()!=host['fqdn'].lower() or plan.input_sha256!=sha256_file(root/'root_replay_request.json'):
        raise ValueError('root replay host or immutable request changed')
    record=root/'root_replay_launch.json'
    if record.exists():
        prior=json.loads(record.read_text())
        command=subprocess.run(['ps','-p',str(prior['pid']),'-o','command='],capture_output=True,text=True).stdout
        if str(root) in command and '--run' in command:
            return prior
    authorization=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,
        authorized_by='user: complete the two molecular capture fits on MAC-STUDIO; unchanged native root criteria')
    bundle=write_calculation_authorization_bundle(root/'root_replay_authorization.json',plan,authorization)
    env=dict(os.environ);env[CALCULATION_AUTHORIZATION_BUNDLE_ENV]=str(bundle)
    env.update(OPENBLAS_NUM_THREADS=str(plan.resources.threads_per_job),OMP_NUM_THREADS=str(plan.resources.threads_per_job))
    with (root/'root_replay.log').open('a') as log:
        process=subprocess.Popen(plan.command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(pid=process.pid,plan_sha256=plan.sha256,input_sha256=plan.input_sha256)
    atomic_json_write(record,result,allow_nan=False)
    return result


def point(task):
    job,root,host,threads=task
    from contextlib import redirect_stdout,redirect_stderr
    from matrix_pyscf.reference_replay import replay_reference
    out=Path(root)/'root_followed'/job['id'];out.mkdir(parents=True,exist_ok=True)
    with (out/'replay.log').open('a') as log,redirect_stdout(log),redirect_stderr(log):
        result=replay_reference(job,out,compute_host=host,processors=threads)
    r=result['result'];selection=r.get('reference_root_selection',{})
    return dict(id=job['id'],changed=selection.get('changed',False),
        energy_hartree=r['energy_casscf_hartree'],qualified=r['reference_force_precision']['qualified'])


def run(root):
    from matrix_core import authorized_parent_plan_from_environment,sha256_file,atomic_json_write
    host_identity();path=root/'root_replay_request.json';q=json.loads(path.read_text())
    plan=authorized_parent_plan_from_environment()
    if plan is None or plan.input_sha256!=sha256_file(path) or Path(plan.input_path)!=path:
        raise PermissionError('exact frozen root-replay plan authorization required')
    for name,h in q['implementation_sha256'].items():
        if sha256_file(name)!=h:raise ValueError('root-replay implementation changed')
    completed=[];failed=[]
    tasks=[(j,str(root),q['host'],plan.resources.threads_per_job) for j in q['jobs']]
    with ProcessPoolExecutor(max_workers=plan.resources.concurrent_jobs,
                            mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(point,t):t[0]['id'] for t in tasks}
        for future in as_completed(pending):
            try:row=future.result();completed.append(row)
            except Exception as exc:
                row=dict(id=pending[future],error=str(exc));failed.append(row)
            print(json.dumps(row),flush=True)
            atomic_json_write(root/'root_replay_progress.json',
                dict(completed=completed,failed=failed,total=len(tasks)),allow_nan=False)
    if failed:raise RuntimeError('some frozen root replays remain unqualified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:run(args.root.resolve())
    else:prepare(args.case.resolve(),args.root.resolve())
