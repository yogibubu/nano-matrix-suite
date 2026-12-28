"""Matched frozen-checkpoint timing of all six electronic response equations.

Run only on Oracle. The reference keeps the prior NumPy exchange and GMRES;
the candidate is the completed production continuation. No SCF is allowed.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import time

import numpy as np


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_seconds():
    value=resource.getrusage(resource.RUSAGE_SELF)
    return value.ru_utime+value.ru_stime


def freeze(root,key):
    point=root/'complex'/key;target=root/'response-timing-input'/key
    if target.exists():raise RuntimeError('Preserve the already frozen timing input')
    restart=point/'response-restart'
    if not restart.exists():raise RuntimeError('A common preserved initial guess is required')
    target.mkdir(parents=True)
    for name in ('initial-vectors.npz','initial-vectors.json'):
        shutil.copy2(restart/name,target/name)
    for name in ('response-components.json','response-components.npz','response-started.json'):
        if (point/name).exists():shutil.copy2(point/name,target/name)
    state=dict(point=key,host=platform.node(),source_restart=str(restart.resolve()),
        files={p.name:sha(p) for p in target.iterdir()},
        scf_array_sha256=json.loads((point/'scf-qualified.json').read_text())['scf_array_sha256'],
        geometry_sha256=sha(point/'geometry.json'),molecular_basis_sha256=sha(root/'jun-cc-pVTZ.gbs'),
        reference_sha256=sha(root/'reference.json'))
    (target/'frozen.json').write_text(json.dumps(state,indent=2)+'\n')
    print('FROZEN_TIMING_INPUT',key,flush=True)


def compare(root,key,threads):
    from pyscf import dft,gto,lib,scf
    from pyscf.gto.basis import parse_gaussian
    from matrix_pyscf.tda_operator import prepare_tda_operator,_reference_signature
    from matrix_pyscf.damped_response import PySCFIterativePolarizability,QualifiedResponseComponents
    source=root/'complex'/key;fixed=root/'response-timing-input'/key
    state=json.loads((fixed/'frozen.json').read_text())
    if (any(sha(fixed/name)!=value for name,value in state['files'].items())
            or sha(source/'geometry.json')!=state['geometry_sha256']
            or sha(root/'jun-cc-pVTZ.gbs')!=state['molecular_basis_sha256']
            or sha(root/'reference.json')!=state['reference_sha256']):
        raise RuntimeError('The common numerical timing input changed')
    candidate=json.loads((source/'response.json').read_text())
    checks=candidate['response_diagnostics']
    if len(checks)!=6 or max(x['relative_residual'] for x in checks)>1e-9:
        raise RuntimeError('Finish candidate native qualification first')
    out=root/'response-timing-reference'/key;out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():
        print('REUSING_TIMING_RESULT',key,flush=True);return
    metal=key.split('/')[0];geometry=json.loads((source/'geometry.json').read_text())
    basis={metal:'def2-svp'}
    for block in (root/'jun-cc-pVTZ.gbs').read_text().split('****'):
        if block.strip():
            lines=block.strip().splitlines();basis[lines[0].split()[0]]=parse_gaussian.parse('\n'.join(lines[1:]))
    lib.num_threads(threads)
    mol=gto.M(atom=list(zip(geometry['symbols'],geometry['coordinates_angstrom'],strict=True)),
        unit='Angstrom',basis=basis,ecp={metal:'def2-svp'},spin=0,charge=0,cart=False,
        max_memory=60000,verbose=4,output=str(out/'electronic.log'))
    mf=dft.RKS(mol).density_fit();mf.xc='CAM-B3LYP';mf.grids.level=4;mf.small_rho_cutoff=0
    started=time.perf_counter()
    values=scf.chkfile.load(str(source/'scf.chk'),'scf')
    fingerprints={k:hashlib.sha256(np.ascontiguousarray(values[k]).tobytes()).hexdigest()
                  for k in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    if fingerprints!=state['scf_array_sha256']:raise RuntimeError('The frozen SCF changed')
    mf.__dict__.update(values);mf.converged=True;mf.grids.build(with_non0tab=True)
    # This is the original exact NumPy contraction, not a reduced operator.
    os.environ['MATRIX_PYSCF_DF_CONTRACTION']='python'
    prepared=prepare_tda_operator(mf,df_exchange_cache=root/'df-exchange-cache')
    spec=importlib.util.spec_from_file_location('contact_owner',root/'contact_raman_pyscf_215_recycled.py')
    owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
    roots=json.loads((source/'tda-qualified.json').read_text())
    u=owner.cached_preconditioner_vectors(root,source,roots,scf.chkfile.load)
    with np.load(fixed/'initial-vectors.npz') as data:initial=np.array(data['vectors'])
    certificate=None;preserved=0
    if (fixed/'response-components.json').exists():
        status=json.loads((fixed/'response-components.json').read_text())
        if status['archive_sha256']!=sha(fixed/'response-components.npz'):
            raise RuntimeError('The frozen qualified components changed')
        if status.get('reference_signature',_reference_signature(mf))!=_reference_signature(mf):
            raise RuntimeError('The reference operator differs')
        with np.load(fixed/'response-components.npz') as data:saved=np.array(data['response_vectors'])
        certificate=QualifiedResponseComponents(_reference_signature(mf),(0.,0.,0.),
            status['laser_nm'],status['damping_hartree'],saved,tuple(status['diagnostics']))
        preserved=len(status['diagnostics'])
    reference=json.loads((root/'reference.json').read_text())
    def completed(component):
        np.savez(out/'qualified-components.npz',vectors=component['response_vectors'])
        (out/'qualified-components.json').write_text(json.dumps(component['diagnostics'],indent=2)+'\n')
        print('REFERENCE_NATIVE_CHECKED_COMPONENT',key,component['branch_index'],component['axis'],flush=True)
    provider=PySCFIterativePolarizability(mf,tolerance=1e-9,prepared_operator=prepared,
        ritz_energies=None if u is None else roots['energies_hartree'],ritz_vectors=u,
        initial_response_vectors=initial,qualified_components=certificate,recycle_space=0,
        component_callback=completed)
    solve_started=time.perf_counter()
    reference_cpu_started=cpu_seconds()
    reference_path=out/'reference-response.json'
    if reference_path.exists():
        prior=json.loads(reference_path.read_text())
        if prior['common_input_sha256']!=sha(fixed/'frozen.json'):
            raise RuntimeError('The completed timing reference has another input')
        result=prior['response'];response_seconds=prior['response_seconds'];elapsed=prior['elapsed_seconds']
        reference_cpu=prior.get('cpu_seconds')
    else:
        result=provider.record(laser_nm=reference['laser_nm'],damping_hartree=reference['damping_hartree'])
        response_seconds=time.perf_counter()-solve_started
        reference_cpu=cpu_seconds()-reference_cpu_started
        elapsed=time.perf_counter()-started
        reference_path.write_text(json.dumps(dict(response=result,response_seconds=response_seconds,
            elapsed_seconds=elapsed,cpu_seconds=reference_cpu,
            common_input_sha256=sha(fixed/'frozen.json')),indent=2)+'\n')
    # Measure the optimized solve again, uninterrupted, from the same frozen
    # input. Production elapsed time can include diagnostic SIGSTOP intervals.
    os.environ['MATRIX_PYSCF_DF_CONTRACTION']='compiled'
    os.environ['MATRIX_PYSCF_LOW_RANK_XC']=('1' if candidate['metadata'].get('xc_density_backend')
        =='native balanced orbital factors' else '0')
    optimized_prepared=prepare_tda_operator(mf,df_exchange_cache=root/'df-exchange-cache')
    pairs_path=Path(state['source_restart'])/'operator-pairs.npz'
    pair_status=json.loads((fixed/'initial-vectors.json').read_text())
    if sha(pairs_path)!=pair_status['operator_pairs_sha256']:
        raise RuntimeError('The common original-operator pairs changed')
    with np.load(pairs_path) as data:vectors,products=np.array(data['vectors']),np.array(data['products'])
    if certificate is not None:
        with np.load(fixed/'response-components.npz') as data:
            vectors=np.vstack((vectors,data['recycle_vectors']))
            products=np.vstack((products,data['recycle_products']))
    optimized_started=time.perf_counter()
    optimized_cpu_started=cpu_seconds()
    action=optimized_prepared.for_reference(mf)[0]
    weights=np.random.default_rng(413).normal(size=len(vectors))
    trial=weights@vectors;expected_action=weights@products
    action_error=float(np.linalg.norm(action(trial)-expected_action)/np.linalg.norm(expected_action))
    if action_error>=1e-10:raise RuntimeError('The timing input fails original-operator qualification')
    optimized_provider=PySCFIterativePolarizability(mf,tolerance=1e-9,
        prepared_operator=optimized_prepared,
        ritz_energies=None if u is None else roots['energies_hartree'],ritz_vectors=u,
        initial_response_vectors=initial,qualified_components=certificate,recycle_space=20,
        initial_krylov_vectors=vectors,initial_krylov_products=products)
    optimized_result=optimized_provider.record(laser_nm=reference['laser_nm'],
                                                damping_hartree=reference['damping_hartree'])
    optimized_seconds=time.perf_counter()-optimized_started
    optimized_cpu=cpu_seconds()-optimized_cpu_started
    (out/'optimized-response.json').write_text(json.dumps(dict(response=optimized_result,
        response_seconds=optimized_seconds,cpu_seconds=optimized_cpu,
        common_input_sha256=sha(fixed/'frozen.json')),indent=2)+'\n')
    actual=np.asarray(result['tensor_au']);expected=np.asarray(candidate['tensor_au'])
    error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    optimized_error=float(np.linalg.norm(np.asarray(optimized_result['tensor_au'])-expected)/np.linalg.norm(expected))
    maximum=max(x['relative_residual'] for x in result['response_diagnostics'])
    optimized_maximum=max(x['relative_residual'] for x in optimized_result['response_diagnostics'])
    record=dict(point=key,host=platform.node(),threads=threads,new_scf_cycles=0,
        scf_array_sha256=fingerprints,common_input_sha256=sha(fixed/'frozen.json'),
        tensor_relative_error=error,optimized_tensor_relative_error=optimized_error,
        maximum_reference_native_residual=maximum,maximum_optimized_native_residual=optimized_maximum,
        reference_elapsed_seconds=elapsed,production_elapsed_seconds=candidate['elapsed_seconds'],
        reference_response_seconds=response_seconds,candidate_response_seconds=optimized_seconds,
        total_time_ratio=response_seconds/optimized_seconds,preserved_components=preserved,
        reference_cpu_seconds=reference_cpu,candidate_cpu_seconds=optimized_cpu,
        cpu_time_ratio=None if reference_cpu is None else reference_cpu/optimized_cpu,
        timing_scope='complete six-equation response stage and native checks, shared prepared DF cache, same frozen continuation input and qualified components; uninterrupted timings, not cold starts',
        reference_record=result,optimized_record=optimized_result,
        passed=bool(error<1e-7 and optimized_error<1e-7 and max(maximum,optimized_maximum)<=1e-9))
    (out/'results.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k not in ('reference_record','optimized_record')},indent=2),flush=True)
    if not record['passed']:raise RuntimeError('The complete six-response comparison did not qualify')


def main():
    if platform.node()!='oracle.sns.it':raise RuntimeError('Run the electronic timing control on Oracle')
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path)
    parser.add_argument('--points',nargs='+',default=['Ag/12-minus','Au/12-minus'])
    parser.add_argument('--freeze',action='store_true');parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--wait-for-candidates',action='store_true')
    args=parser.parse_args();root=args.campaign.resolve()
    if args.threads<1:raise ValueError('Positive thread allocation required')
    if args.wait_for_candidates:
        if args.freeze:raise ValueError('Freeze common inputs before candidate completion')
        while any(not (root/'complex'/key/'response.json').exists() for key in args.points):
            time.sleep(10)
    for key in args.points:
        if args.freeze:freeze(root,key)
        else:compare(root,key,args.threads)


if __name__=='__main__':main()
