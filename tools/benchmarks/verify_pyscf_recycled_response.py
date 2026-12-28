"""Qualify completed, frozen-SCF recycled responses on the compute host."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import h5py
import numpy as np


def qualify_point(root, key):
    point=root/'complex'/key
    response=json.loads((point/'response.json').read_text())
    frozen=json.loads((point/'scf-qualified.json').read_text())
    start=json.loads((point/'response-started.json').read_text())
    reference=json.loads((root/'reference.json').read_text())
    with h5py.File(point/'scf.chk','r',locking=False) as archive:
        arrays={k:np.asarray(archive['scf/'+k][()])
                for k in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k,v in arrays.items()}
    if hashes!=frozen['scf_array_sha256'] or hashes!=start['scf_array_sha256']:
        raise RuntimeError('The completed response and frozen SCF differ')
    metadata=response['metadata'];checks=response['response_diagnostics']
    nocc=int(np.count_nonzero(arrays['mo_occ']))
    full_space=nocc*(arrays['mo_coeff'].shape[1]-nocc)
    if (metadata['n_excitations']!=full_space or not response['resumed_scf']
            or response['negative_root_filter'] or not response['tda_stability']['passed']
            or response['laser_nm']!=reference['laser_nm']
            or response['damping_hartree']!=reference['damping_hartree']
            or start['response_tolerance']!=1e-9 or len(checks)!=6
            or {(x['branch'],x['axis']) for x in checks}!={(s,a) for s in (-1,1) for a in range(3)}):
        raise RuntimeError('The physical response, full space or thresholds changed')
    for check in checks:
        if (not check['solver'].startswith('scipy GCROT')
                or not np.isfinite(check['relative_residual'])
                or not np.isfinite(check['cached_operator_relative_residual'])
                or max(check['relative_residual'],check['cached_operator_relative_residual'])>1e-9):
            raise RuntimeError('An original-operator residual or recycled solve did not qualify')
    tensor=np.asarray(response['tensor_au'])
    if tensor.shape!=(3,3,2) or not np.isfinite(tensor).all():
        raise RuntimeError('The complex response tensor is incomplete')
    record=dict(point=key,passed=True,new_scf_cycles=0,n_excitations=full_space,
        scf_array_sha256=hashes,laser_nm=response['laser_nm'],
        damping_hartree=response['damping_hartree'],
        maximum_native_residual=max(x['relative_residual'] for x in checks),
        matrix_products=sum(x['matrix_products'] for x in checks),
        diagnostics=checks,elapsed_seconds=response['elapsed_seconds'],
        tensor_au=response['tensor_au'],
        response_sha256=hashlib.sha256((point/'response.json').read_bytes()).hexdigest())
    restart=point/'response-restart'
    if (restart/'initial-vectors.json').exists():
        saved=json.loads((restart/'initial-vectors.json').read_text())
        record['preserved_components']=saved.get('completed_components',0)
        record['restored_columns']=saved.get('current_cycle_columns',saved.get('source_columns',0))
        record['timing_scope']='warm continuation; not a cold-start speedup'
        count=record['preserved_components']
        if count:
            with np.load(restart/'initial-vectors.npz') as data:old=data['vectors'].reshape(6,-1)[:count]
            with np.load(point/'response-components.npz') as data:new=data['response_vectors'].reshape(6,-1)[:count]
            record['preserved_solution_relative_errors']=[float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
                for x,y in zip(old,new,strict=True)]
    return record


def main():
    if platform.node()!='oracle.sns.it':
        raise RuntimeError('Qualify these electronic responses on Oracle')
    parser=argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--points',nargs='+',default=['Ag/12-minus','Au/12-minus'])
    args=parser.parse_args();root=args.campaign.resolve()
    records=[qualify_point(root,key) for key in args.points]
    result=dict(passed=True,host=platform.node(),points=records)
    target=root/'laser-recycled-qualification.json'
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
