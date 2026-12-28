"""Frozen-cache timing/parity of the exact exchange kernel; no SCF or QM points."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import h5py
import numpy as np
from threadpoolctl import ThreadpoolController


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def main():
    if platform.node()!='oracle.sns.it':raise RuntimeError('Run the substantial kernel control on Oracle')
    parser=argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--point',default='Ag/12-minus')
    parser.add_argument('--reference-record',default='df-response-qualification/Ag/results.json')
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--pause-owned-response',type=int)
    args=parser.parse_args();root=args.campaign.resolve();point=root/'complex'/args.point
    if args.pause_owned_response is not None:
        proc=Path('/proc')/str(args.pause_owned_response)
        command=proc.joinpath('cmdline').read_bytes().split(b'\0')
        expected=args.point.split('/')
        if (proc.stat().st_uid!=os.getuid() or proc.joinpath('cwd').resolve()!=root
                or b'point' not in command
                or command[command.index(b'--metal')+1].decode()!=expected[0]
                or command[command.index(b'--band')+1].decode()+'-'+command[command.index(b'--side')+1].decode()!=expected[1]):
            raise RuntimeError('The numerical control may pause only its owned matching response')
        stopped=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]=='T'
        try:
            if not stopped:os.kill(args.pause_owned_response,signal.SIGSTOP)
            # Keep the guardian outside the compiled test process: even a
            # native crash or timeout must release the preserved calculation.
            child=[sys.executable,'-u',str(Path(__file__).resolve()),str(root),
                '--point',args.point,'--reference-record',args.reference_record,
                '--threads',str(args.threads)]
            subprocess.run(child,check=True,timeout=900)
        finally:
            if not stopped and proc.exists():os.kill(args.pause_owned_response,signal.SIGCONT)
        return
    from pyscf import lib
    from matrix_pyscf.df_tda import DFExchangeTensor
    from matrix_pyscf.native_df_exchange import compiled_exchange,compiled_exchange_module
    module=compiled_exchange_module()
    if module is None or not module.parallel_available():raise RuntimeError('Build the parallel optional response extension first')
    if args.threads<1:raise ValueError('Positive thread allocation required')
    lib.num_threads(args.threads)
    record=json.loads((root/args.reference_record).read_text())
    with h5py.File(point/'scf.chk','r',locking=False) as archive:
        values={k:np.asarray(archive['scf/'+k][()]) for k in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    fingerprints={k:digest(v) for k,v in values.items()}
    if fingerprints!=record['scf_array_sha256']:raise RuntimeError('The numerical control has different frozen orbitals')
    caches=[]
    for term in record['metadata']['exchange_cache_terms']:
        identity=dict(term);weight=identity.pop('weight')
        matching=[]
        for path in (root/'df-exchange-cache').glob('*/status.json'):
            state=json.loads(path.read_text())
            if state['identity']==identity and state.get('complete'):matching.append((path.parent,state))
        if not matching:raise RuntimeError('Preserve the complete qualified exchange cache')
        path,state=matching[0];oo=np.load(path/'oo.npy',mmap_mode='r');vv=np.load(path/'vv.npy',mmap_mode='r')
        if digest(oo)!=state['oo_sha256'] or digest(vv)!=state['vv_sha256']:
            raise RuntimeError('The qualified exchange tensors changed')
        tensor=SimpleNamespace(oo=oo,vv=vv,no=identity['noccupied'],nv=identity['nvirtual'],
                               naux=identity['naux'],blocksize=identity['blocksize'])
        caches.append((weight,tensor))
    restart=point/'response-restart'
    with np.load(restart/'initial-vectors.npz') as data:v=np.array(data['vectors'][0,0])
    if not np.any(v):raise RuntimeError('Use a saved nonzero response vector for this control')
    v=v/np.linalg.norm(v);no,nv=caches[0][1].no,caches[0][1].nv
    vectors=np.ascontiguousarray(np.stack((v.real.reshape(no,nv),v.imag.reshape(no,nv))))
    os.environ['MATRIX_PYSCF_DF_CONTRACTION']='python'
    results=[]
    # Production splits a complex electronic vector into two real vectors.
    # Both implementations use that same batch and the same twelve-core budget.
    with ThreadpoolController().limit(limits=args.threads,user_api='blas'):
        for backend in ('numpy','compiled','numpy'):
            start=time.monotonic();out=np.zeros_like(vectors)
            for weight,tensor in caches:
                if backend=='numpy':value=DFExchangeTensor.apply(tensor,vectors)
                else:value=compiled_exchange(tensor.oo,tensor.vv,vectors,threads=args.threads)
                out+=weight*value
            results.append((backend,time.monotonic()-start,out))
            print('KERNEL_CONTROL',backend,results[-1][1],flush=True)
    reference=results[0][2]
    error=float(np.linalg.norm(results[1][2]-reference)/np.linalg.norm(reference))
    repeat=float(np.linalg.norm(results[2][2]-reference)/np.linalg.norm(reference))
    result=dict(host=platform.node(),point=args.point,new_scf_cycles=0,
        scf_array_sha256=fingerprints,threads=args.threads,complex_vector_real_batch=2,
        relative_error=error,reference_repeat_error=repeat,
        timings_seconds=[dict(backend=name,seconds=seconds) for name,seconds,_ in results],
        speed_ratio=min(results[0][1],results[2][1])/results[1][1],passed=bool(error<1e-10 and repeat<1e-12))
    target=root/('native-exchange-'+args.point.replace('/','-')+'.json')
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
    if not result['passed']:raise RuntimeError('The exact compiled exchange did not qualify')


if __name__=='__main__':main()
