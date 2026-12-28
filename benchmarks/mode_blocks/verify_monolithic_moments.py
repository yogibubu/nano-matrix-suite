"""Exhaustively audit a monolithic saved moment array without loading it in RAM.

Lossless temporary NPY copies permit bounded reads. Exact operator-degree and
symmetry zeros are checked directly; all other rows are freshly contracted with
the external-support guard. No original field, moment or rate is overwritten.
"""
import argparse
import fcntl
import json
import shutil
import socket
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,sha,result_from_reference
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','moments','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--rows-per-chunk',type=int,default=65536)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if min(a.workers,a.rows_per_chunk)<1:raise ValueError('Positive worker and chunk counts required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    def status(phase,**kw):
        r=dict(host=socket.gethostname(),phase=phase,elapsed_s=time.time()-started,**kw)
        atomic(a.output/'status.json',r);print(json.dumps(r),flush=True)
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',
        a.model/'reference.npz',a.moments,Path(__file__))}
    config=dict(files=fixed,rows_per_chunk=a.rows_per_chunk,support_wave_limit=.3,atol_au=2e-10,rtol=2e-10)
    if (a.output/'inputs.json').exists():
        if json.loads((a.output/'inputs.json').read_text())!=config:raise ValueError('Inputs changed since checkpoint')
    else:atomic(a.output/'inputs.json',config)
    raw=a.output/'lossless_arrays';raw.mkdir(exist_ok=True)
    with zipfile.ZipFile(a.moments) as archive:
        for name in ('pairs.npy','orders.npy'):
            target=raw/name
            if not target.exists():
                status('extracting-lossless-array',array=name)
                pending=target.with_suffix('.pending')
                with archive.open(name) as source,pending.open('wb') as destination:
                    shutil.copyfileobj(source,destination,length=16*1024**2)
                pending.replace(target)
    pairs=np.load(raw/'pairs.npy',mmap_mode='r');orders=np.load(raw/'orders.npy',mmap_mode='r')
    if pairs.ndim!=2 or pairs.shape[1]!=2 or orders.shape!=(len(pairs),3,6):raise ValueError('Canonical three-order six-component archive required')
    ref=np.load(a.model/'reference.npz');states=ref['states']
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=.3,maximum_work=1000000000,
        moment_cache_bytes=0,field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    parity=np.array([_gf2_reduce(int.from_bytes(row.tobytes(),'little'),provider.h_symmetry_basis)
        for row in np.packbits(states&1,axis=1,bitorder='little')],dtype=object)
    quantum=states.sum(1);checked=fresh=zeros=0;maximum=0.;warmed=False
    def contract(packet):
        ids,expected=packet;left,right=states[ids[:,0]],states[ids[:,1]]
        try:actual=provider.moments(left,right)
        except ValueError as error:
            if error.args[0]!='resonant support required':raise
            _,n,shift,real,imag,gap=error.args
            return dict(passed=False,reason='resonant support required',
                occupations=[n.tolist(),(n+shift).tolist()],numerator_cm=[real,imag],gap_cm=gap)
        err=float(np.max(abs(actual-expected),initial=0.))
        return dict(passed=bool(np.all(np.isfinite(actual)) and np.allclose(actual,expected,atol=2e-10,rtol=2e-10)),
            reason='saved orders disagree with fresh contraction',maximum_error_au=err,pairs=len(ids))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for first in range(0,len(pairs),a.rows_per_chunk):
            end=min(first+a.rows_per_chunk,len(pairs));receipt=a.output/f'checked_{first:09d}.json'
            if receipt.exists():record=json.loads(receipt.read_text())
            else:
                pp=np.asarray(pairs[first:end]);oo=np.asarray(orders[first:end])
                if np.any(pp<0) or np.any(pp>=len(states)) or np.any(pp[:,0]>pp[:,1]):raise ValueError('Invalid canonical pair')
                # D1 with two cubic interactions has degree at most seven;
                # D2/F3 and D3 terms have lower degree. No numerical cutoff.
                degree=np.abs(states[pp[:,0]]-states[pp[:,1]]).sum(1)
                symmetry=np.fromiter((int(x)^int(y) in provider.allowed_property_cosets
                    for x,y in zip(parity[pp[:,0]],parity[pp[:,1]])),bool,len(pp))
                cold=((quantum[pp[:,0]]==0)&(quantum[pp[:,1]]==1))|((quantum[pp[:,1]]==0)&(quantum[pp[:,0]]==1))
                implicit=(degree>7)|~(symmetry|cold)
                zero_error=float(np.max(abs(oo[implicit]),initial=0.))
                if zero_error>2e-10:raise ValueError('Saved nonzero exceeds exact degree or symmetry selection',first,zero_error)
                ids=np.flatnonzero(~implicit)
                packets=[(pp[rows],oo[rows]) for rows in (ids[k:k+64] for k in range(0,len(ids),64))]
                rows=[]
                if packets and not warmed:
                    rows.append(contract(packets.pop(0)));warmed=True
                rows.extend(pool.map(contract,packets))
                failures=[row for row in rows if not row['passed']]
                record=dict(rows=len(pp),fresh_pairs=len(ids),implicit_zero_pairs=int(implicit.sum()),
                    maximum_error_au=max([zero_error,*[row.get('maximum_error_au',0.) for row in rows]]),failures=failures)
                atomic(receipt,record)
            checked+=record['rows'];fresh+=record['fresh_pairs'];zeros+=record['implicit_zero_pairs']
            maximum=max(maximum,record['maximum_error_au'])
            report=dict(archive_pairs=len(pairs),checked_pairs=checked,fresh_pairs=fresh,implicit_zero_pairs=zeros,
                maximum_error_au=maximum,failures=record['failures'],complete=checked==len(pairs),
                exhaustive=True,verified=checked==len(pairs) and not record['failures'],elapsed_s=time.time()-started)
            atomic(a.output/'verification.json',report)
            status('auditing-saved-moments',checked_pairs=checked,archive_pairs=len(pairs),fresh_pairs=fresh,
                implicit_zero_pairs=zeros,maximum_error_au=maximum)
            if record['failures']:
                needed=[r for r in record['failures'] if r['reason']=='resonant support required']
                if needed:atomic(a.output/'required_support.json',dict(occupations=[s for r in needed for s in r['occupations']],pairs=[r['occupations'] for r in needed]))
                status('qualification-failed',failures=record['failures']);raise SystemExit(2)
    for path,digest in fixed.items():
        if sha(Path(path))!=digest:raise ValueError('Input changed during audit')
    status('saved-moments-exhaustively-qualified',checked_pairs=checked,fresh_pairs=fresh,
        implicit_zero_pairs=zeros,maximum_error_au=maximum,verified=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
