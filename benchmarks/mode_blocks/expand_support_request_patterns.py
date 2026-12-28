"""Screen each requested even operator shift over all supplied occupations.

Requests retain their original endpoints. Additional partners use the same
directed wave-coefficient criterion and molecular field as the native guard.
This batches spectator realizations; it neither clips moments nor changes the
selection threshold. New shift families remain subject to the property guard.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import inspect
import fcntl
import json
from pathlib import Path
import socket
import time
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,sha,result_from_reference
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value,_internal


@njit(nogil=True)
def screen_shift(states,shift,data,memo,limit):
    selected=np.zeros(len(states),np.bool_);numerators=np.zeros((len(states),2),np.complex128)
    gap=-np.dot(data.omega,shift.astype(np.float64))
    for row in range(len(states)):
        n=states[row];m=n+shift
        if np.any(m<0) or _internal(n,shift,data):continue
        for direction in range(2):
            a,b=(n,m) if direction==0 else (m,n)
            change=b-a;counter=np.zeros(1,np.int64)
            numerators[row,direction]=(_field_value(1,a,change,data,counter,1000000000,memo)
                +_field_value(8,a,change,data,counter,1000000000,memo)
                -_field_value(9,a,change,data,counter,1000000000,memo))
        largest=max(abs(numerators[row,0]),abs(numerators[row,1]))
        selected[row]=largest>1e-12 and (abs(gap)<=data.tolerance or largest>limit*abs(gap))
    return selected,numerators


def request_shifts(request,nmodes):
    result=set()
    for left,right in request['pairs']:
        a=np.asarray(left);b=np.asarray(right)
        if a.shape!=(nmodes,) or b.shape!=a.shape or np.any(a<0) or np.any(b<0):raise ValueError('Matching nonnegative endpoints required')
        delta=b-a
        if np.any(delta!=np.floor(delta)) or not np.any(delta) or delta.sum()%2 or abs(delta).sum()>6:
            raise ValueError('Nonzero even second-order shift of degree at most six required')
        delta=delta.astype(np.int64)
        if delta[np.flatnonzero(delta)[0]]<0:delta=-delta
        result.add(tuple(map(int,delta)))
    if not result:raise ValueError('Explicit support pairs required')
    return [np.asarray(s,np.int64) for s in sorted(result)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','requests','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--journal',type=Path)
    p.add_argument('--journal-model',type=Path)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--limit',type=float,default=.3);p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--maximum-pairs',type=int,default=1000000)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if min(a.workers,a.batch_size,a.maximum_pairs)<1 or not np.isfinite(a.limit) or a.limit<=0:raise ValueError('Positive resources and coefficient limit required')
    if (a.journal is None)!=(a.journal_model is None):raise ValueError('Journal and its source model are required together')
    a.output.mkdir(parents=True,exist_ok=True);started=time.time()
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',
        a.requests,Path(__file__),Path(inspect.getfile(NativeResonantProperty)))}
    ref=np.load(a.model/'reference.npz');states=np.asarray(ref['states'],np.int64);catalog_states=len(states);journal_rows=None
    if a.journal is not None:
        from journal_support_roots import journal_roots
        with np.load(a.journal_model/'reference.npz') as source:
            states,paths,journal_rows=journal_roots(states,source['states'],str(source['identity']),a.journal)
        for path in [a.journal_model/'reference.npz',*paths]:fixed[str(path.resolve())]=sha(path)
    config=dict(files=fixed,limit=a.limit,batch_size=a.batch_size,maximum_pairs=a.maximum_pairs)
    if (a.output/'inputs.json').exists():
        if json.loads((a.output/'inputs.json').read_text())!=config:raise ValueError('Screening inputs changed')
    else:atomic(a.output/'inputs.json',config)
    request=json.loads(a.requests.read_text());shifts=request_shifts(request,states.shape[1])
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),moment_cache_bytes=0,field_cache_bytes=128*1024**2,
        structural_cache_bytes=128*1024**2)
    unique={};records=[];checked=0;last=0.
    for pair in request['pairs']:
        key=tuple(sorted(tuple(map(int,n)) for n in pair));unique[key]=[list(n) for n in key]
    screen_shift(states[:0],shifts[0],provider.data,provider._field_cache(),a.limit)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for index,pattern in enumerate(shifts):
            for orientation,shift in enumerate((pattern,-pattern)):
                gap=float(-ref['frequencies_cm']@shift)
                def evaluate(first):
                    target=a.output/f'pattern_{index:04d}_{orientation}_{first:09d}.json'
                    if target.exists():return json.loads(target.read_text())
                    initial=states[first:first+a.batch_size]
                    keep,nums=screen_shift(initial,shift,provider.data,provider._field_cache(),a.limit)
                    rows=[dict(occupations=[n.tolist(),(n+shift).tolist()],
                        numerator_cm=[[float(v.real),float(v.imag)] for v in vv],gap_cm=gap)
                        for n,vv in zip(initial[keep],nums[keep])]
                    packet=dict(states=len(initial),records=rows);atomic(target,packet);return packet
                for packet in pool.map(evaluate,range(0,len(states),a.batch_size)):
                    checked+=packet['states']
                    for row in packet['records']:
                        key=tuple(sorted(tuple(n) for n in row['occupations']))
                        if key not in unique:records.append(row);unique[key]=row['occupations']
                    if len(unique)>a.maximum_pairs:raise MemoryError('Selected request count exceeds declared resource guard; no partner discarded')
                    status=dict(phase='screening-request-patterns',patterns=len(shifts),checked_contexts=checked,
                        total_contexts=len(states)*2*len(shifts),selected_pairs=len(unique),elapsed_s=time.time()-started)
                    atomic(a.output/'status.json',status)
                    if time.time()-last>30:print(json.dumps(status),flush=True);last=time.time()
    combined=list(unique.values())
    atomic(a.output/'required_support.json',dict(pairs=combined,occupations=[n for pair in combined for n in pair]))
    for path,digest in fixed.items():
        if sha(Path(path))!=digest:raise ValueError('Input changed during screening')
    atomic(a.output/'screening.json',dict(complete=True,root_states=len(states),catalog_states=catalog_states,journal_rows=journal_rows,patterns=[s.tolist() for s in shifts],
        contexts_checked=checked,selected_pairs=len(combined),additional_pairs=len(records),records=records,
        elapsed_s=time.time()-started,coefficient_limit=a.limit,
        scope='All supplied occupation realizations of requested shifts, in both directions; other shift families and virtual D1 contexts retain the runtime guard'))
    atomic(a.output/'status.json',dict(phase='pattern-screening-complete',selected_pairs=len(combined),elapsed_s=time.time()-started))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
