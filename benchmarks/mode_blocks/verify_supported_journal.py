"""Check saved orders against guarded fresh contractions on a verified host.

A deterministic sample is explicitly distinguished from exhaustive verification.
Each completed chunk is checkpointed; the supplied archive is read-only.
"""
import argparse,fcntl,inspect,json,socket,time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,sha,result_from_reference
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from check_property_batch import check_property_batch,merge_checks


class JournalSelection:
    """Address each journal locally without rescanning the full pair inventory."""
    def __init__(self,total,samples):
        self.total=int(total)
        self.indices=(None if samples==0 else
            np.unique(np.linspace(0,total-1,min(total,samples),dtype=np.int64)))
        self.count=self.total if self.indices is None else len(self.indices)

    def local(self,offset,length):
        if self.indices is None:
            return np.arange(length,dtype=np.int64)
        lo,hi=np.searchsorted(self.indices,[offset,offset+length])
        return self.indices[lo:hi]-offset


def ordered_audit_jobs(pool,jobs,evaluate,window):
    """Bound memory and keep report order while independent chunks overlap.

    Warm the first fresh chunk in the calling thread. Cached chunks need no
    worker; a fresh chunk writes its own receipt before returning, so completed
    work survives even if aggregation stops on an earlier failure.
    """
    if window<1:raise ValueError('Positive pending-chunk limit required')
    pending=deque();warmed=False
    try:
        for job in jobs:
            if job['cached'] is not None:
                pending.append((job,job['cached'],None))
            elif not warmed:
                pending.append((job,evaluate(job),None));warmed=True
            else:
                pending.append((job,None,pool.submit(evaluate,job)))
            if len(pending)>=window:
                item,result,future=pending.popleft()
                yield item,result if future is None else future.result()
        while pending:
            item,result,future=pending.popleft()
            yield item,result if future is None else future.result()
    finally:
        for _,_,future in pending:
            if future is not None:future.cancel()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','archive','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--inherited-audit',type=Path)
    p.add_argument('--inherited-model',type=Path)
    p.add_argument('--inherited-archive',type=Path)
    p.add_argument('--collect-support-requests',action='store_true',help='Finish the exhaustive pass and collect missing parents together')
    p.add_argument('--previous-audit',type=Path,help='Import checked chunks after exact science-input and archive hash validation')
    p.add_argument('--pair-batch-size',type=int,default=32)
    p.add_argument('--samples',type=int,default=0,help='Zero checks every saved pair; positive values select a deterministic distributed sample')
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.workers<1 or a.samples<0 or a.pair_batch_size<1:raise ValueError('Valid worker and sample counts required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=sorted(q for q in (a.archive/'bare_parts').glob('part_*.npz') if q.stem[5:].isdigit())
    if not paths:raise ValueError('A saved-order archive is required')
    code=[Path(inspect.getfile(obj)) for obj in (NativeResonantProperty,SonicPropertyDerivatives,_modalize_sonic_field)]
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',Path(__file__),Path(inspect.getfile(check_property_batch)),*code,*paths)}
    context=dict(files=fixed,samples=a.samples,support_wave_limit=.3,absolute_tolerance_au=2e-10,relative_tolerance=2e-10)
    checkpoint=a.output/'inputs.json'
    if checkpoint.exists():assert json.loads(checkpoint.read_text())==context
    else:atomic(checkpoint,context)
    if a.previous_audit is not None:
        from reuse_audit_chunks import import_checked_chunks
        import_checked_chunks(a.previous_audit,a.output,context)
    ref=np.load(a.model/'reference.npz');states=ref['states'];identity=str(ref['identity'])
    lengths=[]
    for path in paths:
        with np.load(path) as z:
            if str(z['identity'])!=identity:raise ValueError('Archive identity mismatch')
            lengths.append(len(z['pairs']))
    total=sum(lengths);selected=JournalSelection(total,a.samples)
    if not selected.count:raise ValueError('No saved pairs to verify')
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    derivatives=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,derivatives,
        modalized=_modalize_sonic_field(field),support_wave_limit=.3,maximum_work=1000000000,
        moment_cache_bytes=0,field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    inherited=None
    if a.inherited_audit is not None:
        if a.inherited_model is None or a.inherited_archive is None:raise ValueError('Inherited model and archive required')
        from reuse_even_audit import EvenAuditReuse
        try:
            inherited=EvenAuditReuse(a.inherited_audit,a.inherited_model,a.inherited_archive,a.model,context,states,provider,derivatives.first)
            atomic(a.output/'inheritance.json',inherited.proof)
        except (ValueError,AssertionError) as error:
            atomic(a.output/'inheritance.json',dict(reused=False,reason=str(error),fresh_exhaustive_verification_required=True))
    from exact_property_selection import ExactPropertySelection
    selection=ExactPropertySelection(states,provider) if hasattr(provider,'data') else None
    started=time.time();lookup={tuple(s):i for i,s in enumerate(states)};checked=0;maximum=0.;failures=[];failure_keys=set();last_status=0.
    def jobs():
        offset=0
        for file_index,(path,length) in enumerate(zip(paths,lengths)):
            local=selected.local(offset,length);offset+=length
            if not len(local):continue
            pairs=orders=None
            for first in range(0,len(local),512):
                receipt=a.output/f'checked_{file_index:06d}_{first:06d}.json'
                if receipt.exists():
                    yield dict(receipt=receipt,cached=json.loads(receipt.read_text()))
                    continue
                if pairs is None:
                    with np.load(path) as z:pairs=z['pairs'][local];orders=z['orders'][local]
                pp=pairs[first:first+512];oo=orders[first:first+512]
                # Reuse proofs maintain a file-local cache; prepare them on
                # this single producer thread before submitting numerical work.
                reused=inherited.rows(path.name,first,pp,oo) if inherited is not None else None
                yield dict(receipt=receipt,cached=None,pairs=pp,orders=oo,inherited=reused)
            if sha(path)!=fixed[str(path.resolve())]:raise ValueError('Saved archive changed during verification')

    def evaluate(job):
        pp=job['pairs'];oo=job['orders'];reused=job['inherited']
        if reused is not None:
            safe,previous_result=reused;fresh=np.flatnonzero(~safe);parts=[previous_result]
            for first in range(0,len(fresh),a.pair_batch_size):
                take=fresh[first:first+a.pair_batch_size]
                parts.append(check_property_batch(provider,states,pp[take],oo[take],lookup,selection=selection))
            result=merge_checks(parts);result['inherited_unchanged_pairs']=int(safe.sum())
        else:
            parts=[check_property_batch(provider,states,pp[:1],oo[:1],lookup,selection=selection)]
            for first in range(1,len(pp),a.pair_batch_size):
                parts.append(check_property_batch(provider,states,pp[first:first+a.pair_batch_size],
                    oo[first:first+a.pair_batch_size],lookup,selection=selection))
            result=merge_checks(parts)
        atomic(job['receipt'],result)
        return result

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=ordered_audit_jobs(pool,jobs(),evaluate,2*a.workers)
        try:
            for job,result in results:
                checked+=result['checked'];maximum=max(maximum,result['maximum_error_au'])
                for failure in result['failures']:
                    key=(tuple(sorted(map(tuple,failure['occupations']))) if failure['reason']=='resonant support required'
                         else tuple(failure['pair']))
                    if key not in failure_keys:failure_keys.add(key);failures.append(failure)
                report=dict(host=socket.gethostname(),reference_identity=identity,archive_pairs=total,selected_pairs=selected.count,
                    checked_pairs=checked,maximum_error_au=maximum,failures=failures,complete=checked==selected.count,
                    exhaustive=a.samples==0 or selected.count==total,elapsed_s=time.time()-started)
                report['verified']=report['complete'] and not failures
                fatal=any(r['reason']!='resonant support required' for r in result['failures'])
                stop=bool(failures) and (not a.collect_support_requests or fatal or len(failures)>=100000)
                if report['complete'] or stop or time.time()-last_status>=30:
                    atomic(a.output/'verification.json',report)
                    print(json.dumps({k:v for k,v in report.items() if k!='failures'},allow_nan=False),flush=True)
                    last_status=time.time()
                if stop or (report['complete'] and failures):
                    needed=[r for r in failures if r['reason']=='resonant support required']
                    if needed:atomic(a.output/'required_support.json',dict(occupations=[s for r in needed for s in r['occupations']],
                        pairs=[r['occupations'] for r in needed]))
                    raise SystemExit(2)
        finally:
            results.close()
    for path,digest in fixed.items():assert sha(Path(path))==digest


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
