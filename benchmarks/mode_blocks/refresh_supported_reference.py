"""Qualify and update saved moment orders after a finite-support enlargement.

Only an unchanged first-order partition permits the exact sparse even-projector
update. Required partners are reported explicitly; no moment is clipped.
"""
import argparse,fcntl,json,socket,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,sha,result_from_reference
from refresh_even_property_journal import refresh_even_property_journal
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty,_internal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','old-model','new-model','archive','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time();last=[0.]
    def progress(data):
        data=dict(data,elapsed_s=time.time()-started)
        atomic(a.output/'status.json',data)
        if time.time()-last[0]>60:print(json.dumps(data),flush=True);last[0]=time.time()
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',
        a.old_model/'reference.npz',a.new_model/'reference.npz',Path(__file__))}
    if (a.output/'inputs.json').exists():assert json.loads((a.output/'inputs.json').read_text())==fixed
    else:atomic(a.output/'inputs.json',fixed)
    old=np.load(a.old_model/'reference.npz');new=np.load(a.new_model/'reference.npz');states=new['states']
    np.testing.assert_array_equal(states[:len(old['states'])],old['states'])
    for key in ('frequencies_cm','virtual_fermi_shifts','virtual_fermi_zero_cm'):
        np.testing.assert_array_equal(new[key],old[key])
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    modal=_modalize_sonic_field(field)
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    first=np.r_[d1,d1]
    prop=SonicPropertyDerivatives(first,np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    controls=dict(modalized=modal,maximum_work=1000000000,moment_cache_bytes=0,
                  field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    before=NativeResonantProperty.from_gvpt2(result_from_reference(old),field,prop,**controls)
    after=NativeResonantProperty.from_gvpt2(result_from_reference(new),field,prop,prepared=before,support_wave_limit=.3,**controls)
    pairs=[]
    for i,j in new['explicit_resonance_pairs']:
        n=states[i];shift=states[j]-n
        if _internal(n,shift,before.data):continue
        if shift.sum()%2:raise ValueError('Changed first-order partition; sparse even-only update is invalid')
        if not _internal(n,shift,after.data):raise ValueError('New projector is not active')
        pairs.append((int(i),int(j)))
    pairs=np.asarray(pairs,np.int64).reshape(-1,2)
    # Verify the saved orders' actual convention, rather than relying only on
    # the archive identity. Distributed and strongest controls span the file.
    samples=[]
    paths=sorted(q for q in (a.archive/'bare_parts').glob('part_*.npz') if q.stem[5:].isdigit())
    if not paths:raise ValueError('An immutable saved-order journal is required')
    for k in np.unique(np.linspace(0,len(paths)-1,min(8,len(paths)),dtype=int)):
        with np.load(paths[k]) as z:
            if str(z['identity'])!=str(old['identity']):raise ValueError('Old journal identity mismatch')
            pp=z['pairs'];oo=z['orders']
            if len(pp):
                ids=np.unique([0,len(pp)-1,int(np.argmax(np.linalg.norm(oo[:,2,3:],axis=1)))])
                samples.extend((pp[i].copy(),oo[i].copy()) for i in ids)
    gauge_error=0.
    for pair,expected in samples:
        actual=before.moments(states[pair[:1]],states[pair[1:]])[0]
        gauge_error=max(gauge_error,float(np.max(abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,atol=2e-8,rtol=2e-8)
    progress(dict(phase='old-orders-qualified',controls=len(samples),maximum_error_au=gauge_error,new_even_projectors=len(pairs)))
    try:
        report=refresh_even_property_journal(before,after,states,pairs,first,
            a.archive/'bare_parts',a.output/'bare_parts',str(old['identity']),str(new['identity']),
            workers=a.workers,progress=progress,journal_state_count=len(old['states']))
    except ValueError as error:
        if error.args[0]=='resonant support required':
            _,n,shift,real,imag,gap=error.args
            atomic(a.output/'required_support.json',dict(occupations=[n.tolist(),(n+shift).tolist()],
                pairs=[[n.tolist(),(n+shift).tolist()]],numerator_cm=[real,imag],gap_cm=gap))
            progress(dict(phase='additional-support-required'))
        raise
    for q,digest in fixed.items():assert sha(Path(q))==digest
    report.update(old_order_controls=len(samples),maximum_old_order_control_error_au=gauge_error,
        phase='saved-orders-qualified-and-updated',cascade_probabilities_qualified=False)
    atomic(a.output/'refresh_validation.json',report);progress(report)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
