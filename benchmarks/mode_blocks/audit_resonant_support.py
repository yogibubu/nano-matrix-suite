"""Read-only external-partner audit of archived cold and large hot moments.

The finite inventory and its strongest mechanical second-order moments define
the controls. Passing this audit qualifies those controls, not an entire basis.
"""
import argparse,json,socket,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,result_from_reference,sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','archive','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--controls',type=int,default=32)
    p.add_argument('--inventory-model',type=Path,
        help='Original reference for a saved pair inventory when auditing an enlarged support')
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.controls<1:raise ValueError('Positive control count required')
    a.output.mkdir(parents=True,exist_ok=True);started=time.time()
    ref=np.load(a.model/'reference.npz');states=ref['states'];field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),maximum_work=1000000000,
        moment_cache_bytes=0,support_wave_limit=.3)
    inventory_identity=str(ref['identity'])
    if a.inventory_model is not None:
        with np.load(a.inventory_model/'reference.npz') as previous:
            np.testing.assert_array_equal(states[:len(previous['states'])],previous['states'])
            np.testing.assert_array_equal(ref['frequencies_cm'],previous['frequencies_cm'])
            inventory_identity=str(previous['identity'])
    strongest=[];inventory=0
    for path in sorted((a.archive/'bare_parts').glob('part_*.npz')):
        if '.pending' in path.name:continue
        with np.load(path) as z:
            if str(z['identity'])!=inventory_identity:raise ValueError('Archive identity mismatch')
            pairs=z['pairs'];orders=z['orders'];inventory+=len(pairs)
            scores=np.linalg.norm(orders[:,2,3:],axis=1)
            ids=np.argsort(scores)[-a.controls:]
            strongest.extend((float(scores[k]),tuple(map(int,pairs[k]))) for k in ids)
            strongest=sorted(strongest,reverse=True)[:a.controls]
    vacuum=int(np.flatnonzero(states.sum(1)==0)[0])
    controls=sorted(set(pair for _,pair in strongest)|{(vacuum,int(i)) for i in np.flatnonzero(states.sum(1)==1)})
    report=dict(host=socket.gethostname(),reference_identity=str(ref['identity']),inventory_identity=inventory_identity,inventory_pairs=inventory,
        controls=len(controls),records=[],complete=False,input_sha256={str(q):sha(q) for q in
        (a.model/'reference.npz',a.case/'field.npz',a.case/'dipole.npz')},
        scope='Cold fundamentals and largest archived mechanical M2; this is not a full-support convergence certificate')
    lookup={tuple(s):i for i,s in enumerate(states)}
    if a.inventory_model is not None:
        path=a.inventory_model/'reference.npz';report['input_sha256'][str(path)]=sha(path)
    for i,j in controls:
        record=dict(pair=[i,j])
        try:
            orders=provider.moments(states[[i]],states[[j]])
            if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite moment')
            record.update(passed=True,maximum_order_au=float(np.max(abs(orders))))
        except ValueError as error:
            if error.args[0]!='resonant support required':raise
            _,n,shift,real,imag,gap=error.args
            # Independently re-evaluate the directed numerator; no exception
            # payload alone is accepted as evidence of a numerical pole.
            data=provider.data._replace(support_wave_limit=np.inf)
            memo=provider._field_cache();counter=np.zeros(1,np.int64)
            numerator=sum(sign*_field_value(k,n,shift,data,counter,1000000000,memo)
                          for k,sign in ((1,1),(8,1),(9,-1)))
            np.testing.assert_allclose(numerator,complex(real,imag),atol=1e-10,rtol=1e-10)
            record.update(passed=False,occupations=[n.tolist(),(n+shift).tolist()],
                catalog_indices=[lookup.get(tuple(n)),lookup.get(tuple(n+shift))],
                numerator_cm=[float(numerator.real),float(numerator.imag)],gap_cm=float(gap),
                coefficient=None if gap==0 else float(abs(numerator/gap)))
        report['records'].append(record);report['elapsed_s']=time.time()-started
        atomic(a.output/'audit.json',report);print(json.dumps(record),flush=True)
    report.update(complete=True,all_controls_passed=all(row['passed'] for row in report['records']))
    atomic(a.output/'audit.json',report)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
