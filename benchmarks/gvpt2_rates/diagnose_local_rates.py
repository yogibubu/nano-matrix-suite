"""State-resolved rate/branching sensitivity, including reversed channels."""
from pathlib import Path
import argparse,hashlib,json,platform
import numpy as np
from run_prepared_molecular_cascade import prepare
from benchmark_local_cascade_rates import continued_result
from continued_operators import read_continuation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('directory','field','dipole','continuation','comparison'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    report=json.loads((a.comparison/'report.json').read_text());identity=report['source_sha256']
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    with np.load(a.comparison/f'reprojected_rates_{digest}.npz') as z:positions=z['positions'];updated=z['rates_s_inverse']
    result,_,_,_,_=prepare(a.field,a.dipole,22000.,16,25000,a.directory)
    with np.load(a.continuation) as z:L=z['linear_cm'];X=z['quadratic_cm']
    continuation=read_continuation(a.continuation,L,X);new,changed,_=continued_result(result,L,X,continuation)
    with np.load(a.directory/'resolved_graph.npz') as z:pairs=z['pairs'];rates=z['rates_s_inverse'];states=z['states']
    lookup={tuple(s):i for i,s in enumerate(result.states)};mapping=np.array([lookup[tuple(s)] for s in states]);e=new.energies_cm[mapping]
    endpoints=pairs[positions];old_up=endpoints[:,0];new_up=np.where(e[endpoints[:,0]]>=e[endpoints[:,1]],endpoints[:,0],endpoints[:,1]);same=old_up==new_up
    rows=[]
    for m,model in enumerate(('M+E','M')):
        R=rates[m];old=R[positions];fresh=updated[m];gamma=np.bincount(pairs[:,0],weights=R,minlength=len(states))
        oldmass=np.bincount(old_up,weights=old,minlength=len(states));newmass=np.bincount(new_up,weights=fresh,minlength=len(states))
        newgamma=gamma-oldmass+newmass
        inv=lambda g:np.divide(1.,g,out=np.zeros_like(g),where=g>0)
        inverse=inv(gamma);newinverse=inv(newgamma)
        variation=(gamma-oldmass)*abs(inverse-newinverse)
        variation+=np.bincount(old_up[same],weights=abs(old[same]*inverse[old_up[same]]-fresh[same]*newinverse[new_up[same]]),minlength=len(states))
        variation+=np.bincount(old_up[~same],weights=old[~same]*inverse[old_up[~same]],minlength=len(states))
        variation+=np.bincount(new_up[~same],weights=fresh[~same]*newinverse[new_up[~same]],minlength=len(states))
        tv=variation/2;largest=int(tv.argmax())
        oldvector=np.zeros(len(states));column=pairs[:,0]==largest
        np.add.at(oldvector,pairs[column,1],R[column]);newvector=oldvector.copy()
        remove=old_up==largest;add=new_up==largest
        np.add.at(newvector,endpoints[remove,1],-old[remove])
        new_lower=np.where(same,endpoints[:,1],endpoints[:,0])
        np.add.at(newvector,new_lower[add],fresh[add])
        direct=float(.5*abs(oldvector/oldvector.sum()-newvector/newvector.sum()).sum())
        np.testing.assert_allclose(direct,tv[largest],rtol=0,atol=2e-12)
        rows.append(dict(model=model,incident_rate_L1_relative=float(abs(fresh-old).sum()/old.sum()),
            maximum_absolute_rate_change_s_inverse=float(abs(fresh-old).max()),
            originally_positive_incident_pairs=int((old>0).sum()),continued_positive_incident_pairs=int((fresh>0).sum()),
            maximum_branching_TV=float(tv.max()),independent_maximum_column_TV=direct,maximum_branching_source_occupation=states[largest].tolist(),
            largest_changed_population_decay_rate_relative=float(np.max(np.divide(abs(newgamma-gamma),gamma,out=np.zeros_like(gamma),where=gamma>0)))))
    out=dict(host=platform.node(),reversed_incident_channels=int((~same).sum()),records=rows,
        source_sha256=identity|{str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        scope='All incident channels and full outgoing-column normalization. Small cascade changes do not imply every state-resolved rate is unchanged.')
    (a.comparison/'rate_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
