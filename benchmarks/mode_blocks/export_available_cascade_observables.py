"""Export physical preparations from complete corrected source columns.

Does not acquire or modify moments. Unknown sources stay absorbing boundaries;
partial results never receive a completed-cascade label.
"""
import argparse,json,socket,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from replay_verified_cascade import propagate,profile
from requalify_cascade import atomic,sha,save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','cascade','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--windows-cm',type=float,nargs='*',default=[])
    p.add_argument('--half-width-cm',type=float,default=100.)
    p.add_argument('--target',type=float,default=.005)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if not 0<a.target<1 or a.half_width_cm<=0:raise ValueError('Positive width and fractional coverage target required')
    a.output.mkdir(exist_ok=True,parents=True);started=time.time()
    with np.load(a.model/'preparation.npz') as z:
        e=z['energies_cm'];identity=str(z['identity']);z['initial_population']
    # Snapshot only atomically completed files; acquisition may keep appending.
    paths=sorted(q for q in a.cascade.glob('source_*.npz') if q.stem[7:].isdigit())
    acquired={};digests={}
    for path in paths:
        with np.load(path) as z:
            if str(z['identity'])!=identity:raise ValueError('Mixed reference identities')
            source=int(z['source']);lower=z['lower'];rates=z['rates']
        np.testing.assert_array_equal(lower,np.flatnonzero(e<e[source]))
        if rates.shape!=(2,len(lower)) or not np.isfinite(rates).all() or np.any(rates<0):raise ValueError('Invalid complete source')
        acquired[source]=(lower,rates);digests[str(path)]=sha(path)
    # An independent reachability test identifies sources whose entire emitting
    # descendant graph is known. Exact zero rates only; no intensity cutoff.
    closed=np.zeros((2,len(e)),bool);closed[:,e<=1e-9]=True
    for source in np.argsort(e):
        if source not in acquired:continue
        lower,rates=acquired[source]
        for m in range(2):closed[m,source]=np.all(closed[m,lower[rates[m]>0]])
    radiative=np.zeros(len(e),bool)
    for source,(lower,rates) in acquired.items():radiative[source]=np.all(rates.sum(axis=1)>0)
    candidates=np.flatnonzero(closed.all(axis=0)&(e>1e-9)&radiative)
    edges=np.linspace(0,max(float(e.max())+1,4000.),4001);grid=np.linspace(500.,4000.,3501)
    specifications=[]
    for center in a.windows_cm:
        initial=((e>=center-a.half_width_cm)&(e<center+a.half_width_cm)).astype(float)
        if initial.any():specifications.append((f'window_{center:g}',initial/initial.sum(),dict(window_cm=[center-a.half_width_cm,center+a.half_width_cm])))
    if len(candidates):
        source=int(candidates[np.argmax(e[candidates])]);initial=np.zeros(len(e));initial[source]=1
        specifications.append(('highest_closed_source',initial,dict(source=source,energy_cm=float(e[source]),selection='Highest energy among sources with both complete emitting descendant graphs; exact zeros only')))
    records=[]
    for name,initial,metadata in specifications:
        result=propagate(e,initial,acquired,edges)
        q=max(r['unresolved_first_hit_probability'] for r in result['summary'])
        rE=max(r['unresolved_energy_fraction'] for r in result['summary'])
        complete=bool(q<a.target and rE<a.target)
        active=np.any(result['line_flow']>0,axis=0)
        spectrum=profile(result['line_gaps_cm'][active],result['line_flow'][:,active],grid)
        save(a.output/(name+'.npz'),identity=identity,initial_population=initial,energies_cm=e,
            frequency_edges_cm=edges,grid_cm=grid,profile_photons_per_cm=spectrum,
            photon_yields=result['photon_yields'],emitted_energy_histogram_cm=result['emitted_energy_histogram_cm'],
            frontier=result['frontier'],terminal=result['terminal'])
        record=dict(preparation=name,**metadata,summary=result['summary'],coverage_target=a.target,
            coverage_target_reached=complete,full_cooling_time_available=bool(q==0 and all(r['known_terminal_energy_cm']<=1e-9 for r in result['summary'])),
            histogram_photons=result['photon_yields'].sum(axis=1).tolist())
        records.append(record);print(json.dumps(record),flush=True)
    for path,digest in digests.items():
        if sha(Path(path))!=digest:raise ValueError('Completed source changed during analysis')
    atomic(a.output/'report.json',dict(host=socket.gethostname(),reference_identity=identity,
        complete_sources=len(acquired),closed_sources_both_models=len(candidates),
        source_energy_range_cm=[float(min(e[list(acquired)])),float(max(e[list(acquired)]))] if acquired else [],
        preparations=records,source_sha256=digests,preparation_sha256=sha(a.model/'preparation.npz'),
        elapsed_s=time.time()-started,physical_field_changed=False,new_moments_acquired=0,
        scope='Corrected full saved reference; complete columns only; remaining unknown sources explicit; numerical coverage distinct from experimental accuracy'))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
