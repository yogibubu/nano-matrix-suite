"""Summarize a verified cascade and its nested one-percent prefix."""
import argparse
from pathlib import Path
import socket
import json
import numpy as np
from threadpoolctl import threadpool_limits
from replay_verified_cascade import propagate,profile
from compare_acquisition_orders import prefix_frontier
from requalify_cascade import atomic,save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--previous-comparison',type=Path)
    a=p.parse_args();assert socket.gethostname()==a.compute_host=='oracle.sns.it'
    run=a.directory/'cascade';verified=json.loads((run/'verification.json').read_text())
    assert verified['verified'] and not verified['incremental_replay']
    with np.load(a.directory/'model/preparation.npz') as z:
        e=z['energies_cm'];initial=z['initial_population'];edges=z['frequency_edges_cm']
    files=sorted(run.glob('source_*.npz'),key=lambda path:(path.stat().st_mtime_ns,path.name))
    acquired={};sources=[]
    for path in files:
        with np.load(path) as z:
            assert str(z['identity'])==verified['identity']
            source=int(z['source']);acquired[source]=(z['lower'],z['rates']);sources.append(source)
    n=len(e);offsets=[0];lower=[];rates=[]
    for source in range(n):
        lo,r=acquired.get(source,(np.empty(0,int),np.empty((2,0))))
        lower.extend(lo);rates.append(r);offsets.append(len(lower))
    offsets=np.array(offsets);lower=np.array(lower,int);rates=np.concatenate(rates,axis=1)
    descending=np.argsort(e)[::-1];source_order=np.array(sources);initial_energy=float(e@initial)
    def prefix(k):
        active=np.zeros(n,np.bool_);active[source_order[:k]]=True
        frontier,photons,ch=prefix_frontier(e,initial,descending,offsets,lower,rates,active)
        return max(frontier.sum(1))<.01 and max(frontier@e/initial_energy)<.01
    lo=0;hi=len(sources)
    assert prefix(hi)
    while lo<hi:
        middle=(lo+hi)//2
        if prefix(middle):hi=middle
        else:lo=middle+1
    count=lo
    first=propagate(e,initial,{s:acquired[s] for s in sources[:count]},edges)
    final=propagate(e,initial,acquired,edges)
    with np.load(run/'spectrum.npz') as z:grid=z['grid_cm']
    first_ch=profile(first['line_gaps_cm'],first['line_flow'],grid)
    final_ch=profile(final['line_gaps_cm'],final['line_flow'],grid)
    def tv_bound(result):
        return [s['unresolved_energy_cm']/(s['resolved_emitted_energy_cm']+s['unresolved_energy_cm'])
                for s in result['summary']]
    def relative_l1(x,y):return (np.sum(abs(y-x),axis=1)/np.maximum(np.sum(abs(x),axis=1),1e-300)).tolist()
    output=dict(verified=True,reference_identity=verified['identity'],models=['M+E','M'],
        one_percent_columns=count,final_columns=len(sources),one_percent_summary=first['summary'],
        final_summary=final['summary'],one_percent_energy_TV_bound=tv_bound(first),final_energy_TV_bound=tv_bound(final),
        nested_CH_profile_relative_L1=relative_l1(first_ch,final_ch),
        nested_photon_histogram_relative_L1=relative_l1(first['photon_yields'],final['photon_yields']),
        nested_energy_histogram_relative_L1=relative_l1(first['emitted_energy_histogram_cm'],final['emitted_energy_histogram_cm']),
        prefix_order='Completed source-file timestamps on this immutable corrected production run')
    mid=(edges[:-1]>=1e4/12)&(edges[1:]<=1e4/6)
    output['mid_IR_histogram_interval_cm']=[float(edges[:-1][mid][0]),float(edges[1:][mid][-1])]
    output['nested_mid_IR_photon_relative_L1']=relative_l1(first['photon_yields'][:,mid],final['photon_yields'][:,mid])
    output['mid_IR_energy_floor_photon_completion_bounds']=[]
    for result in (first,final):
        bound=result['frontier']@np.floor(e/(1e4/12))
        resolved=result['photon_yields'][:,mid].sum(1)
        output['mid_IR_energy_floor_photon_completion_bounds'].append((bound/np.maximum(resolved,1e-300)).tolist())
    if a.previous_comparison:
        with np.load(a.previous_comparison) as z:
            np.testing.assert_array_equal(edges,z['frequency_edges_cm']);np.testing.assert_allclose(grid,z['grid_cm'])
            output['correction_CH_profile_relative_L1']=relative_l1(z['new_CH_profile'],final_ch)
            output['correction_full_photon_relative_L1']=relative_l1(z['new_photon_histogram'],final['photon_yields'])
    atomic(a.directory/'observable_summary.json',output)
    save(a.directory/'observable_summary.npz',grid_cm=grid,frequency_edges_cm=edges,
         one_percent_CH_profile=first_ch,final_CH_profile=final_ch,
         one_percent_photon_histogram=first['photon_yields'],final_photon_histogram=final['photon_yields'],
         one_percent_energy_histogram=first['emitted_energy_histogram_cm'],final_energy_histogram=final['emitted_energy_histogram_cm'])
    save(a.directory/'completed_source_order.npz',sources=source_order,identity=verified['identity'])
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
