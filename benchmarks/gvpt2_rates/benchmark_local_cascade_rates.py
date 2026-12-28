"""Reproject only modified roots and compare cascades on the acquired graph.

Raw native moments retain the original direct-exclusion topology. Local
envelopes act on bare perturbative orders before coherent root projection.
The original graph, cache and preparation remain untouched.
"""
from pathlib import Path
from dataclasses import replace
import argparse,copy,hashlib,json,platform,time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
from run_prepared_molecular_cascade import prepare
from native_selected_workspace import NativeSelectedTransitionWorkspace
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,electric_dipole_rates
from matrix_trinity.curvilinear_vpt2 import _resonance_kind
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions
from continued_operators import read_continuation,energies,envelope
from extrapolate_cascade_windows import residence


class DressedBare:
    def __init__(self,bare,states,continuation):self.bare=bare;self.states=states;self.continuation=continuation
    def __getitem__(self,key):
        i,j=key;lam=envelope(self.states[i],self.states[j],*self.continuation)
        return self.bare[key]*lam**np.arange(3)[:,None]


def continued_result(result,L,X,continuation):
    states=np.asarray(result.states);active=np.any(states>continuation[2],axis=1)
    newe=result.energies_cm.copy();deperturbed=result.deperturbed_cm.copy();blocks=[];changed=set(np.flatnonzero(active));overlaps=[]
    for block in result.blocks:
        ix=np.asarray(block['indices'],int)
        if not active[ix].any():blocks.append(block);continue
        updated=copy.deepcopy(block);H=np.array(block['hamiltonian_cm'],complex)
        H[np.diag_indices(len(ix))]=energies(states[ix],L,X,continuation)
        for i in range(len(ix)):
            for j in range(i):
                if H[i,j]==0:continue
                order=1 if _resonance_kind(tuple(states[ix[i]]),tuple(states[ix[j]]))=='1-2' else 2
                H[i,j]*=envelope(states[ix[i]],states[ix[j]],*continuation)**order;H[j,i]=H[i,j].conjugate()
        ev,U=np.linalg.eigh(H);old=np.asarray(block['eigenvectors'])[:,block['basis_to_root']]
        scores=abs(old.conj().T@U)**2;row,col=linear_sum_assignment(-scores);assigned=np.empty(len(ix),int);assigned[row]=col
        overlaps.extend(scores[row,col].tolist());newe[ix]=ev[assigned];deperturbed[ix]=H.diagonal().real
        updated.update(hamiltonian_cm=H,eigenvectors=U,eigenvalues_cm=ev,basis_to_root=assigned)
        blocks.append(updated);changed.update(ix.tolist())
    inblocks={int(i) for b in result.blocks for i in b['indices']}
    for i in np.flatnonzero(active):
        if i not in inblocks:newe[i]=deperturbed[i]=energies(states[i],L,X,continuation)
    return replace(result,energies_cm=newe,deperturbed_cm=deperturbed,blocks=tuple(blocks)),changed,min(overlaps,default=1.)


def profile_observables(e,pairs,rates,pop,grid):
    positive=rates>0;up,lo=pairs[positive].T;R=rates[positive];gap=e[up]-e[lo]
    if np.any(gap<=0):raise ValueError('strict downward graph required')
    W=coo_matrix((R,(lo,up)),shape=(len(e),)*2).tocsc();tau,terminal=residence(W,e,pop)
    B=coo_matrix((R,(np.floor(gap/.5).astype(int),up)),shape=(len(grid),len(e))).tocsc()
    spectra=gaussian_filter1d(B@tau,10/np.sqrt(8*np.log(2))/.5,axis=0)/.5
    error=np.max(abs(e@pop-e@terminal-np.bincount(up,weights=R*gap,minlength=len(e))@tau))
    return spectra,tau.sum(0),float(error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('directory','field','dipole','continuation','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=True)
    result,field,prop,modal,_=prepare(a.field,a.dipole,22000.,16,25000,a.directory)
    with np.load(a.continuation) as z:L=z['linear_cm'];X=z['quadratic_cm']
    continuation=read_continuation(a.continuation,L,X)
    new,changed,overlap=continued_result(result,L,X,continuation)
    if _direct_polyad_exclusions(result)!=_direct_polyad_exclusions(new):
        raise ValueError('direct exclusion topology changed; original bare moments cannot be reused')
    with np.load(a.directory/'resolved_graph.npz') as z:e=z['energies_cm'];states=z['states'];pairs=z['pairs'];rates=z['rates_s_inverse']
    lookup={tuple(s):i for i,s in enumerate(result.states)};mapping=np.array([lookup[tuple(s)] for s in states]);changed_graph=np.flatnonzero(np.isin(mapping,list(changed)))
    if len(changed_graph)>256:raise RuntimeError('circumscribed reprojection exceeds 256-root budget')
    select=np.any(np.isin(pairs,changed_graph),axis=1);positions=np.flatnonzero(select);selected=mapping[pairs[select]]
    inputs=(a.field,a.dipole,a.directory/'resolved_graph.npz',a.directory/'polyads.json',a.continuation,Path(__file__),Path(__file__).with_name('continued_operators.py'),Path(__file__).with_name('local_occupation_continuation.py'))
    identity={}
    for f in inputs:
        with f.open('rb') as handle:identity[str(f)]=hashlib.file_digest(handle,'sha256').hexdigest()
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    atomic=a.output/f'reprojected_rates_{digest}.npz'
    if atomic.exists():
        with np.load(atomic) as z:
            if json.loads(str(z['identity']))!=identity:raise ValueError('reprojected cache model changed')
            np.testing.assert_array_equal(z['positions'],positions);updated_rates=z['rates_s_inverse']
    elif len(selected):
        proxy=SelectedTransitionWorkspace(new,field,prop,modalized=modal)
        with NativeSelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=a.output/'original_bare_moments.npz',workers=a.workers) as workspace:
            workspace._column=proxy._column;orders=[]
            for offset in range(0,len(selected),4096):
                batch=selected[offset:offset+4096];workspace.moments(batch)
                original=workspace.bare
                try:
                    workspace.bare=DressedBare(original,np.asarray(result.states),continuation)
                    orders.append(workspace._contract_blocks(batch,proxy._column))
                finally:workspace.bare=original
                print('reprojected',min(offset+4096,len(selected)),len(selected),time.perf_counter()-start,flush=True)
            orders=np.concatenate(orders)
        updated_rates=np.array([electric_dipole_rates(new.energies_cm,selected,orders[:,:,i:i+3])['rates_s_inverse'] for i in (0,3)])
        np.savez_compressed(atomic,identity=json.dumps(identity),positions=positions,rates_s_inverse=updated_rates)
    else:updated_rates=np.zeros((2,0))
    newe=new.energies_cm[mapping];newpairs=pairs.copy();reverse=newe[newpairs[:,0]]<newe[newpairs[:,1]];newpairs[reverse]=newpairs[reverse,::-1]
    preps=np.array([12000.,14000.,16000.,18000.]);pop=(abs(e[:,None]-preps)<=100).astype(float);pop/=pop.sum(0)
    grid=np.arange(0.,max(e.max(),newe.max())+2,.5)+.25;ch=(grid>=2800)&(grid<=3400);rows=[];arrays=dict(grid_cm=grid,preparations_cm=preps)
    for model_index,model in enumerate(('M+E','M')):
        original,mean,err=profile_observables(e,pairs,rates[model_index],pop,grid)
        modified=rates[model_index].copy();modified[positions]=updated_rates[model_index]
        predicted,newmean,newerr=profile_observables(newe,newpairs,modified,pop,grid)
        arrays[model+'_original']=original;arrays[model+'_continued']=predicted
        for k,E in enumerate(preps):
            x=original[ch,k];y=predicted[ch,k]
            rows.append(dict(model=model,preparation_cm=E,CH_profile_relative_L1=float(abs(x-y).sum()/x.sum()),
                CH_shape_TV=float(.5*abs(x/x.sum()-y/y.sum()).sum()),original_mean_arrival_s=float(mean[k]),continued_mean_arrival_s=float(newmean[k]),
                original_initial_energy_cm=float(e@pop[:,k]),continued_initial_energy_cm=float(newe@pop[:,k]),energy_balance_error_cm=max(err,newerr)))
    np.savez_compressed(a.output/'profiles.npz',**arrays)
    report=dict(host=platform.node(),seconds=time.perf_counter()-start,changed_graph_roots=len(changed_graph),reprojected_pairs=len(positions),
        maximum_assigned_energy_change_cm=float(np.max(abs(newe-e))),minimum_root_transport_overlap=overlap,direct_exclusion_topology_unchanged=True,comparisons=rows,source_sha256=identity,
        scope='Same finite graph, parent support and original prepared state populations. New root columns transported by overlap. Perturbative orders dressed before coherent projection. Not a state-support or UV convergence certificate.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
