"""Hybrid statistical/explicit cascade and held-out window extrapolation.

All calculations reuse one immutable acquired graph. No rates, occupation
energies or molecular frequencies are fitted. Extrapolation of discrepancy
indicators is qualified on higher windows withheld from the fit.
"""
from pathlib import Path
import argparse,json,platform,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def residence(W,energies,population,layers=None):
    W=W.tocsc();gamma=np.asarray(W.sum(0)).ravel();visit=np.array(population,float,copy=True)
    if visit.ndim==1:visit=visit[:,None]
    tau=np.zeros_like(visit)
    if layers is not None:
        for layer in np.unique(layers)[::-1]:
            ix=np.flatnonzero(layers==layer);active=ix[gamma[ix]>0]
            if not len(active):continue
            matrix=np.diag(gamma[active])-W[active,:][:,active].toarray()
            if not np.any(visit[active]):continue
            tau[active]=np.linalg.solve(matrix,visit[active])
            for i in active:
                lo,hi=W.indptr[i:i+2];targets=W.indices[lo:hi]
                selected=(layers[targets]<layer)|(gamma[targets]==0)
                visit[targets[selected]]+=W.data[lo:hi][selected,None]*tau[i]
    for i in ([] if layers is not None else np.argsort(energies,kind='stable')[::-1]):
        if gamma[i]>0 and np.any(visit[i]):
            tau[i]=visit[i]/gamma[i]
            lo,hi=W.indptr[i:i+2]
            visit[W.indices[lo:hi]]+=W.data[lo:hi,None]*tau[i]
    terminal=visit*(gamma==0)[:,None]
    if np.max(abs(terminal.sum(0)-population.sum(axis=0)))>1e-8:raise ArithmeticError('probability conservation failed')
    return tau,terminal


def lumped_graph(W,e,cutoff,width,sectors=None):
    lower=np.flatnonzero(e<cutoff);lower=lower[np.argsort(e[lower],kind='stable')]
    above=np.flatnonzero(e>=cutoff);labels=np.empty(len(e),int);labels[lower]=np.arange(len(lower))
    if len(above):
        bins=np.floor((e[above]-cutoff)/width).astype(int)
        if sectors is None:labels[above]=len(lower)+np.searchsorted(np.unique(bins),bins)
        else:
            values=np.asarray(sectors)
            if values.ndim==1:values=values[:,None]
            _,inverse=np.unique(np.column_stack((bins,values[above])),axis=0,return_inverse=True)
            labels[above]=len(lower)+inverse
    counts=np.bincount(labels);energy=np.bincount(labels,weights=e)/counts
    C=W.tocoo();gu,gl=labels[C.col],labels[C.row];outside=gu!=gl
    grouped=coo_matrix((C.data[outside]/counts[gu[outside]],(gl[outside],gu[outside])),shape=(len(counts),)*2).tocsc()
    if sectors is not None:
        node_layer=np.empty(len(e),int);node_layer[lower]=np.arange(len(lower))
        node_layer[above]=len(lower)+np.floor((e[above]-cutoff)/width).astype(int)
        layers=np.zeros(len(counts),int);layers[labels]=node_layer
        return grouped,energy,labels,counts,layers
    return grouped,energy,labels,counts


def harmonic_parity_sectors(states,field,tolerance=1e-6):
    """Hamiltonian parity quotient inferred from acquired tensor monomials."""
    basis={}
    for name in ('cubic_cm','semidiagonal_quartic_cm','metric_first_cm','metric_second_cm'):
        if name not in field:continue
        tensor=field[name]
        for indices in np.argwhere(abs(tensor)>tolerance):
            code=0
            for i in indices:code^=1<<int(i)
            while code:
                bit=code.bit_length()-1
                if bit not in basis:basis[bit]=code;break
                code^=basis[bit]
    labels=[]
    for state in states:
        code=sum((int(n)%2)<<i for i,n in enumerate(state))
        for bit in sorted(basis,reverse=True):
            if code&(1<<bit):code^=basis[bit]
        labels.append(code)
    return np.asarray(labels,int),dict(tensor_zero_tolerance_cm=tolerance,hamiltonian_parity_rank=len(basis),sectors=len(set(labels)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=['M+E','M'],default='M+E');p.add_argument('--compute-host',required=True)
    p.add_argument('--preparations-cm',type=float,nargs='+',default=[8000.,10000.,12000.,14000.,16000.])
    p.add_argument('--cutoffs-cm',type=float,nargs='+',default=[0.,4000.,6000.,8000.,10000.,12000.,14000.,17000.])
    p.add_argument('--grain-width-cm',type=float,default=25.)
    p.add_argument('--sectors',choices=['energy','symmetry','symmetry_CH_total'],default='energy')
    p.add_argument('--field',type=Path)
    p.add_argument('--parity-tolerance-cm',type=float,default=1e-6);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    a.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    with np.load(a.graph) as z:e=z['energies_cm'];pairs=z['pairs'];R=z['rates_s_inverse'][0 if a.model=='M+E' else 1];states=z['states']
    sectors=None;sector_metadata={}
    if a.sectors!='energy':
        if a.field is None:raise ValueError('--field required for sector conditioning')
        with np.load(a.field) as field:
            symmetry,sector_metadata=harmonic_parity_sectors(states,field,a.parity_tolerance_cm)
            sectors=symmetry[:,None]
            if a.sectors=='symmetry_CH_total':
                selected=field['frequencies_cm']>2800.
                sectors=np.column_stack((symmetry,states[:,selected].sum(1)))
                sector_metadata['CH_modes_zero_based']=np.flatnonzero(selected).tolist()
                sector_metadata['occupation_scope']='Harmonic parent occupations condition the statistical average; they are not conserved by the full anharmonic Hamiltonian.'
    positive=R>0;up,lo=pairs[positive].T;R=R[positive];gap=e[up]-e[lo]
    if np.any(gap<=0):raise ValueError('strict downward graph required')
    W=coo_matrix((R,(lo,up)),shape=(len(e),)*2).tocsc()
    preps=np.array(a.preparations_cm);population=np.array([abs(e-E)<100 for E in preps],float).T
    if np.any(population.sum(0)==0):raise ValueError('empty preparation')
    counts=population.sum(0);population/=counts
    tau,terminal=residence(W,e,population)
    energy_reward=np.bincount(up,weights=R*gap,minlength=len(e))
    if np.max(abs(e@population-e@terminal-energy_reward@tau))>1e-6:raise ArithmeticError('explicit energy conservation failed')
    spacing=.5;grid=np.arange(0.,e.max()+2,spacing)+spacing/2
    B=coo_matrix((R,(np.floor(gap/spacing).astype(int),up)),shape=(len(grid),len(e))).tocsc()
    smooth=lambda y:gaussian_filter1d(y,10/np.sqrt(8*np.log(2))/spacing,axis=0)/spacing
    exact=smooth(B@tau);ch=(grid>=2800)&(grid<=3400);broad=(grid>=2400)&(grid<=3400)
    arrays=dict(grid_cm=grid,preparations_cm=preps,exact_photon_density=exact)
    rows=[]
    for cutoff in a.cutoffs_cm:
        grouped=lumped_graph(W,e,cutoff,a.grain_width_cm,sectors)
        G,ge,labels,N=grouped[:4];layers=grouped[4] if sectors is not None else None
        initial=np.zeros((len(ge),len(preps)));np.add.at(initial,labels,population)
        gt,term=residence(G,ge,initial,layers);node_tau=gt[labels]/N[labels,None]
        predicted=smooth(B@node_tau);arrays[f'cutoff_{cutoff:g}_density']=predicted
        high=(e>=cutoff)[:,None]
        exact_high=smooth(B@(tau*high));approx_high=smooth(B@(node_tau*high))
        low=e<cutoff
        entry_exact=(population+W@(tau*high))[low]
        entry_predicted=(population+W@(node_tau*high))[low]
        for k,E in enumerate(preps):
            x,y=exact[:,k],predicted[:,k]
            def relative_L1(mask):return float(abs(y[mask]-x[mask]).sum()/max(x[mask].sum(),1e-300))
            def shape_TV(mask):
                xx=x[mask];yy=y[mask]
                return float(.5*abs(xx/max(xx.sum(),1e-300)-yy/max(yy.sum(),1e-300)).sum())
            rows.append(dict(preparation_cm=float(E),initial_states=int(counts[k]),cutoff_cm=cutoff,
                classes=len(ge),full_profile_relative_L1=relative_L1(np.ones(len(x),bool)),
                CH_2800_3400_relative_L1=relative_L1(ch),XH_2400_3400_relative_L1=relative_L1(broad),
                CH_shape_TV=shape_TV(ch),XH_shape_TV=shape_TV(broad),
                XH_photon_yield_relative_error=float(y[broad].sum()/max(x[broad].sum(),1e-300)-1),
                exact_mean_terminal_arrival_s=float(tau[:,k].sum()),hybrid_mean_terminal_arrival_s=float(gt[:,k].sum()),
                boundary_TV=float(.5*abs(entry_exact[:,k]-entry_predicted[:,k]).sum()),
                boundary_exact_probability=float(entry_exact[:,k].sum()),boundary_hybrid_probability=float(entry_predicted[:,k].sum()),
                high_segment_profile_relative_L1=float(abs(exact_high[:,k]-approx_high[:,k]).sum()/max(exact_high[:,k].sum(),1e-300)) if E>cutoff+100 else None,
                physical_energy_balance_difference_cm=float(e@population[:,k]-ge@term[:,k]-energy_reward@node_tau[:,k])))
        (a.output/'progress.json').write_text(json.dumps(dict(cutoff_cm=cutoff,seconds=time.perf_counter()-start)))
        print('completed cutoff',cutoff,'classes',len(ge),'seconds',time.perf_counter()-start,flush=True)
    fits=[]
    for cutoff in a.cutoffs_cm:
        selected=[r for r in rows if r['cutoff_cm']==cutoff and r['preparation_cm']>cutoff+100]
        training=[r for r in selected if r['preparation_cm']<=12000];held=[r for r in selected if r['preparation_cm']>12000]
        if len(training)<3 or len(held)<2:continue
        for metric in ('XH_shape_TV','full_profile_relative_L1','boundary_TV'):
            for form,transform in (('linear_energy',lambda x:x),('inverse_energy',lambda x:1/x)):
                E=np.array([r['preparation_cm'] for r in training]);y=np.array([r[metric] for r in training])
                coef=np.polyfit(transform(E),y,1);prediction=lambda E:float(np.polyval(coef,transform(float(E))))
                errors=[abs(prediction(r['preparation_cm'])-r[metric]) for r in held]
                fits.append(dict(cutoff_cm=cutoff,metric=metric,form=form,training_cm=E.tolist(),
                    held_out=[dict(energy_cm=r['preparation_cm'],predicted=prediction(r['preparation_cm']),actual=r[metric]) for r in held],
                    maximum_held_out_absolute_error=max(errors),passes_one_percentage_point_check=bool(max(errors)<=.01),
                    conditional_extrapolations={str(E):prediction(E) for E in (18000.,20000.)}))
    np.savez_compressed(a.output/'spectra.npz',**arrays)
    report=dict(host=platform.node(),seconds=time.perf_counter()-start,states=len(e),model=a.model,grain_width_cm=a.grain_width_cm,
        sectors=a.sectors,sector_metadata=sector_metadata,comparisons=rows,extrapolation_tests=fits,new_rate_acquisitions=0,new_electronic_jobs=0,
        scope='One fixed finite acquired graph; uniform high-energy redistribution, exact low-energy states. Extrapolations are discrepancy-model predictions, not high-energy cascade calculations. Profile-only sweep; t90 qualification remains separate.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
