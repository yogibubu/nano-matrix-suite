"""Matched explicit / microcanonical energy-grained cooling benchmarks.

Every downward source column is acquired, including dark states, on the
declared finite support. Uniform intragrain redistribution is the statistical
model being tested; the explicit graph has no such redistribution. The
statistical benchmark uses exact grain averages so sampling noise is separate.
"""
from pathlib import Path
import argparse,hashlib,json,platform,sys,time
from contextlib import nullcontext
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix,tril
from scipy.sparse.linalg import spsolve_triangular
from scipy.integrate import solve_ivp,BDF
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from run_prepared_molecular_cascade import prepare,atomic_json
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,electric_dipole_rates


class DownwardBDF(BDF):
    """BDF with exact triangular solves for an energy-ordered downward graph.

    I-cJ is already upper triangular with positive diagonal. General sparse
    LU would destroy this useful ordering and introduce unnecessary work.
    The time integrator, error controls and event interpolation are unchanged.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if tril(self.J,k=-1).nnz:raise ValueError('downward BDF requires an energy-ordered triangular generator')
        def factor(A):
            self.nlu+=1
            return A.tocsr()
        self.lu=factor
        self.solve_lu=lambda A,b:spsolve_triangular(A,b,lower=False)


def integrated(energies,up,low,rates,initial):
    positive=rates>0
    up,low,rates=up[positive],low[positive],rates[positive]
    gamma=np.bincount(up,weights=rates,minlength=len(energies))
    visit=initial.copy();residence=np.zeros_like(initial)
    order=np.argsort(up,kind='stable');bounds=np.searchsorted(up[order],np.arange(len(energies)+1))
    for i in np.argsort(energies)[::-1]:
        if gamma[i]>0:
            residence[i]=visit[i]/gamma[i]
            selected=order[bounds[i]:bounds[i+1]]
            np.add.at(visit,low[selected],rates[selected]*residence[i])
    terminal=np.where(gamma==0,visit,0.)
    if abs(terminal.sum()-1)>1e-8:raise ArithmeticError('cascade probability conservation failed')
    G=coo_matrix((np.r_[rates,-gamma],(np.r_[low,np.arange(len(gamma))],np.r_[up,np.arange(len(gamma))])),shape=(len(gamma),)*2).tocsc()
    G.eliminate_zeros()
    energy_order=np.argsort(energies,kind='stable')
    G=G[energy_order,:][:,energy_order].tocsc()
    sorted_energies=energies[energy_order]
    target=float(terminal@energies+.1*(initial@energies-terminal@energies))
    def event(t,p):return float(sorted_energies@p-target)
    event.terminal=True;event.direction=-1
    horizon=max(1.,10*residence.sum())
    trace=solve_ivp(lambda t,p:G@p,(0.,horizon),initial[energy_order],method=DownwardBDF,jac=G,events=event,rtol=1e-9,atol=1e-12)
    if not trace.success:raise ArithmeticError('cooling master equation failed')
    t90=float(trace.t_events[0][0]) if len(trace.t_events[0]) else None
    return residence,dict(mean_terminal_arrival_s=float(residence.sum()),cooling_time_90_s=t90,
        initial_energy_cm=float(initial@energies),terminal_energy_cm=float(terminal@energies),
        known_terminal_probability=float(terminal.sum()),ode_probability_error=float(abs(trace.y.sum(axis=0)-1).max()))


def fused_moments(workspace,pairs):
    """Acquire each distinct bare support product once, then project all roots.

    Exact nonzero supports define equivalence. This changes scheduling only;
    it never discards a bare state, mixing coefficient or transition endpoint.
    """
    supports={int(i):tuple(map(int,workspace._column(i)[0])) for i in np.unique(pairs)}
    representatives={}
    for a,b in pairs:
        representatives.setdefault((supports[int(a)],supports[int(b)]),(int(a),int(b)))
    workspace.moments(np.asarray(list(representatives.values()),int).reshape(-1,2))
    return workspace._contract_blocks(pairs,workspace._column)


def acquire_batched(workspace,gv,e,out,identity,batch_size,started,elapsed_before,sources=None):
    columns=out/'columns';order=np.argsort(e) if sources is None else np.asarray(sources)[np.argsort(e[sources])];required=set(map(int,order));done={int(p.stem.split('_')[1]) for p in columns.glob('source_*.npz')}
    for source in done:
        with np.load(columns/f'source_{source:06d}.npz') as z:
            if str(z['identity'])!=identity:raise ValueError('column checkpoint identity changed')
    membership={int(i):tuple(map(int,b['indices'])) for b in gv.blocks for i in b['indices']}
    while len(done&required)<len(order):
        source=next(int(i) for i in order if int(i) not in done)
        group=membership.get(source,())
        batch=[int(i) for i in order if int(i) not in done and (int(i) in group if group else int(i) not in membership)][:batch_size]
        parts=[np.column_stack((np.full(np.count_nonzero(e<e[i]),i,int),np.flatnonzero(e<e[i]))) for i in batch]
        pairs=np.concatenate(parts)
        if len(pairs):
            orders=fused_moments(workspace,pairs)
            R=np.asarray([electric_dipole_rates(e,pairs,v)['rates_s_inverse'] for v in (orders[:,:,:3],orders[:,:,3:])])
        else:R=np.zeros((2,0))
        offset=0
        for i,part in zip(batch,parts):
            path=columns/f'source_{i:06d}.npz';temp=path.with_suffix('.pending.npz')
            np.savez_compressed(temp,identity=identity,source=i,lower=part[:,1],rates=R[:,offset:offset+len(part)])
            temp.replace(path);offset+=len(part);done.add(i)
        atomic_json(out/'progress.json',dict(phase='complete-column acquisition',states=len(e),complete_columns=len(done&required),
            total_columns=len(order),seconds=elapsed_before+time.perf_counter()-started,backend='native',
            continuation_seconds=time.perf_counter()-started,source_batch_size=batch_size))
        print('completed batch',len(done&required),'/',len(order),'continuation seconds',time.perf_counter()-started,flush=True)


def compare(e,pairs,rates,initial,widths,out):
    up,lo=pairs.T;gap=e[up]-e[lo];edges=np.arange(0.,max(e.max()+2,4002.),.5)
    records=[];arrays={}
    for model,R in zip(('M+E','M'),rates):
        residence,explicit=integrated(e,up,lo,R,initial)
        photons=R*residence[up]
        density=gaussian_filter1d(np.histogram(gap,edges,weights=photons)[0],10/np.sqrt(8*np.log(2))/.5)/.5
        explicit.update(photons=float(photons.sum()),emitted_energy_cm=float(photons@gap))
        if abs(explicit['initial_energy_cm']-explicit['terminal_energy_cm']-explicit['emitted_energy_cm'])>1e-6:
            raise ArithmeticError('explicit energy conservation failed')
        arrays[model+'_explicit_photon_density']=density
        for width in widths:
            labels=np.floor(e/width).astype(int);occupied=np.unique(labels)
            grain=np.searchsorted(occupied,labels);ng=len(occupied);count=np.bincount(grain,minlength=ng)
            energy=np.bincount(grain,weights=e,minlength=ng)/count
            population=np.bincount(grain,weights=initial,minlength=ng)
            gu,gl=grain[up],grain[lo];outside=gu!=gl
            key=gu[outside]*ng+gl[outside];codes,inverse=np.unique(key,return_inverse=True)
            W=np.bincount(inverse,weights=R[outside]/count[gu[outside]],minlength=len(codes))
            su,sl=codes//ng,codes%ng
            gr,stat=integrated(energy,su,sl,W,population)
            # Includes all physical line rewards, including intragrain lines.
            yield_stat=R*gr[gu]/count[gu]
            sd=gaussian_filter1d(np.histogram(gap,edges,weights=yield_stat)[0],10/np.sqrt(8*np.log(2))/.5)/.5
            stat.update(photons=float(yield_stat.sum()),emitted_energy_cm=float(yield_stat@gap),
                physical_energy_balance_difference_cm=float(population@energy-stat['terminal_energy_cm']-yield_stat@gap))
            denom=max(density.sum(),1e-300);ch=(edges[:-1]>=2800)&(edges[:-1]<=3400)
            record=dict(model=model,grain_width_cm=width,grains=ng,explicit=explicit,statistical=stat,
                photon_profile_relative_L1=float(abs(sd-density).sum()/denom),
                CH_profile_relative_L1=float(abs(sd[ch]-density[ch]).sum()/max(density[ch].sum(),1e-300)),
                statistical_assumption='uniform instantaneous redistribution among assigned states in each grain')
            arrays[f'{model}_grain_{width:g}_photon_density']=sd;records.append(record)
    np.savez_compressed(out/'spectra.npz',grid_cm=(edges[:-1]+edges[1:])/2,**arrays)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('field','dipole','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--energy-window-cm',type=float,nargs=2,required=True)
    p.add_argument('--additional-energy-window-cm',type=float,nargs=2,action='append',default=[])
    p.add_argument('--harmonic-cutoff-cm',type=float,required=True);p.add_argument('--quanta',type=int,required=True)
    p.add_argument('--grain-widths-cm',type=float,nargs='+',default=[100.,50.,25.])
    p.add_argument('--workers',type=int,default=2);p.add_argument('--maximum-states',type=int,default=2500)
    p.add_argument('--backend',choices=['reduced','native'],default='reduced')
    p.add_argument('--qualify-native-only',action='store_true')
    p.add_argument('--source-batch-size',type=int,default=1)
    p.add_argument('--analysis-only',action='store_true')
    p.add_argument('--reachable-only',action='store_true',help='Acquire only assigned roots at or below the highest prepared energy; full polyad supports remain in moment contraction.')
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    if any(v<=0 for v in a.grain_widths_cm) or not 0<=a.energy_window_cm[0]<a.energy_window_cm[1]:raise ValueError('positive grains and an increasing preparation interval required')
    out=a.output;out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    progress_path=out/'progress.json'
    previous=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    elapsed_before=float(previous.get('seconds',0.)) if previous.get('phase')=='complete-column acquisition' else 0.
    request={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    identity=hashlib.sha256(a.field.read_bytes()+a.dipole.read_bytes()+json.dumps({k:v for k,v in request.items() if k not in ('workers','compute_host','backend','qualify_native_only','source_batch_size','analysis_only') and (k!='reachable_only' or v)},sort_keys=True).encode()).hexdigest()
    saved=out/'request.json'
    if saved.exists() and json.loads(saved.read_text())['identity']!=identity:raise ValueError('resumed benchmark inputs changed')
    atomic_json(saved,dict(identity=identity,request=request,host=platform.node()))
    gv,field,prop,modal,_=prepare(a.field,a.dipole,a.harmonic_cutoff_cm,a.quanta,a.maximum_states,out)
    e=np.asarray(gv.energies_cm);n=len(e)
    if np.any(e< -1e-8):raise ValueError('negative excitation energy in retained domain')
    initial=((e>=a.energy_window_cm[0])&(e<a.energy_window_cm[1])).astype(float)
    if not initial.any():raise ValueError('empty microcanonical preparation')
    initial/=initial.sum();columns=out/'columns';columns.mkdir(exist_ok=True)
    sources=np.arange(n)
    if a.reachable_only:
        ceiling=max(float(np.max(e[(e>=lo)&(e<hi)])) for lo,hi in [a.energy_window_cm]+a.additional_energy_window_cm)
        sources=np.flatnonzero(e<=ceiling)
    required=set(map(int,sources))
    if a.analysis_only:
        if {int(p.stem.split('_')[1]) for p in columns.glob('source_*.npz')}!=required:raise ValueError('analysis requires all completed columns')
        workspace=nullcontext()
    elif a.backend=='native':
        from native_selected_workspace import NativeSelectedTransitionWorkspace
        workspace=NativeSelectedTransitionWorkspace(gv,field,prop,modalized=modal,workers=a.workers,
            cache_path=out/'native_joint_moments.npz',legacy_cache_path=out/'joint_moments.npz')
    else:
        workspace=SelectedTransitionWorkspace(gv,field,prop,modalized=modal,workers=a.workers,
            start_method='spawn',cache_path=out/'joint_moments.npz')
    with workspace:
        if a.qualify_native_only:
            if a.backend!='native':raise ValueError('qualification requires native backend')
            print(json.dumps(workspace.validation,indent=2),flush=True)
            return
        if not a.analysis_only and a.backend=='native' and a.source_batch_size>1:
            acquire_batched(workspace,gv,e,out,identity,a.source_batch_size,start,elapsed_before,sources)
        for source in ([] if a.analysis_only or a.backend=='native' and a.source_batch_size>1 else sources[np.argsort(e[sources])]):
            path=columns/f'source_{source:06d}.npz'
            if path.exists():
                with np.load(path) as z:
                    if str(z['identity'])!=identity:raise ValueError('column checkpoint identity changed')
                continue
            low=np.flatnonzero(e<e[source]);pairs=np.column_stack((np.full(len(low),source,int),low))
            if len(low):
                orders=workspace.moments(pairs)
                R=np.asarray([electric_dipole_rates(e,pairs,v)['rates_s_inverse'] for v in (orders[:,:,:3],orders[:,:,3:])])
            else:R=np.zeros((2,0))
            temp=path.with_suffix('.pending.npz');np.savez_compressed(temp,identity=identity,source=source,lower=low,rates=R);temp.replace(path)
            atomic_json(out/'progress.json',dict(phase='complete-column acquisition',states=n,
                complete_columns=len(list(columns.glob('source_*.npz'))),total_columns=n,seconds=elapsed_before+time.perf_counter()-start,
                backend=a.backend,continuation_seconds=time.perf_counter()-start))
    pairs=[];rates=[]
    for source in sources:
        with np.load(columns/f'source_{source:06d}.npz') as z:
            if str(z['identity'])!=identity:raise ValueError('column checkpoint identity changed')
            pairs.append(np.column_stack((np.full(len(z['lower']),source,int),z['lower'])));rates.append(z['rates'])
    pairs=np.concatenate(pairs);R=np.concatenate(rates,axis=1)
    full_support_states=n
    if a.reachable_only:
        mapping=np.full(n,-1,int);mapping[sources]=np.arange(len(sources))
        pairs=mapping[pairs]
        if np.any(pairs<0):raise ArithmeticError('downward support is not closed')
        e=e[sources];initial=initial[sources];states=np.asarray(gv.states)[sources];n=len(sources)
    else:states=np.asarray(gv.states)
    np.savez_compressed(out/'resolved_graph.npz',energies_cm=e,pairs=pairs,rates_s_inverse=R,initial_population=initial,states=states)
    comparisons=[]
    for lo,hi in [a.energy_window_cm]+a.additional_energy_window_cm:
        population=((e>=lo)&(e<hi)).astype(float)
        if not 0<=lo<hi or not population.any():raise ValueError('empty or malformed additional energy window')
        population/=population.sum()
        for record in compare(e,pairs,R,population,a.grain_widths_cm,out):
            record['preparation_window_cm']=[lo,hi];record['initially_populated_states']=int(np.count_nonzero(population))
            comparisons.append(record)
        (out/'spectra.npz').replace(out/f'spectra_{lo:g}_{hi:g}.npz')
    report=dict(identity=identity,host=platform.node(),states=n,full_polyad_support_states=full_support_states,reachable_only=a.reachable_only,complete_columns=n,
        initially_populated_states=int(np.count_nonzero(initial)),field_and_state_support_convergence_certified=False,
        preparation_window_cm=a.energy_window_cm,maximum_catalog_energy_cm=float(e.max()),
        seconds=elapsed_before+time.perf_counter()-start,continuation_seconds=time.perf_counter()-start,
        backend=a.backend,new_electronic_jobs=0,comparisons=comparisons,
        scope='Finite-support bridge benchmark. Explicit state graph versus exactly averaged microcanonical grains; neither IVR validity nor UV preparation is inferred. No harmonic-tail rates are substituted.')
    atomic_json(out/'report.json',report);atomic_json(out/'progress.json',dict(phase='complete',states=n,seconds=elapsed_before+time.perf_counter()-start))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
