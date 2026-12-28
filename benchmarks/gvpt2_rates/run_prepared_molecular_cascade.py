"""First-hit acquisition of a resolved molecular radiative cascade.

A fixed finite product support is diagonalized once per excitation ceiling.
All lower endpoints on that support are queried for each acquired source.
Unknown sources use coherent harmonic moments as an explicitly labelled tail
approximation, not a fitted anharmonic kernel. The probability certificate is
independent of those unknown rates. State-support convergence is separate.
"""
from pathlib import Path
from dataclasses import asdict
from itertools import combinations_with_replacement
import argparse,gc,hashlib,json,sys,time
import numpy as np
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
if (ROOT/'packages').exists():sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,SonicGVPT2Result,solve_sonic_gvpt2,_modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,electric_dipole_rates
from matrix_trinity.radiative_cascade import solve_downward_cascade
from matrix_trinity.targeted_polyads import _encode,_decode
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def atomic_json(path,value):
    temporary=path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value,default=_encode,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def prepare(field_path,dipole_path,cutoff,qmax,max_states,out):
    a,d=np.load(field_path),np.load(dipole_path)
    w,c,q=(a[k] for k in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm'))
    n=len(w);states={(0,)*n,*map(tuple,np.eye(n,dtype=int))}
    for degree in range(2,qmax+1):
        for indices in combinations_with_replacement(range(n),degree):
            if sum(w[i] for i in indices)<=cutoff:
                states.add(tuple(np.bincount(indices,minlength=n)))
                if len(states)>max_states:raise MemoryError('declared product support exceeds state budget')
    states=tuple(sorted(states,key=lambda s:(sum(s),s)))
    metric_scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/metric_scale),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage=str(a.get('quartic_coverage','semidiagonal')))
    modal=_modalize_sonic_field(field)
    full=SonicPropertyDerivatives(d['D1'],d['D2'],d['D3_repeated_model'])
    linear=SonicPropertyDerivatives(full.first,np.zeros_like(full.second),np.zeros_like(full.third))
    joint=SonicPropertyDerivatives(*(np.concatenate((x,y),axis=0) for x,y in zip(
        (full.first,full.second,full.third),(linear.first,linear.second,linear.third))))
    identity=hashlib.sha256(field_path.read_bytes()+dipole_path.read_bytes()+str((cutoff,qmax,states)).encode()).hexdigest()
    saved=out/'polyads.json'
    if saved.exists():
        raw=json.loads(saved.read_text(),object_hook=_decode)
        if raw['identity']!=identity:raise ValueError('saved support does not match calculation')
        raw=raw['result'];raw['states']=tuple(map(tuple,raw['states']))
        for k in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):raw[k]=np.asarray(raw[k])
        for k in ('blocks','resonances'):raw[k]=tuple(raw[k])
        result=SonicGVPT2Result(**raw)
    else:
        print('Assembling fixed GVPT2 support',len(states),'states; ceiling',qmax,flush=True)
        result=solve_sonic_gvpt2(field,candidate_states=states,max_quanta=qmax,max_mode_quanta=qmax,
            max_states=max_states,resonance_policy='gdv',_workspace={'modalized':modal})
        atomic_json(saved,dict(identity=identity,result=asdict(result)))
    gc.collect()
    return result,field,joint,modal,full


def columns_sparse(result):
    n=len(result.states);used=set();rows=[];cols=[];values=[]
    for block in result.blocks:
        ix=np.asarray(block['indices'],int);v=np.asarray(block['eigenvectors'])[:,block['basis_to_root']]
        ii,jj=np.nonzero(v)
        rows.extend(ix[ii]);cols.extend(ix[jj]);values.extend(v[ii,jj]);used.update(ix.tolist())
    for i in range(n):
        if i not in used:rows.append(i);cols.append(i);values.append(1.)
    return coo_matrix((values,(rows,cols)),shape=(n,n)).tocsc()


def harmonic_tail(result,first,columns):
    lookup={s:i for i,s in enumerate(result.states)};n=len(lookup)
    strengths={}
    for component in range(3):
        rows=[];cols=[];data=[]
        for a,state in enumerate(result.states):
            for k in np.flatnonzero(state):
                target=list(state);target[k]-=1;b=lookup.get(tuple(target))
                if b is None:continue
                value=first[component,k]*np.sqrt(state[k]/2.)
                if value!=0:
                    rows.extend([a,b]);cols.extend([b,a]);data.extend([value,value])
        bare=coo_matrix((data,(rows,cols)),shape=(n,n)).tocsc()
        mixed=(columns.conj().T@bare@columns).tocoo()
        for a,b,value in zip(mixed.row,mixed.col,mixed.data):
            if result.energies_cm[a]>result.energies_cm[b]:strengths[a,b]=strengths.get((a,b),0.)+float(abs(value)**2)
    pairs=np.asarray(sorted(strengths),int).reshape(-1,2)
    orders=np.zeros((len(pairs),3,3));orders[:,0,0]=np.sqrt([strengths[tuple(p)] for p in pairs])
    rates=electric_dipole_rates(result.energies_cm,pairs,orders)['rates_s_inverse']
    output={}
    for a in np.unique(pairs[:,0]):
        selected=pairs[:,0]==a;output[int(a)]=(pairs[selected,1],rates[selected])
    return output


def exact_prefix(energies,initial,acquired):
    visits=np.tile(initial,(2,1));frontier=np.zeros_like(visits)
    photons=np.zeros(2);energy=np.zeros(2);terminal=np.zeros_like(visits)
    for a in np.argsort(energies)[::-1]:
        if energies[a]<=1e-9:terminal[:,a]+=visits[:,a];continue
        if a not in acquired:frontier[:,a]=visits[:,a];continue
        low,rates=acquired[a]
        for model in range(2):
            total=float(rates[model].sum())
            if total>0:
                flow=visits[model,a]*rates[model]/total
                np.add.at(visits[model],low,flow)
                photons[model]+=float(flow.sum());energy[model]+=float(flow@(energies[a]-energies[low]))
            else:terminal[model,a]+=visits[model,a]
    # The implicit eligible graph contains every strictly lower-energy pair.
    # Its number of lower levels bounds remaining photons without unknown rates.
    max_steps=np.searchsorted(np.sort(energies),energies,side='left')
    photon_bound=2*(frontier@max_steps)/np.maximum(photons,1e-300)
    return dict(frontier=frontier,q=frontier.sum(axis=1),photon_bound=photon_bound,
        known_photons=photons,known_emitted_energy_cm=energy,terminal=terminal)


def evaluate(out,result,initial,acquired,tail,stage):
    energies=np.asarray(result.energies_cm);sources=set(tail)|set(acquired);edge={}
    for source in sorted(sources):
        if source in acquired:
            low,rates=acquired[source]
        else:
            low,value=tail[source];rates=np.tile(value,(2,1))
        for j,b in enumerate(low):
            if np.any(rates[:,j]>0):edge[source,int(b)]=rates[:,j]
    pairs=np.asarray(sorted(edge),int);rates=np.asarray([edge[tuple(p)] for p in pairs]).T
    answers=[solve_downward_cascade(energies,pairs,r,initial) for r in rates]
    grid=np.arange(0.,max(energies[initial>0].max(),3500.)+101.,1.)
    spectra=np.asarray([r.photon_spectrum(grid,fwhm_cm=10.) for r in answers])
    summary=[]
    for name,r in zip(['M+E','M'],answers):
        summary.append(dict(model=name,cooling_time_90_s=r.cooling_time_90_s,
            mean_terminal_arrival_s=r.mean_absorption_time_s,photons=float(r.integrated_photon_yields.sum()),
            emitted_energy_cm=float(r.integrated_photon_yields@r.photon_wavenumbers_cm),
            terminal_energy_cm=r.diagnostics['terminal_energy_cm'],diagnostics=r.diagnostics))
    path=out/f'cascade_{stage}.npz'
    np.savez_compressed(path,pairs=pairs,rates_s_inverse=rates,initial_population=initial,energies_cm=energies,
        grid_cm=grid,photon_spectra=spectra,photon_yields=[r.integrated_photon_yields for r in answers])
    return summary


def run(a,qmax):
    out=a.output/f'q{qmax}';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    result,field,joint,modal,full=prepare(a.field,a.dipole,a.harmonic_cutoff_cm,qmax,a.maximum_states,out)
    energies=np.asarray(result.energies_cm)
    if np.any(energies < -1e-8):raise ValueError('negative excitation energy in admitted support')
    columns=columns_sparse(result);w=modal[0];carrier=np.flatnonzero((w>=a.carrier_range_cm[0])&(w<=a.carrier_range_cm[1]))
    if not len(carrier):raise ValueError('empty preparation carrier interval')
    lookup={s:i for i,s in enumerate(result.states)};products=np.eye(len(w),dtype=int)
    carrier_rows=[lookup[tuple(products[k])] for k in carrier]
    # Incoherent excitation of the same harmonic carrier subspace for M/M+E.
    weights=np.sum(full.first[:,carrier]**2,axis=0)
    initial=np.asarray(abs(columns[carrier_rows,:]).power(2).T@weights).ravel();initial/=initial.sum()
    if a.microcanonical_window_cm is not None:
        lo,hi=a.microcanonical_window_cm
        if not 0<=lo<hi:raise ValueError('increasing nonnegative microcanonical window required')
        initial=((energies>=lo)&(energies<hi)).astype(float)
        if not initial.any():raise ValueError('empty microcanonical preparation')
        initial/=initial.sum()
    atomic_json(out/'preparation.json',dict(modes=len(w),states=len(energies),harmonic_cutoff_cm=a.harmonic_cutoff_cm,
        maximum_total_quanta=qmax,preparation='Incoherent harmonic carrier subspace, transported into common GVPT2 eigenstates; identical for M and M+E',
        carrier_modes_one_based=(carrier+1).tolist(),initial_mean_energy_cm=float(initial@energies),
        initially_populated_states=int(np.sum(initial>0)),reference_field_sha256=hashlib.sha256(a.field.read_bytes()).hexdigest(),
        reference_dipole_sha256=hashlib.sha256(a.dipole.read_bytes()).hexdigest()))
    if a.microcanonical_window_cm is not None:
        preparation=json.loads((out/'preparation.json').read_text())
        preparation.update(preparation='uniform assigned eigenstates in declared energy window; no IVR during explicit cascade',
            microcanonical_window_cm=a.microcanonical_window_cm)
        atomic_json(out/'preparation.json',preparation)
    np.savez_compressed(out/'reference.npz',energies_cm=energies,states=np.asarray(result.states),initial_population=initial)
    tail=harmonic_tail(result,full.first,columns);del columns;gc.collect()
    acquired={}
    for path in sorted(out.glob('source_*.npz')):
        v=np.load(path);source=int(v['source']);acquired[source]=(v['lower'],v['rates'])
    history=[]
    if (out/'progress.json').exists():
        history=json.loads((out/'progress.json').read_text()).get('history',[])
    elapsed_before=history[-1]['seconds'] if history else 0.
    with SelectedTransitionWorkspace(result,field,joint,modalized=modal,cache_path=out/'joint_bare.npz',
            workers=a.workers,start_method=a.start_method,source_chunk_size=32) as workspace:
        for step in range(a.maximum_sources+1):
            prefix=exact_prefix(energies,initial,acquired)
            state=dict(acquired_sources=len(acquired),known_pairs=sum(len(v[0]) for v in acquired.values()),
                unresolved_first_hit_probability=prefix['q'].tolist(),relative_photon_spectrum_error_bound=prefix['photon_bound'].tolist(),
                seconds=elapsed_before+time.perf_counter()-start)
            print('FIRST-HIT',qmax,json.dumps(state),flush=True)
            history.append(state);atomic_json(out/'progress.json',dict(current=state,history=history))
            if (max(prefix['q'])<=a.maximum_unresolved_probability and max(prefix['photon_bound'])<=a.maximum_spectral_bound):
                summary=evaluate(out,result,initial,acquired,tail,'converged')
                atomic_json(out/'report.json',dict(status='first-hit criterion reached on the declared finite support',
                    convergence=state,comparisons=summary,history=history,
                    tail_model='Coherent harmonic dipole in the same polyads; not the fitted effective-number kernel',
                    support_convergence='Compare separately with the next excitation ceiling',
                    waiting_times='Computed from the hybrid rate graph; first-hit alone does not certify a time error'))
                return
            remaining_budget = a.maximum_sources - len(acquired)
            if step == a.maximum_sources or remaining_budget <= 0:
                raise MemoryError('source-acquisition budget reached before convergence; resumable data retained')
            frontier=prefix['frontier'];priority=np.max(frontier,axis=0)
            # All selected sources are first hits under the same exact known
            # prefix. Batch their queries without consulting unknown rates.
            candidates=np.flatnonzero(priority>0)
            batch_size=min(a.workers,remaining_budget,len(candidates))
            selected=candidates[np.argsort(-priority[candidates],kind='stable')[:batch_size]]
            if not len(selected):raise ArithmeticError('no unresolved source to acquire')
            lower_sets=[np.flatnonzero(energies<energies[source]) for source in selected]
            if any(not len(low) for low in lower_sets):
                raise ArithmeticError('unresolved source has no lower endpoint')
            counts=[len(low) for low in lower_sets]
            pairs=np.concatenate([np.column_stack((np.full(len(low),source,int),low))
                                  for source,low in zip(selected,lower_sets)])
            print('ACQUIRE_BATCH',qmax,'sources',selected.tolist(),'lower endpoints',counts,flush=True)
            orders=workspace.moments(pairs,progress=lambda x:print('MOMENTS',qmax,'batch',x,flush=True))
            rates=np.asarray([electric_dipole_rates(energies,pairs,v)['rates_s_inverse']
                              for v in (orders[:,:,:3],orders[:,:,3:])])
            offset=0
            for source,low,count in zip(selected,lower_sets,counts):
                source_rates=rates[:,offset:offset+count];offset+=count
                temporary=out/f'source_{source:06d}.pending.npz'
                np.savez_compressed(temporary,source=source,lower=low,rates=source_rates)
                temporary.replace(out/f'source_{source:06d}.npz')
                acquired[int(source)]=low,source_rates



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',type=Path,required=True);p.add_argument('--dipole',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--start-method',choices=['spawn','fork','forkserver'],default=None)
    p.add_argument('--quanta',type=int,nargs='+',default=[2,3]);p.add_argument('--harmonic-cutoff-cm',type=float,default=3500.)
    p.add_argument('--carrier-range-cm',type=float,nargs=2,default=[2700.,3400.])
    p.add_argument('--microcanonical-window-cm',type=float,nargs=2)
    p.add_argument('--maximum-states',type=int,default=6000);p.add_argument('--maximum-sources',type=int,default=1024)
    p.add_argument('--maximum-unresolved-probability',type=float,default=.001)
    p.add_argument('--maximum-spectral-bound',type=float,default=.01)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output/'request.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    for q in a.quanta:run(a,q)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
