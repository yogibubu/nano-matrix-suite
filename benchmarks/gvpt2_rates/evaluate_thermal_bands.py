"""Thermal band spectra from one fitted field and shared GVPT2 states.

Enumerates low-energy thermal endpoints, translates band-carrier and Fermi
partner products, and evaluates three moment prescriptions on identical
polyads. The thermal cutoff and partner window are explicit controls.
"""
from pathlib import Path
from dataclasses import asdict
import argparse, hashlib, json, sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from infer_scaled_transitions import ScaledTransitionEvaluation
from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2,SonicGVPT2Result
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,electric_dipole_rates
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,IR_TRANSITION_FACTOR
from matrix_trinity.targeted_polyads import _encode,_decode


def thermal_products(frequencies, cutoff):
    n=len(frequencies);order=np.argsort(frequencies);state=np.zeros(n,int);answer=[]
    def visit(k, energy):
        if k==n or energy+frequencies[order[k]]>cutoff:
            answer.append(tuple(state));return
        mode=order[k]
        for count in range(int((cutoff-energy)//frequencies[mode])+1):
            state[mode]=count;visit(k+1,energy+count*frequencies[mode])
        state[mode]=0
    visit(0,0.)
    return answer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit-directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--lower-cutoff-cm',type=float,required=True)
    p.add_argument('--temperatures',type=float,nargs='+',default=[50.,75.,100.])
    p.add_argument('--carrier-range-cm',type=float,nargs=2,default=[2700.,3400.])
    p.add_argument('--partner-window-cm',type=float,default=300.)
    p.add_argument('--maximum-states',type=int,default=5000)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True);started=perf_counter()
    if a.lower_cutoff_cm<=0 or any(t<=0 or not np.isfinite(t) for t in a.temperatures):raise ValueError('positive finite thermal controls required')
    ev=ScaledTransitionEvaluation(a.fit_directory,out/'context');_,field,prop,modal,_,_=ev.context(ev.theta)
    w=modal[0];n=len(w);zero=(0,)*n;units=np.eye(n,dtype=int);carrier=np.flatnonzero((w>=a.carrier_range_cm[0])&(w<=a.carrier_range_cm[1]))
    if not len(carrier):raise ValueError('no band carriers')
    lower=thermal_products(w,a.lower_cutoff_cm);partners=[]
    for i in range(n):
        for j in range(i,n):
            if i not in carrier and j not in carrier and min(abs(w[i]+w[j]-w[carrier]))<=a.partner_window_cm:
                partners.append(units[i]+units[j])
    band=[units[i] for i in carrier]+partners
    states={zero,*map(tuple,units),*lower}
    translated={s:{tuple(np.asarray(s)+v) for v in band} for s in lower}
    states.update(set().union(*translated.values()));states=tuple(sorted(states,key=lambda s:(sum(s),s)))
    if len(states)>a.maximum_states:raise ValueError(f'{len(states)} states exceed declared resource bound')
    identity=hashlib.sha256(json.dumps(dict(cutoff=a.lower_cutoff_cm,window=a.partner_window_cm,theta=ev.theta.tolist(),states=states,source=hashlib.sha256(Path(ev.request['source_field']).read_bytes()).hexdigest()),sort_keys=True,default=_encode).encode()).hexdigest()
    checkpoint=out/'polyads.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text(),object_hook=_decode)
        if saved['identity']!=identity:raise ValueError('cached thermal support differs')
        saved=saved['result'];saved['states']=tuple(map(tuple,saved['states']))
        for k in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):saved[k]=np.asarray(saved[k])
        for k in ('blocks','resonances'):saved[k]=tuple(saved[k])
        result=SonicGVPT2Result(**saved)
    else:
        print('Solving',len(states),'products;',len(lower),'thermal endpoints;',len(partners),'Fermi partner products',flush=True)
        result=solve_sonic_gvpt2(field,candidate_states=states,max_states=a.maximum_states,max_quanta=max(map(sum,states)),max_mode_quanta=max(map(max,states)),resonance_policy='gdv',_workspace={'modalized':modal})
        checkpoint.write_text(json.dumps(dict(identity=identity,result=asdict(result)),default=_encode)+'\n')
    lookup={s:i for i,s in enumerate(result.states)};lower_indices=np.array([lookup[s] for s in lower]);pairs=[]
    for s,b in zip(lower,lower_indices):
        upper={lookup[t] for t in translated[s]}
        for block in result.blocks:
            if upper.intersection(block['indices']):upper.update(block['indices'])
        pairs.extend((i,int(b)) for i in sorted(upper) if 2400<=result.energies_cm[i]-result.energies_cm[b]<=3600)
    pairs=np.asarray(pairs,int);print('Contracting',len(pairs),'transitions',flush=True)
    linear=SonicPropertyDerivatives(prop.first,np.zeros_like(prop.second),np.zeros_like(prop.third))
    combined=SonicPropertyDerivatives(*(np.concatenate((x,y),axis=0) for x,y in zip(
        (prop.first,prop.second,prop.third),(linear.first,linear.second,linear.third))))
    ws=SelectedTransitionWorkspace(result,field,combined,modalized=modal,cache_path=out/'combined_bare.npz')
    if (out/'full_bare.npz').exists() and (out/'linear_bare.npz').exists():
        orders=SelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=out/'full_bare.npz').moments(pairs)
        mechanical=SelectedTransitionWorkspace(result,field,linear,modalized=modal,cache_path=out/'linear_bare.npz').moments(pairs)
        # Compare the batched operator contraction against separately cached
        # components before reusing an earlier acquisition.
        probe=ws.moments(pairs[:5])
        if not (np.allclose(probe[:,:,:3],orders[:5],atol=1e-12,rtol=1e-10)
                and np.allclose(probe[:,:,3:],mechanical[:5],atol=1e-12,rtol=1e-10)):
            raise ValueError('batched property components differ from separate contractions')
    else:
        joint=ws.moments(pairs,progress=lambda v:print('combined',v,flush=True))
        orders,mechanical=joint[:,:,:3],joint[:,:,3:]
    harmonic=orders.copy();harmonic[:,1:]=0
    rates=[electric_dipole_rates(result.energies_cm,pairs,x) for x in (orders,harmonic,mechanical)]
    gaps=rates[0]['gaps_cm'];strengths=np.array([r['strengths_au'] for r in rates]);einstein=np.array([r['rates_s_inverse'] for r in rates])
    grid=np.arange(2800.,3350.01,.25);sigma=5/np.sqrt(8*np.log(2));broad=np.exp(-.5*((grid[None,:]-gaps[:,None])/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    energies=result.energies_cm-result.energies_cm[lookup[zero]];energy_lower=energies[lower_indices]
    if np.any(energy_lower<-1e-8):raise ValueError('nonphysical thermal endpoint energies')
    spectra=[];rows=[];absorption_lines=[]
    for t in a.temperatures:
        beta=1/(.6950348004861274*t);boltz=np.exp(-beta*energy_lower);partition=float(boltz.sum())
        probability=dict(zip(lower_indices,boltz/partition));weights=np.array([probability[b] for _,b in pairs])
        absorb=IR_TRANSITION_FACTOR*gaps*strengths*weights[None,:]*(-np.expm1(-beta*gaps))[None,:]
        spectrum=absorb@broad;spectra.append(spectrum);absorption_lines.append(absorb)
        harmonic_fraction=float(np.exp(-beta*(np.asarray(lower)@w)).sum()*np.prod(-np.expm1(-beta*w)))
        rows.append(dict(temperature_K=t,finite_endpoint_partition=partition,harmonic_partition_fraction=harmonic_fraction,
            thermal_integrals_km_mol=absorb.sum(axis=1).tolist(),
            harmonic_vs_full_relative_l1=float(abs(absorb[1]-absorb[0]).sum()/absorb[0].sum()),
            mechanical_vs_full_relative_l1=float(abs(absorb[2]-absorb[0]).sum()/absorb[0].sum())))
    np.savez_compressed(out/'thermal_spectra.npz',states=result.states,pairs=pairs,energies_cm=energies,lower_indices=lower_indices,moment_orders_au=orders,linear_moment_orders_au=mechanical,einstein_s_inverse=einstein,strengths_au=strengths,gaps_cm=gaps,temperatures_K=a.temperatures,grid_cm=grid,spectra=spectra,absorption_lines=absorption_lines)
    report=dict(identity=identity,modes=n,states=len(states),thermal_endpoints=len(lower),transitions=len(pairs),lower_cutoff_cm=a.lower_cutoff_cm,partner_window_cm=a.partner_window_cm,rows=rows,seconds=perf_counter()-started,
        models=['mechanical+electrical','harmonic moments in same polyads','mechanical with linear dipole'],
        scope='Canonical band spectrum on the declared finite thermal-endpoint domain; cutoff convergence is assessed independently. Harmonic partition fraction diagnoses endpoint coverage, not an anharmonic tail bound.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),a.fit_directory/'fit_summary.json',Path(ev.request['source_field']))})
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):main()
