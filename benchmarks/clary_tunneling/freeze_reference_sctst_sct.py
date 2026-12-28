"""Common frozen-PES SCTST/SCT reference protocol for H2CO and H + CH4.

No new QM/PES observations, no propagator. Same compact C2 (hence C1)
spatial switch, native internal fields, frozen WL occupations and positive
spectral convolutions. Original-PES inputs are explicit, never called ZAFF.
"""
import argparse,csv,hashlib,json,pickle,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.integrate import simpson
from scipy.special import expit,logsumexp
from scipy.constants import h,k,atomic_mass
from qualify_pas_hch4 import ROOT,REPORT,MASSES,serial
from compute_hch4_comparison import uniform_probabilities,_grid
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_kinetics.rates import HC_OVER_KB_CM_K,C_CM_S
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from matrix_trinity.statistical_partition import matched_occupation_partition

DEST=ROOT/'docs/reports/reference_sctst_sct_20261025'
NAMES=['SCT','SCTST','Wagner','SCTST+SCT']


def fingerprint(paths):
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def inputs(case):
    if case=='H2CO':
        from complete_h2co_excited_continuation import channel_data,CACHE
        from produce_complete_h2co_constants import production_model
        path,nf,states,values,A,B,C,regularization=channel_data(.003125)
        data=json.loads((REPORT/'h2co_complete_channel_continuation.json').read_text())
        old=json.loads((REPORT/'h2co_complete_sctst_constants.json').read_text())
        T=np.array(data['temperatures_K']);weights=np.array(data['occupation_weight_by_ladder'])
        R=np.load(CACHE/'R_quantum_B0_rotor.npz');TS=np.load(CACHE/'TS_quantum_B0_rotor.npz')
        logden=np.array(old['log_reactant_SAM_partition'])+R['log_partition']
        energies=np.arange(0.,90000.1,10.);R0=json.loads((REPORT/'complete_h2co_rate_qualification.json').read_text())['reactant']['ground']['zero_point_cm']
        # Reuse ONLY exact matching unmodified-author comparator probabilities.
        candidates=list(CACHE.glob('spectra_s0.003125_dx0.001_de10_*.npz'))
        comparator=None
        floor=np.maximum(np.maximum(values[0],values[-1]),R0)
        for source in candidates:
            if source.stem.endswith('_NE'):continue
            packet=np.load(source);meta=json.loads(str(packet['metadata']))
            coeff=np.array([r['A_B_C_cm'] for r in meta]);leads=np.array([r['finite_lead_threshold_cm'] for r in meta])
            if (np.array_equal(packet['states'],states) and np.array_equal(packet['energies_cm'],energies)
                and np.allclose(coeff,np.stack([A,B,C],axis=1),atol=1e-7,rtol=1e-11)
                and np.allclose(leads,floor,atol=1e-6,rtol=0)):
                comparator=packet['probabilities'][:,1].copy();break
        if comparator is None:raise ValueError('no author Wagner cache matches every current coefficient, threshold and energy')
        result=dict(case=case,T=T,path=path,states=states,values=values,A=A,B=B,C=C,keep=np.ones(len(A),bool),
            weights=weights,model=production_model(nf,0.),maximum=6,energies=energies,R0=R0,origin=0.,
            rotation_energy=TS['energies_cm'],rotation_weights=TS['weights'],logden=logden,logvolume=np.zeros(len(T)),
            wagner=comparator,WL_reactant_RSE=old['reactant_WL_relative_standard_error'],units='s^-1',
            source_PES='WHB2017 POTLIB H2CO',source_DOI='10.1098/rsta.2016.0194',symmetry='maximum Cs at minimum, TS and every path point',
            rotation='quantum asymmetric B0 rotor; sigma_R=2, sigma_TS=1, path factor 1',
            source_paths=[source,REPORT/'h2co_complete_channel_continuation.json',REPORT/'h2co_complete_sctst_constants.json'],
            occupation_regularization=regularization)
    else:
        from qualify_hch4_switch import prepare_channels
        from audit_hch4_sctst_core import REFERENCE
        from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
        from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
        T=np.array([200.,250.,300.,400.,500.,600.,800.,1000.]);raw,keep,selected,beta,path,v=prepare_channels(T)
        states=raw['occupation_states'];values=np.zeros((len(v),len(states)));values[:,keep]=v
        previous=REPORT/'hch4_four_model_comparison';old=json.loads((previous/'rates.json').read_text())
        req=np.load(previous/'worker_request.npz')
        for key in ['A','B','C']:
            if not np.array_equal(req[key],raw[key+'_cm']):raise ValueError('old Wagner coefficients differ')
        floor=np.maximum(np.maximum(v[0],v[-1]),9707.553918584224)
        if not np.allclose(req['floor'][keep],floor,atol=1e-7,rtol=0):raise ValueError('old Wagner leads differ')
        table=np.load(previous/'probabilities.npy',mmap_mode='r')
        frozen=np.load(previous/'cumulative_reaction_probability.npz');weights=frozen['frozen_WL_occupation_weights']
        nf=pickle.loads(REFERENCE.read_bytes());model=replace(transition_state_hdc_polynomial_energy(nf,0.),zero_point_cm=saddle_channel_ground_energy(nf,0.))
        reactant=json.loads((REPORT/'hch4_coupled_primary/reactant_statistical_qualification.json').read_text())
        mu=MASSES[-1]*MASSES[:5].sum()/MASSES.sum()*atomic_mass
        volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)
        result=dict(case=case,T=T,path=path,states=states,values=values,A=raw['A_cm'],B=raw['B_cm'],C=raw['C_cm'],keep=keep,
            weights=weights,model=model,maximum=5,energies=req['energies'],R0=9707.553918584224,origin=9707.553918584224,
            rotation_energy=raw['TS_rotation_energies_cm'],rotation_weights=raw['TS_rotation_weights'],
            logden=np.array(reactant['complete_rovibrational_log_partition']),logvolume=volume,
            wagner=table[:,2],WL_reactant_RSE=reactant['relative_standard_error'],units='cm3 molecule^-1 s^-1',
            source_PES='CBE2009 published analytic H + CH4 PES',source_DOI='10.1063/1.3132223',symmetry='common maximum C3v reaction-path SMITH definition',
            rotation='quantum B0 TS rotor and methane reactant rotor; sigma_R=12 once',
            source_paths=[REFERENCE,previous/'worker_request.npz',previous/'rates.json',REPORT/'hch4_selected_channels.json',REPORT/'hch4_coupled_primary/reactant_statistical_qualification.json'],
            occupation_regularization='native HDC low occupations and disjoint positive last-gap reservoirs; user-authorized omission B<=0, no DOS renormalization')
    if np.any(result['B'][result['keep']]<=0) or np.any(result['C'][result['keep']]<=0):raise ValueError('inadmissible retained local core')
    if np.asarray(result['weights']).shape[1]!=len(result['states']):raise ValueError('frozen WL state dimensions differ')
    return result


def compute_spectra(d,*,subdivisions=4,de=10.,inner=.1,outer=.8,only_hybrid=False):
    n=len(d['states']);E=np.arange(d['energies'][0],d['energies'][-1]+de/2,de)
    out=np.zeros((n,1 if only_hybrid else 4,len(E)))
    x=constant_mass_coordinate(d['path']);gridS=_grid(np.r_[x,0.],subdivisions);scale=np.sqrt(2/kinetic_scale_cm())
    from scipy.interpolate import PchipInterpolator
    worst=dict(source_interpolation_error_cm=0.,switch_endpoint_error_cm=0.)
    for count,j in enumerate(np.flatnonzero(d['keep'])):
        path=replace(d['path'],adiabatic_potential_cm=d['values'][:,j],
                     allow_endpoint_maximum=d.get('allow_endpoint_maximum',False))
        core=ActionEquivalentEckartCore(float(d['A'][j]),float(d['B'][j]),float(d['C'][j]))
        model=SwitchedPathContinuation(path,core,inner_drop_fraction=inner,outer_drop_fraction=outer)
        grid=_grid(np.r_[x,0.,-np.array(model.windows[0]),model.windows[1]],subdivisions)
        V=model.potential(grid);floor=max(float(path.adiabatic_potential_cm[0]),float(path.adiabatic_potential_cm[-1]),d['R0'])
        p=uniform_probabilities(grid,V,E,scale);p[E<=floor]=0.
        if only_hybrid:out[j,0]=p
        else:
            out[j,3]=p
            out[j,0]=uniform_probabilities(gridS,PchipInterpolator(x,path.adiabatic_potential_cm)(gridS),E,scale)
            out[j,0,E<=floor]=0.
            deficit=E-core.A_cm;disc=core.B_cm**2+4*core.C_cm*deficit
            action=2*deficit/(core.B_cm+np.sqrt(np.maximum(disc,0.)))
            out[j,1]=np.where((disc>=0)&(E>floor),expit(2*np.pi*action),0.)
            out[j,2]=d['wagner'][j]
        worst['switch_endpoint_error_cm']=max(worst['switch_endpoint_error_cm'],float(max(abs(model.potential(x[[0,-1]])-path.adiabatic_potential_cm[[0,-1]]))))
        if count%800==0:print(d['case'],'spectra',count,'/',int(d['keep'].sum()),'de',de,'subdivisions',subdivisions,flush=True)
    if np.any(~np.isfinite(out)) or np.any(out<0) or np.any(out>1+1e-12):raise ArithmeticError('invalid probabilities')
    return E,out,worst


def complete_statistics(d,E,table,*,save_spectra=True,thermal_integrals=None,spectral_tail=None):
    beta=HC_OVER_KB_CM_K/d['T'];step=E[1]-E[0];exc=E-d['origin'];weights=d['weights']
    # Blocked energy integration avoids an occupation x energy x T temporary.
    if thermal_integrals is None:
        thermal=np.zeros((len(d['states']),table.shape[1],len(beta)))
        for t,b in enumerate(beta):
            for j in range(0,len(table),64):thermal[j:j+64,:,t]=simpson(table[j:j+64]*np.exp(-b*exc),x=exc,axis=2)
    else:
        # Exact quasiclassical step integrals enter the SAME WL, matched-tail,
        # LAM and rotation owner. No second statistical implementation.
        if save_spectra:raise ValueError('preintegrated thermal flux has no supplied microcanonical spectrum')
        if np.iscomplexobj(thermal_integrals):raise ValueError('real thermal integrals required')
        thermal=np.asarray(thermal_integrals,float)
        if (thermal.shape!=(len(d['states']),table.shape[1],len(beta))
                or not np.all(np.isfinite(thermal)) or np.any(thermal<0)):
            raise ValueError('matching finite nonnegative thermal channel integrals required')
    matched=matched_occupation_partition(d['model'],inverse_temperatures=beta,max_total_quanta=d['maximum'])
    if spectral_tail is not None:
        products=np.asarray(spectral_tail['residual_products'])
        if (not spectral_tail.get('disjoint_tails') or
            products.shape!=(len(matched['tail_anchor_states']),len(beta)) or
            len(spectral_tail['ladders'])!=len(products) or np.any(products<0) or not np.all(np.isfinite(products))):
            raise ValueError('matching positive disjoint spectral tail required')
    lookup={tuple(s):i for i,s in enumerate(d['states'])};tailthermal=np.zeros(thermal.shape[1:]);tail=np.zeros(table.shape[1:])
    for count,(anchor,gaps) in enumerate(zip(matched['tail_anchor_states'],matched['tail_frequencies_cm'])):
        j=lookup[tuple(anchor)]
        if not d['keep'][j]:continue
        freqs=gaps[np.isfinite(gaps)]
        factor=(np.expm1(-np.log(-np.expm1(-beta[:,None]*freqs)).sum(axis=1))
                if spectral_tail is None else products[count])
        tailthermal+=thermal[j]*factor
        if save_spectra:
            if spectral_tail is not None:
                kernel=np.ones(1)
                for group in spectral_tail['ladders'][count]:
                    if group.get('exact_geometric_spectrum'):
                        frequency=group['native_geometric_frequency_cm']
                        levels=frequency*np.arange(int(exc[-1]/frequency)+1)
                    else:
                        levels=np.asarray(group['levels_cm'])
                        if 'final_gap_cm' in group and levels[-1]<exc[-1]:
                            frequency=group['final_gap_cm']
                            levels=np.r_[levels,levels[-1]+frequency*np.arange(1,int((exc[-1]-levels[-1])/frequency)+1)]
                        levels=levels[levels<=exc[-1]]
                    kernel=convolve_discrete_measure(kernel,step,levels,np.ones(len(levels)),algorithm='positive_direct')[:len(E)]
                kernel[0]-=1.
                active=kernel>0
                for c in range(len(tail)):
                    tail[c]+=convolve_discrete_measure(table[j,c],step,np.arange(len(kernel))[active]*step,kernel[active],algorithm='positive_direct')[:len(E)]
                continue
            ext=np.zeros_like(tail)
            for freq in freqs:
                levels=freq*np.arange(1,int(exc[-1]/freq)+1)
                if not len(levels):continue
                for c in range(len(tail)):
                    conv=convolve_discrete_measure(table[j,c]+ext[c],step,levels,np.ones(len(levels)),algorithm='positive_direct')
                    ext[c]+=conv[:len(E)]
            tail+=ext
        if count%1000==0:print(d['case'],'occupation tails',count,flush=True)
    re=d['rotation_energy'];rw=d['rotation_weights'];rot=logsumexp(np.log(rw)[None,:]-beta[:,None]*re,axis=1)
    extra=d.get('extra_spectral_sectors',())
    extra_log=np.zeros(len(beta))
    for sector in extra:
        se=np.asarray(sector['energies_cm']);sw=np.asarray(sector['weights'])
        if (se.ndim!=1 or not len(se) or sw.shape!=se.shape or np.iscomplexobj(se) or np.iscomplexobj(sw)
            or not np.all(np.isfinite(se)) or not np.all(np.isfinite(sw)) or np.any(se<0) or np.any(sw<0) or not np.any(sw>0)):
            raise ValueError('nonnegative finite excitation spectrum and positive spectral measure required')
        active=sw>0
        extra_log+=logsumexp(np.log(sw[active])[None,:]-beta[:,None]*se[active],axis=1)
    factor=C_CM_S*np.exp(d['logvolume']+rot+extra_log-d['logden']-beta*d['origin'])
    finite=np.einsum('ls,smt->lmt',weights,thermal)
    replicas=(finite+tailthermal[None])*factor
    mean=replicas.mean(axis=0);exact=(thermal.sum(axis=0)+tailthermal)*factor
    out=dict(rates=mean,replica_rates=replicas,WL_relative_standard_error=replicas.std(axis=0,ddof=1)/np.sqrt(len(replicas))/mean,
        WL_relative_difference=mean/exact-1,tail_fraction=tailthermal*factor/mean,
        occupation_cutoff=d['maximum'],retained_channels=int(d['keep'].sum()),omitted_channels=int((~d['keep']).sum()))
    if save_spectra:
        crp=np.einsum('s,sme->me',weights.mean(axis=0),table)+tail
        rotated=[];micro=[]
        for curve in crp:
            combined=curve
            for sector in extra:
                combined=convolve_discrete_measure(combined,step,sector['energies_cm'],sector['weights'],algorithm='positive_direct')
            combined=convolve_discrete_measure(combined,step,re,rw,algorithm='positive_direct');axis=np.arange(len(combined))*step
            micro.append(C_CM_S*np.exp(d['logvolume']-d['logden']-beta*d['origin'])*simpson(combined[:,None]*np.exp(-axis[:,None]*beta),x=axis,axis=0));rotated.append(combined)
        out['convolved_microcanonical_rates']=np.array(micro);out['microcanonical_canonical_relative_difference']=np.array(micro)/mean-1
        directory=Path(d.get('output_directory',DEST/d['case']));directory.mkdir(parents=True,exist_ok=True);np.savez_compressed(directory/'statistical_spectra.npz',energy_cm=E,cumulative_probability=crp,
            occupation_tail=tail,rotated_excitation_cm=np.arange(len(rotated[0]))*step,rovibrational_cumulative_probability=rotated,
            frozen_WL_occupation_weights=weights,extra_sector_labels=json.dumps([s.get('label','discrete')for s in extra]))
    return out


def run(case,controls=False):
    started=time.perf_counter();directory=DEST/case;directory.mkdir(parents=True,exist_ok=True)
    d=inputs(case);protocol=dict(schema='matrix.reference_sctst_sct.v1',source='original published analytic PES; not a ZAFF refit',
        common_kernel='SwitchedPathContinuation',core='native internal Miller A(n)+B(n) I+C(n) I^2, action-equivalent central representation',
        tail='SCT ground-adiabatic effective mass for every occupation channel',switch='compact quintic C2, hence C1',inner_drop_fraction=.1,outer_drop_fraction=.8,
        additional_Pollak_shift=False,channel_policy='omit B<=0 only for HCH4, as previously authorized; no DOS renormalization',
        SAM='intrinsic internal VPT2 ground, HDCPT2 quadratic occupation energies, positive disjoint matched reservoirs',
        LAM='no independent periodic LAM assigned in either archived molecular model; no fabricated LAM spectrum',
        rotation='positive spectral convolution with quantum B0 rotor; separable vibration/rotation',
        acquisition='frozen existing fields only; zero new PES/QM evaluations',no_quantum_propagation=True)
    files=[Path(__file__),ROOT/'packages/matrix-kinetics/src/matrix_kinetics/switched_continuation.py',ROOT/'packages/matrix-kinetics/src/matrix_kinetics/path_continuation.py',ROOT/'packages/matrix-trinity/src/matrix_trinity/statistical_partition.py',*d['source_paths']]
    pesroot=ROOT/'benchmarks/clary_tunneling/public_pes'
    files += sorted(p for p in (pesroot/'h2co').iterdir() if p.is_file()) if case=='H2CO' else [pesroot/'ch52008.f',pesroot/'utility.f']
    manifest=dict(protocol=protocol,case=case,source_PES=d['source_PES'],source_DOI=d['source_DOI'],symmetry=d['symmetry'],source_sha256=fingerprint(files),
        field_arrays_sha256=hashlib.sha256(d['values'].tobytes()+np.stack([d['A'],d['B'],d['C']]).tobytes()+d['states'].tobytes()).hexdigest(),
        frozen_WL_weights_sha256=hashlib.sha256(np.asarray(d['weights']).tobytes()).hexdigest())
    E,table,worst=compute_spectra(d);result=complete_statistics(d,E,table)
    result.update(manifest=manifest,temperatures_K=d['T'],units=d['units'],names=NAMES,rotation=d['rotation'],diagnostics=worst,
        occupation_regularization=d['occupation_regularization'],new_PES_evaluations=0,new_QM_points=0,
        absolute_molecular_accuracy_qualified=False,frozen_WL_measure_reused=True,finite_path_support=True,
        reactant_WL_relative_standard_error=d['WL_reactant_RSE'],
        combined_WL_relative_standard_error=np.hypot(result['WL_relative_standard_error'],d['WL_reactant_RSE']),
        vibrational_model_coverage='complete cubic and repeated-index quartic source; four-distinct quartics omitted',
        stat_sectors=['SAM','rotation'],LAM_count=0)
    if controls:
        changes={}
        for label,settings in [('spatial8',dict(subdivisions=8)),('energy5',dict(de=5.)),
             ('switch_inner',dict(inner=.08,outer=.75)),('switch_outer',dict(inner=.12,outer=.85))]:
            ec,tc,_=compute_spectra(d,only_hybrid=True,**settings);rc=complete_statistics(d,ec,tc,save_spectra=False)
            changes[label]=dict(rates=rc['rates'][0],relative_change=rc['rates'][0]/result['rates'][3]-1)
        result['controls']=changes
    result['elapsed_seconds']=time.perf_counter()-started
    (directory/'rates.json').write_text(json.dumps(serial(result),indent=2,allow_nan=False)+'\n')
    with (directory/'rates.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['T_K',*NAMES])
        for i,t in enumerate(d['T']):writer.writerow([t,*result['rates'][:,i]])
    print(case,'FINAL',result['rates'],'seconds',result['elapsed_seconds'],flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('case',choices=['H2CO','HCH4']);parser.add_argument('--controls',action='store_true');args=parser.parse_args();run(args.case,args.controls)
