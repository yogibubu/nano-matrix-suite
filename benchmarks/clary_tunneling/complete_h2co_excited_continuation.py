"""All H2CO occupation channels, coherent C1 tails, frozen WL and rotations.

The frozen physical path has finite support. Every comparison uses the same
channel-dependent finite lead support; no unsupported low-energy transmission
is fabricated. This is a complete occupation/statistical sum for the declared
independent-channel effective operator, not exact full molecular scattering.
"""
import argparse,hashlib,json,time,uuid
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
from scipy.integrate import simpson
from complete_h2co_path import make_path
from produce_complete_h2co_constants import production_model
from qualify_complete_h2co_rates import ROOT,REPORT,TEMPERATURES,serial,rotor
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition,matched_occupation_energies
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
from matrix_kinetics.coherent_continuation import CoherentChannelContinuation
from matrix_kinetics.rates import HC_OVER_KB_CM_K,C_CM_S
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from wagner2013_reference import evaluate as wagner,SHA256 as WAGNER_SHA

CACHE=REPORT/'h2co_excited_coherent_cache'
NAMES=['Miller_SCTST','Wagner','Wagner_threshold','SCT_C1_coherent']


def _savez(destination,**arrays):
    """Atomic local cache write, including shared Wagner reference curves."""
    destination=Path(destination)
    temporary=destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex+'.npz')
    try:
        np.savez_compressed(temporary,**arrays)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def channel_data(spacing):
    path,nodes,nf,_=make_path(spacing)
    states=np.array(list(occupation_shells(5,6)),int)
    lookup={tuple(n):i for i,n in enumerate(states)}
    edges=[]
    for i,state in enumerate(states):
        if sum(state)<6:
            for mode in range(5):
                child=state.copy();child[mode]+=1
                edges.append((i,lookup[tuple(child)],sum(child)))
    edges=np.asarray(edges,int);values=[];regularization=[]
    for node in nodes:
        model=HDCPolynomialEnergy(float(node['electronic_cm']+node['zero_point_cm']),node['fundamentals_cm'],node['x_matrix_cm'])
        bare=model.energies(states)
        increments=bare[edges[:,1]]-bare[edges[:,0]]
        for cutoff in range(6,-1,-1):
            if np.any(increments[edges[:,2]<=cutoff]<=0):continue
            try:
                matched=matched_occupation_partition(model,inverse_temperatures=HC_OVER_KB_CM_K/TEMPERATURES,max_total_quanta=cutoff)
            except ValueError:continue
            completed=matched_occupation_energies(model,states,matched)
            break
        else:raise ValueError('no positive native occupation completion')
        if np.any(completed[1:]<=completed[0]):raise ArithmeticError('nonpositive regularized path excitation')
        values.append(completed)
        regularization.append(dict(arc_A_sqrt_amu=float(node['arc']),explicit_cutoff=cutoff,
            modified_states=int(np.count_nonzero(abs(completed-bare)>1e-8)),
            bare_nonpositive_excitation_count=int(np.count_nonzero(bare[1:]<=bare[0]))))
    values=np.array(values)
    a=production_model(nf,0).energies(states);minus=production_model(nf,-1).energies(states);plus=production_model(nf,1).energies(states)
    return path,nf,states,values,a,(plus-minus)/2,(plus+minus)/2-a,regularization


def spectra(spacing,dx,de):
    start=time.perf_counter();CACHE.mkdir(exist_ok=True)
    path,nf,states,values,A,B,C,regularization=channel_data(spacing)
    energy=np.arange(0.,90000.+de/2,de)
    qualification=json.loads((REPORT/'complete_h2co_rate_qualification.json').read_text())
    R0=qualification['reactant']['ground']['zero_point_cm']
    P0=json.loads((REPORT/'h2co_product_ground_threshold.json').read_text())['threshold_cm']
    version=b''.join((ROOT/p).read_bytes() for p in [
        'packages/matrix-kinetics/src/matrix_kinetics/path_continuation.py',
        'packages/matrix-kinetics/src/matrix_kinetics/coherent_continuation.py',
        'packages/matrix-kinetics/src/matrix_kinetics/quartic_path_core.py',
        'packages/matrix-trinity/src/matrix_trinity/statistical_partition.py'])
    digest=hashlib.sha256(version+path.arc_bohr_sqrt_amu.tobytes()+path.effective_mass_ratio.tobytes()+values.tobytes()+np.stack([A,B,C]).tobytes()).hexdigest()
    prefix=f's{spacing:g}_dx{dx:g}_de{de:g}_{digest[:12]}'
    def one(j):
        destination=CACHE/f'{prefix}_{j:03d}.npz'
        if destination.exists():
            with np.load(destination) as stored:return np.array(stored['probabilities']),json.loads(str(stored['metadata']))
        p=replace(path,adiabatic_potential_cm=values[:,j],transverse_energy_model='prescribed_HDC_occupation_channel')
        model=CoherentChannelContinuation(p,float(A[j]),float(B[j]),float(C[j]),bridge_energy_span_cm=10.)
        resolved=model.transmission(energy,maximum_step=dx,check_flux=True)
        floor=resolved['finite_lead_threshold_cm']
        delta=energy-A[j];disc=B[j]**2+4*C[j]*delta
        I=2*delta/(B[j]+np.sqrt(np.maximum(disc,0.)))
        local=np.where((disc>=0)&(I>=-18)&(energy>max(floor,R0)),expit(2*np.pi*np.minimum(I,18)),0.)
        key=hashlib.sha256(np.r_[A[j],B[j],C[j],R0,P0,de,floor].tobytes()+WAGNER_SHA.encode()).hexdigest()
        reference_file=CACHE/f'wagner_{key}.npz'
        if reference_file.exists():
            with np.load(reference_file) as stored:author=np.array(stored['probabilities'])
        else:
            mask=(energy>max(floor,R0))&(energy<A[j]);author=np.stack([local.copy(),local.copy()])
            if mask.any():
                reference=wagner(barrier_cm=A[j]-R0,frequency_cm=B[j],C_cm=C[j],
                    reverse_barrier_cm=A[j]-P0,energies_above_reactant_cm=energy[mask]-R0)
                author[0,mask]=reference['probability'];author[1,mask]=reference['threshold_probability']
            _savez(reference_file,probabilities=author)
        probabilities=np.stack([local,*author,np.exp(resolved['log_transmission'])])
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities<0) or np.any(probabilities>1+1e-8):
            raise FloatingPointError('invalid channel transmission')
        metadata=dict(occupation=states[j],A_B_C_cm=[A[j],B[j],C[j]],
            finite_lead_threshold_cm=floor,maximum_flux_error=resolved['maximum_flux_error'],
            grid_points=resolved['grid_points'],matching=model.metadata(),
            no_fallback=True,Wagner_source_sha256=WAGNER_SHA)
        _savez(destination,probabilities=probabilities,metadata=json.dumps(serial(metadata)))
        if j%40==0:print('resolved channel',j,'/',len(states),'dx',dx,'dE',de,flush=True)
        return probabilities,serial(metadata)
    # Two local workers only; each calls the resident scalar resolvent and the
    # isolated unmodified Wagner reference. No remote machine is contacted.
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,range(len(states))))
    table=np.stack([r[0] for r in results]);metadata=[r[1] for r in results]
    target=CACHE/f'spectra_{prefix}.npz'
    _savez(target,energies_cm=energy,states=states,probabilities=table,
        metadata=json.dumps(metadata),source_fingerprint=digest,source_occupation_regularization=json.dumps(regularization))
    print('all spectra',table.shape,'seconds',time.perf_counter()-start,flush=True)
    return target


def matched_tail(table,energy,states,nf):
    beta=HC_OVER_KB_CM_K/TEMPERATURES
    matched=matched_occupation_partition(production_model(nf,0),inverse_temperatures=beta,max_total_quanta=6)
    indices={tuple(n):i for i,n in enumerate(states)};delta=energy[1]-energy[0]
    tail=np.zeros(table.shape[1:]);thermal_tail=np.zeros((len(NAMES),len(TEMPERATURES)))
    weights=np.exp(-energy[:,None]*beta)
    for anchor,gaps in zip(matched['tail_anchor_states'],matched['tail_frequencies_cm']):
        base=table[indices[tuple(anchor)]];extended=np.zeros_like(base)
        frequencies=gaps[np.isfinite(gaps)]
        factor=np.expm1(-np.log(-np.expm1(-beta[:,None]*frequencies)).sum(axis=1))
        thermal_tail+=simpson(base[:,:,None]*weights[None,:,:],x=energy,axis=1)*factor
        for frequency in frequencies:
            levels=frequency*np.arange(1,int(energy[-1]/frequency)+1)
            if not len(levels):continue
            for k in range(len(NAMES)):
                shifted=convolve_discrete_measure(base[k]+extended[k],delta,levels,np.ones(len(levels)),algorithm='positive_direct')
                extended[k]+=shifted[:len(energy)]
        tail+=extended
    return tail,thermal_tail,matched


def statistics(source):
    source=Path(source).resolve()
    start=time.perf_counter()
    with np.load(source) as stored:
        energy=stored['energies_cm'];states=stored['states'];table=stored['probabilities'];meta=json.loads(str(stored['metadata']));fingerprint=str(stored['source_fingerprint'])
        regularization=json.loads(str(stored['source_occupation_regularization']))
    assert len(states)==462 and all(r['no_fallback'] for r in meta)
    from produce_complete_h2co_constants import get_normal_form
    nf=get_normal_form();zero=production_model(nf,0)
    T=TEMPERATURES;beta=HC_OVER_KB_CM_K/T;de=energy[1]-energy[0]
    thermal=simpson(table[:,:,:,None]*np.exp(-energy[None,None,:,None]*beta),x=energy,axis=2)
    lookup={tuple(n):i for i,n in enumerate(states)}
    def ids(rows):return np.array([lookup[tuple(n)] for n in rows])
    controls=dict(energy_bins=96,window_bins=48,ladders=8,adaptation_steps=1000000,
        measurement_steps=4500000,burn_in_steps=50000,target_log_modification_factor=.001,
        observable_stride=512,energy_max_cm=_certified_polynomial_cutoff(zero.fundamentals_cm,zero.x_matrix_cm,zero.y_tensor_cm,6)[1])
    # Frozen occupation-indicator means retain the complete finite joint
    # spectrum. This small-system diagnostic makes every channel contribution
    # auditable, and reconstructs N(E) without energy-bin-centre substitution.
    def indicators(rows):return np.eye(len(states))[ids(rows)]
    sampled=sample_integer_windowed_wang_landau(zero.fundamentals_cm,zero.x_matrix_cm,
        inverse_temperatures=beta,max_total_quanta=6,observables={'occupation_measure':indicators},seed=917371,**controls)
    if not sampled.diagnostics['measurement_complete'] or sampled.diagnostics['energy_range_truncated']:
        raise RuntimeError('incomplete frozen WL occupation measure')
    density=sampled.diagnostics['density_of_states_by_ladder']
    means=sampled.microcanonical_properties['occupation_measure']['mean_by_ladder'].copy()
    ground=lookup[(0,)*5];means[:,0,:]=0;means[:,0,ground]=1
    if np.any((density>1e-10)&~np.all(np.isfinite(means),axis=2)):
        raise RuntimeError('unmeasured nonempty frozen occupation bin')
    occupation_weights=np.einsum('lb,lbs->ls',density,np.nan_to_num(means)).real
    if np.max(abs(occupation_weights[:,ground]-1))>1e-10:raise ArithmeticError('ground anchoring failed')
    finite=np.einsum('ls,smt->lmt',occupation_weights,thermal)
    crp=np.einsum('s,sme->me',occupation_weights.mean(axis=0),table)
    tail,thermal_tail,tail_info=matched_tail(table,energy,states,nf)
    crp+=tail
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    rotations={}
    for name,geometry,sigma,filename in [('R','minimum',2,'complete_h2co_rovibrational_step0.01.npz'),('TS','saddle',1,'complete_h2co_TS_rovibrational_step0.01.npz')]:
        cache=CACHE/f'{name}_quantum_B0_rotor.npz'
        if cache.exists():
            with np.load(cache) as stored:rotations[name]={k:np.array(stored[k]) for k in stored.files}
        else:
            constants=np.load(REPORT/filename)['ground_b_cm']
            result=rotor(np.array(previous[geometry]['xyz_A']),sigma,constants_MHz=constants*29979.2458)
            rotations[name]=dict(energies_cm=result['energies_cm'],weights=result['weights'],log_partition=result['convergence'][-1]['log_partition'])
            _savez(cache,**rotations[name])
    old=json.loads((REPORT/'h2co_complete_sctst_constants.json').read_text())
    logQR=np.array(old['log_reactant_SAM_partition'])
    rot_factor=np.exp(rotations['TS']['log_partition']-rotations['R']['log_partition'])
    factor=C_CM_S*np.exp(-logQR)*rot_factor
    rates=(finite+thermal_tail[None,:,:])*factor[None,None,:]
    exact=(thermal.sum(axis=0)+thermal_tail)*factor[None,:]
    micro=[];rotated=[]
    for k in range(len(NAMES)):
        combined=convolve_discrete_measure(crp[k],de,rotations['TS']['energies_cm'],rotations['TS']['weights'],algorithm='positive_direct')
        x=np.arange(len(combined))*de
        micro.append(C_CM_S*np.exp(-logQR-rotations['R']['log_partition'])*simpson(combined[:,None]*np.exp(-x[:,None]*beta),x=x,axis=0))
        rotated.append(combined)
    micro=np.array(micro);mean=rates.mean(axis=0)
    se=rates.std(axis=0,ddof=1)/np.sqrt(len(rates))
    report=dict(schema='matrix.h2co.all_channel_coherent_rates.v1',source_spectra=str(Path(source).relative_to(ROOT)),
        frozen_source_fingerprint=fingerprint,kernels=NAMES,temperatures_K=T,
        rates_s1=mean,replica_rates_s1=rates,TS_WL_standard_error_s1=se,
        reactant_WL_relative_standard_error=old['reactant_WL_relative_standard_error'],
        exact_small_system_control_s1=exact,WL_relative_error_same_model=mean/exact-1,
        convolved_microcanonical_rates_s1=micro,microcanonical_canonical_relative_difference=micro/mean-1,
        finite_channels=462,missing_channels=0,channel_fallbacks=0,
        source_occupation_regularization=regularization,source_negative_excitation_count_after_regularization=0,
        higher_occupations='infinite disjoint last-gap harmonic cones; same anchor transmission translated by harmonic reservoir energy',
        rotational_convention=old['rotational_convention'],rotational_state_dependence=old['rotational_state_dependence'],
        LAM=old['LAM'],log_reactant_SAM_partition=logQR,
        common_energy_support='each kernel uses identical frozen finite source lead threshold on each explicit channel; unsupported lower energies are not claimed',
        model='independent HDC occupation channels, quantum-normal-form central operator, coherent 1D SCT tails; not off-diagonal transverse-channel scattering',
        maximum_flux_conservation_error=max(r['maximum_flux_error'] for r in meta),
        quantum_ordering='Miller A is unchanged; operator top A+C/4, depth B^2/(4C)+C/4, width sqrt(2C/K)',
        frozen_WL_controls=controls,adaptive_observations_used=False,
        occupation_weight_by_ladder=occupation_weights,
        sampling_diagnostics={k:v for k,v in sampled.diagnostics.items() if k!='density_of_states_by_ladder'},
        absolute_molecular_accuracy_qualified=False,complete_statistical_channel_sum=True,
        no_reference_rate_fit=True,Wagner_source_sha256=WAGNER_SHA,elapsed_s=time.perf_counter()-start)
    destination=Path(source).with_name(Path(source).stem+'_rates.json')
    destination.write_text(json.dumps(serial(report),indent=2,allow_nan=False)+'\n')
    _savez(Path(source).with_name(Path(source).stem+'_NE.npz'),energies_cm=energy,
        cumulative_probability=crp,harmonic_tail_probability=tail,occupation_weights=occupation_weights,
        rovibrational_energies_cm=np.arange(len(rotated[0]))*de,rovibrational_cumulative_probability=rotated,
        density_by_ladder=density)
    print('ALL CHANNEL RATES',mean,'WL error',mean/exact-1,'micro agreement',micro/mean-1,flush=True)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--spacing',type=float,default=.00625)
    parser.add_argument('--dx',type=float,default=.002);parser.add_argument('--de',type=float,default=10.)
    parser.add_argument('--phase',choices=['spectra','statistics','all'],default='all');parser.add_argument('--source')
    args=parser.parse_args()
    source=Path(args.source) if args.source else None
    if args.phase in ('spectra','all'):source=spectra(args.spacing,args.dx,args.de)
    if args.phase in ('statistics','all'):
        if source is None:raise ValueError('--source is required for the statistics phase')
        statistics(source)
