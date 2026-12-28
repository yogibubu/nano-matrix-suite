"""Absolute unimolecular SCTST model rates with completed statistical sectors.

This produces k(T), rather than a harmonic-reference correction factor.
The named model is SCTST + matched occupation tails + quantum B0 rigid
rotation. Physical SCT/SCTST continuation is separately identified; it is
never silently substituted when its C1 match is ambiguous.
"""
import json
import time
import numpy as np
from scipy.special import expit,logsumexp,gammaincc,gamma
from scipy.integrate import simpson
from qualify_complete_h2co_rates import (ROOT,REPORT,ARCHIVE,OUTPUT,TARGET,TEMPERATURES,
    normal_form,rotor,serial)
from matrix_kinetics.advanced_tunneling import miller_hdc_frozen_observables,miller_hdc_thermal_flux
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from dataclasses import replace

DESTINATION=REPORT/'h2co_complete_sctst_constants.json'


def get_normal_form():
    a=np.load(ARCHIVE);b=np.load(REPORT/'tiered_irc_fields.npz')
    barrier=json.loads(OUTPUT.read_text())['electronic_barrier_cm']
    return normal_form(a['internal_H'],b['internal_0_reference_C'],b['internal_0_reference_Q'],
        tuple(a['internal_metric_'+k] for k in ['G','G1','G2','scalar']),barrier=barrier)


def production_model(nf,I):
    return replace(transition_state_hdc_polynomial_energy(nf,I),
                   zero_point_cm=saddle_channel_ground_energy(nf,I))


def channel_probabilities(nf,states,energy,interval):
    A=production_model(nf,0.).energies(states)
    minus=production_model(nf,-1.).energies(states);plus=production_model(nf,1.).energies(states)
    B=(plus-minus)/2;C=(plus+minus)/2-A
    deficit=energy[None,:]-A[:,None]
    disc=B[:,None]**2+4*C[:,None]*deficit
    I=np.divide(deficit,B[:,None],out=np.zeros_like(deficit),where=B[:,None]!=0)
    mask=abs(C)>1e-9
    I[mask]=2*deficit[mask]/(B[mask,None]+np.sqrt(np.maximum(disc[mask],0.)))
    return np.where((disc>=0)&(I>=interval[0]),expit(2*np.pi*np.minimum(I,interval[1])),0.)


def convolved_tail_probability(nf,maximum,energies,interval):
    """Exact disjoint harmonic cones, using resident positive spectral shifts."""
    beta=HC_OVER_KB_CM_K/TEMPERATURES
    matched=matched_occupation_partition(production_model(nf,0.),inverse_temperatures=beta,
        max_total_quanta=maximum,max_partition_states=30000)
    anchors=matched['tail_anchor_states'];gaps=matched['tail_frequencies_cm']
    probabilities=channel_probabilities(nf,anchors,energies,interval)
    total=np.zeros(len(energies));step=energies[1]-energies[0]
    for base,frequencies in zip(probabilities,gaps):
        tail=np.zeros_like(base)
        for frequency in frequencies[np.isfinite(frequencies)]:
            levels=frequency*np.arange(1,int(energies[-1]/frequency)+1)
            if len(levels):
                addition=convolve_discrete_measure(base+tail,step,levels,np.ones(len(levels)),algorithm='positive_direct')
                tail+=addition[:len(tail)]
        total+=tail
    return total


def run():
    start=time.perf_counter();qualification=json.loads(TARGET.read_text())
    if not qualification['reactant']['frozen_REWL']['converged']:
        raise RuntimeError('reactant partition not qualified')
    nf=get_normal_form();T=TEMPERATURES;beta=HC_OVER_KB_CM_K/T
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    rotational={}
    for label,geometry,sigma in [('R','minimum',2),('TS','saddle',1)]:
        source=(REPORT/'complete_h2co_rovibrational_step0.01.npz' if label=='R'
                else REPORT/'complete_h2co_TS_rovibrational_step0.01.npz')
        c=np.load(source)
        rotational[label]=rotor(np.array(previous[geometry]['xyz_A']),sigma,
                               constants_MHz=c['ground_b_cm']*29979.2458)
        print('B0 rotor',label,rotational[label]['maximum_J'],flush=True)
    qfinite=np.array(qualification['reactant']['frozen_REWL']['log_partition'])
    domain=qualification['reactant']['domains']['10']
    # Complete the measured finite Q_R with the same resident last-gap tail;
    # no stochastic subtraction is used to isolate its small high sector.
    qtail=np.array(domain['matched_log_partition'])+np.log(domain['tail_fraction'])
    qR=np.logaddexp(qfinite,qtail)
    qRrot=qR+rotational['R']['convergence'][-1]['log_partition']
    interval=[-18.,18.];maximum=6
    energies=np.arange(0.,90000.+10.,10.)
    controls=dict(energy_bins=96,window_bins=48,ladders=8,adaptation_steps=1000000,
        measurement_steps=4500000,burn_in_steps=50000,target_log_modification_factor=.001,
        observable_stride=512)
    sampled=miller_hdc_frozen_observables(nf,action_interval=interval,temperatures_K=T,
        max_total_quanta=maximum,reactant_floor_cm=qualification['reactant']['ground']['zero_point_cm'],
        energies_cm=energies,action_order=256,sampling_controls=controls,seed=917371)
    factor=C_CM_S*np.exp(-beta*sampled['energy_origin_cm']-qR)
    finite_rates=sampled['scaled_thermal_flux_by_ladder']*factor
    complete=miller_hdc_thermal_flux(nf,action_interval=interval,temperatures_K=T,
        max_total_quanta=maximum,reactant_floor_cm=qualification['reactant']['ground']['zero_point_cm'],
        log_reactant_partition=qR,method='enumeration',action_points=1025,occupation_tail='matched_spt')
    finite=miller_hdc_thermal_flux(nf,action_interval=interval,temperatures_K=T,
        max_total_quanta=maximum,reactant_floor_cm=qualification['reactant']['ground']['zero_point_cm'],
        log_reactant_partition=qR,method='enumeration',action_points=1025)
    tail_rates=complete['rates_s1']-finite['rates_s1']
    rot_ratio=np.exp(np.array(rotational['TS']['convergence'][-1]['log_partition'])
                     -rotational['R']['convergence'][-1]['log_partition'])
    rates=(finite_rates+tail_rates)*rot_ratio
    tail=convolved_tail_probability(nf,maximum,energies,interval)
    crp=sampled['cumulative_probability']+tail
    combined=convolve_discrete_measure(crp,10.,rotational['TS']['energies_cm'],
                                      rotational['TS']['weights'],algorithm='positive_direct')
    erovib=np.arange(len(combined))*10.
    # Integrate N(E), including its actual rotational convolution; this is an
    # independent energy quadrature of the frozen CRP observable, not bin-centre
    # substitution in the canonical action trace.
    micro=C_CM_S*np.exp(-qRrot)*simpson(combined[:,None]*np.exp(-erovib[:,None]*beta),x=erovib,axis=0)
    summary=dict(schema='matrix.h2co.complete_sctst_constants.v1',machine='local laptop',
        model='SCTST/HDCPT2 + disjoint matched last-gap occupation tails + quantum B0 rigid rotors',
        temperatures_K=T,rate_s1=rates.mean(axis=0),replica_rates_s1=rates,
        TS_WL_standard_error_s1=rates.std(axis=0,ddof=1)/np.sqrt(len(rates)),
        reactant_WL_relative_standard_error=qualification['reactant']['frozen_REWL']['relative_standard_error'],
        microcanonical_convolved_rate_s1=micro,
        microcanonical_canonical_relative_difference=micro/rates.mean(axis=0)-1,
        exact_small_system_control_rate_s1=complete['rates_s1']*rot_ratio,
        WL_relative_error_same_completed_model=rates.mean(axis=0)/(complete['rates_s1']*rot_ratio)-1,
        log_reactant_SAM_partition=qR,log_reactant_SAM_rotation_partition=qRrot,
        TS_excited_states='all finite HDC states plus infinite disjoint harmonic cones',
        TS_explicit_maximum_quanta=maximum,occupation_tail_model=complete['occupation_tail_details'],
        TS_occupation_tail_rate_fraction=tail_rates/(tail_rates+finite_rates.mean(axis=0)),
        rotational_convention='quantum asymmetric rigid rotors at SONIC B0; sigma_R=2, sigma_TS=1; path factor=1',
        rotational_state_dependence='B0 rigid-rotor approximation; occupation-dependent Coriolis not included',
        LAM='no independently assigned internal rotor in this H2CO six-mode model',
        electronic_barrier_cm=nf.field.barrier_energy_cm,
        energy_zero='reactant electronic minimum; independent resonance-free PT ground energies counted once',
        source='WHB2017 POTLIB H2CO; DOI 10.1098/rsta.2016.0194',
        action_interval=interval,action_quadrature_order=256,energy_step_cm=10.,
        frozen_sampling_controls=controls,adaptive_observations_used=False,
        sampling_diagnostics=sampled['sampling'].diagnostics,
        complete_statistical_model_calculated=True,absolute_quantum_accuracy_qualified=False,
        SCT_continuation_included=False,
        SCT_continuation_status='standalone SCTST table; all 462 explicit channels are included in the separate coherent SCT continuation with matched harmonic reservoirs and rotations; see h2co_complete_channel_continuation.json for numerical controls and independent-channel model scope',
        elapsed_s=time.perf_counter()-start)
    # The detailed ladder DOS is retained in the compressed numerical artifact.
    summary['sampling_diagnostics']={k:v for k,v in summary['sampling_diagnostics'].items()
        if k not in ['density_of_states_by_ladder']}
    np.savez_compressed(REPORT/'h2co_complete_sctst_spectra.npz',energies_cm=energies,
        finite_WL_cumulative_probability=sampled['cumulative_probability'],tail_cumulative_probability=tail,
        rovibrational_energies_cm=erovib,rovibrational_cumulative_probability=combined,
        density_of_states=sampled['sampling'].density_of_states,
        density_by_ladder=sampled['sampling'].diagnostics['density_of_states_by_ladder'])
    DESTINATION.write_text(json.dumps(serial(summary),indent=2,allow_nan=False)+'\n')
    lines=['T_K,k_SCTST_s-1,TS_WL_standard_error_s-1,k_microcanonical_s-1']
    for t,k,se,km in zip(T,summary['rate_s1'],summary['TS_WL_standard_error_s1'],micro):
        lines.append(f'{t:.0f},{k:.12e},{se:.12e},{km:.12e}')
    (REPORT/'h2co_complete_sctst_constants.csv').write_text('\n'.join(lines)+'\n')
    print('COMPLETE SCTST MODEL',summary['rate_s1'],flush=True)
    print('microcanonical agreement',summary['microcanonical_canonical_relative_difference'],flush=True)
    return summary


def finalize():
    """Error budget, model-domain bounds and a readable numerical report."""
    import xml.etree.ElementTree as ET
    import hashlib
    from matrix_trinity.mixed_statistical import occupation_shells
    out=json.loads(DESTINATION.read_text());nf=get_normal_form();T=TEMPERATURES
    beta=HC_OVER_KB_CM_K/T;qR=np.array(out['log_reactant_SAM_partition'])
    previous=json.loads(TARGET.read_text())
    floor=previous['reactant']['ground']['zero_point_cm']
    controls=[]
    for cutoff,reference,width in [(4,0.,18.),(5,0.,18.),(6,0.,12.),(6,-1.,18.),(6,1.,18.)]:
        trial=miller_hdc_thermal_flux(nf,action_interval=[-width,width],temperatures_K=T,
            max_total_quanta=cutoff,reactant_floor_cm=floor,log_reactant_partition=qR,
            method='enumeration',action_points=513,occupation_tail='matched_spt',
            tail_reference_action=reference)
        controls.append(dict(explicit_cutoff=cutoff,tail_reference_action=reference,action_half_width=width,
                             unrotated_rate_s1=trial['rates_s1']))
    base=miller_hdc_thermal_flux(nf,action_interval=out['action_interval'],temperatures_K=T,
        max_total_quanta=6,reactant_floor_cm=floor,log_reactant_partition=qR,
        method='enumeration',action_points=1025,occupation_tail='matched_spt')
    for row in controls:row['relative_change']=np.array(row['unrotated_rate_s1'])/base['rates_s1']-1
    rot_factor=np.array(out['exact_small_system_control_rate_s1'])/base['rates_s1']
    model0=production_model(nf,0.)
    matched=matched_occupation_partition(model0,inverse_temperatures=beta,
                                         max_total_quanta=6,max_partition_states=30000)
    anchors=matched['tail_anchor_states'];gaps=matched['tail_frequencies_cm']
    A=model0.energies(anchors);Bm=production_model(nf,-1.).energies(anchors);Bp=production_model(nf,1.).energies(anchors)
    B=(Bp-Bm)/2;C=(Bp+Bm)/2-A
    if np.any(C<=0):raise ValueError('lower-branch tail bound requires positive quadratic action coefficients')
    emin=A-B*B/(4*C)
    fractions=np.r_[np.linspace(0.,.9,10),.95,.975,.99,.995,.999]
    log_bounds=[]
    for minimum,frequencies in zip(emin,gaps):
        positive=frequencies[np.isfinite(frequencies)]
        candidate=[]
        for t in fractions:
            logproduct=-np.log(-np.expm1(-(1-t)*beta[:,None]*positive)).sum(axis=1)
            candidate.append(-beta*(t*floor+(1-t)*minimum)+np.log(np.expm1(logproduct)))
        log_bounds.append(np.min(candidate,axis=0))
    finite_count=len(list(occupation_shells(5,6)))
    lower_sum=np.logaddexp(np.log(finite_count)-beta*floor,logsumexp(log_bounds,axis=0))
    lower_bound=(C_CM_S/beta*np.exp(-qR+lower_sum)*expit(2*np.pi*out['action_interval'][0])*rot_factor)
    # Above the acquired energy interval, count every open model state with
    # P<=1. Each harmonic cone has <=(1+E/gmin)^5 states. For a rigid rotor,
    # E_J>=C J(J+1), and sum_J (2J+1)^2 <=4/3*(sqrt(E/C)+1)^3.
    Emax=90000.;gmin=float(np.nanmin(gaps))
    c_rot=float(np.load(REPORT/'complete_h2co_TS_rovibrational_step0.01.npz')['ground_b_cm'][-1])
    K=(finite_count/Emax**5+len(anchors)*(1/Emax+1/gmin)**5)*4/3*(1/np.sqrt(c_rot)+1/np.sqrt(Emax))**3
    upper_bound=C_CM_S*np.exp(-np.array(out['log_reactant_SAM_rotation_partition']))*K*gamma(7.5)*gammaincc(7.5,beta*Emax)/beta**7.5
    out['numerical_controls']=dict(exact_small_system_controls=controls,
        lower_action_omitted_flux_upper_bound_s1=lower_bound,
        lower_action_bound_scope='monotone local SCTST branch and declared frozen-gap harmonic cones; not a bound on physical SCT tails',
        upper_energy_omitted_flux_upper_bound_s1=upper_bound,
        upper_energy_bound='positive state-count polynomial and incomplete gamma integral',
        ground_rotor='SONIC B0; native quantum asymmetric-top diagonalization',
        convolution='positive discrete spectral shifts; no FFT floor in N(E)')
    errors=np.hypot(np.array(out['TS_WL_standard_error_s1'])/out['rate_s1'],
                    out['reactant_WL_relative_standard_error'])
    out['combined_WL_relative_standard_error']=errors
    cutoff5=np.array(controls[1]['relative_change'])
    reference_spread=np.maximum(abs(np.array(controls[3]['relative_change'])),abs(np.array(controls[4]['relative_change'])))
    out['numerical_model_qualified_per_temperature']=(
        (errors<.01)&(abs(cutoff5)<.05)&(reference_spread<.05)&
        (abs(np.array(out['microcanonical_canonical_relative_difference']))<.001))
    regression=REPORT/'complete_sctst_production_regression.xml'
    if regression.exists():
        root=ET.parse(regression).getroot()
        out['regression']={key:sum(int(s.get(key,0)) for s in root.findall('testsuite'))
                           for key in ['tests','failures','errors','skipped']}
    out['qualification_scope']='completed SCTST statistical model; physical SCTST-SCT continuation and absolute quantum accuracy remain unqualified'
    inputs=[ARCHIVE,REPORT/'tiered_irc_fields.npz',OUTPUT,
        REPORT/'complete_h2co_reactant_field.npz',REPORT/'complete_h2co_rovibrational_step0.01.npz',
        REPORT/'complete_h2co_TS_rovibrational_step0.01.npz']
    out['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    owners=[ROOT/'packages/matrix-kinetics/src/matrix_kinetics/advanced_tunneling.py',
        ROOT/'packages/matrix-trinity/src/matrix_trinity/statistical_partition.py',
        ROOT/'packages/matrix-trinity/src/matrix_trinity/sonic_rovibrational.py',
        ROOT/'packages/matrix-rovib/src/matrix_rovib/statistical_convolution.py',
        ROOT/'benchmarks/clary_tunneling/produce_complete_h2co_constants.py']
    out['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in owners}
    DESTINATION.write_text(json.dumps(serial(out),indent=2,allow_nan=False)+'\n')
    lines=['H2CO -> H2 + CO: absolute SCTST model rate constants',
        'Units: s^-1. Local laptop. Potential: WHB2017/POTLIB H2CO.',
        'This table is standalone SCTST, not the unfinished SCTST-SCT continuation.',
        '',
        'T / K | k / s^-1 | combined WL standard error / % | canonical vs microcanonical difference / %']
    for i,t in enumerate(T):
        lines.append(f'{t:.0f} | {out["rate_s1"][i]:.8e} | {100*errors[i]:.3f} | {100*out["microcanonical_canonical_relative_difference"][i]:.5f}')
    lines += ['',
        'Statistical sectors:',
        '- Reagent: six-mode intrinsic HDCPT2; independent resonance-free PT ZPE.',
        '- Reagent WL finite sum completed with resident matched last-gap harmonic cones.',
        '- TS: five stable modes, all low occupations, HDCPT2 cubic resonance regularization.',
        '- High TS occupations: disjoint last-gap harmonic cones with full anchor action dependence.',
        '- Tail spacings frozen at I=0; I=-1/+1 and four/five/six-quanta controls are in the JSON.',
        '- Rotations: native quantum asymmetric rigid rotor at SONIC B0 for reagent and constrained TS.',
        '- The specified rigid-rotor model is independent of vibrational occupation.',
        '- H2CO has no separately assigned internal rotor; no independent LAM partition is added.',
        '- Symmetry: sigma_R=2, sigma_TS=1; extra reaction-path factor=1.',
        '',
        'Miller thermal flux is observed only during frozen replica-exchange WL measurement.',
        'N(E) is a second frozen observable; harmonic tails and rotors are convolved explicitly.',
        'The two canonical integrations agree as shown in the table.',
        'Finite local SCTST action tails and upper-energy truncation have separate model-domain bounds.',
        '',
        'Physical SCT continuation:',
        'The actual Cs IRC has been acquired with intrinsic transverse cubic/quartic fields and PT ZPE.',
        'The scalar ground C1 is repaired and compared with Wagner; excited-channel continuation remains unqualified (see the all-channel audit).',
        'Consequently these rates carry SCTST labels and are not presented as completed hybrid rates.',
        'Absolute multidimensional quantum accuracy is not inferred from statistical convergence.',
        '',
        'Reproduction:',
        '.venv/bin/python benchmarks/clary_tunneling/produce_complete_h2co_constants.py',
        'CPU settings: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2',
        '',str(DESTINATION)]
    (REPORT/'h2co_complete_sctst_constants.txt').write_text('\n'.join(lines)+'\n')
    print('final WL errors',errors,'model qualification',out['numerical_model_qualified_per_temperature'],flush=True)
    return out


if __name__=='__main__':
    import sys
    if '--finalize' not in sys.argv:run()
    finalize()
