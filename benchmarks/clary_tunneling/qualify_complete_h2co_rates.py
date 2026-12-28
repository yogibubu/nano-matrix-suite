"""Laptop qualification of H2CO statistical factors and finite SCTST rates.

Uses resident GF/TRINITY/SENTINEL/LOCK owners. Absolute global kinetics is
certified only if every physical completion test passes; a finite local QNF
and a separable equilibrium rotor cannot certify that completion themselves.
"""
import argparse
import hashlib
import json
import time
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp, erfc

from qualify_pas_h2co import (ROOT, REPORT, MASSES, FormaldehydeSurface, modes,
    FieldProvider, saddle_definition, metric_jet, serial, SonicVPT2Input,
    CM_PER_HARTREE, normal_form, ARCHIVE, OUTPUT)
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.quantum_wang_landau import sample_hdcpt2_quantum_wang_landau
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_rovib.native_rotor import (NativeRotorParameters, rotational_hamiltonian,
    centrifugal_distortion_operators, angular_momentum_operators)
from matrix_rovib.statistical_convolution import convolve_discrete_levels
from matrix_chem.structure import Structure
from matrix_chem.rotational import rotational_constants_MHz
from matrix_kinetics.rates import HC_OVER_KB_CM_K
from start_molecular_rates import logrot, logvib

TARGET = REPORT/'complete_h2co_rate_qualification.json'
FIELD = REPORT/'complete_h2co_reactant_field.npz'
TEMPERATURES = np.array([500., 600., 800., 1000., 1500.])


def save(out):
    TARGET.write_text(json.dumps(serial(out), indent=2)+'\n')


def acquire_reactant():
    """Frozen 25 Hessian-packet plan on the published analytic PES, no QM."""
    if FIELD.exists():
        return dict(np.load(FIELD))
    start = time.perf_counter()
    record = json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    pes = FormaldehydeSurface()
    xyz = np.array(record['minimum']['xyz_A'])
    w, vectors = modes(pes, xyz, MASSES)
    definition = saddle_definition(np.array(record['saddle']['xyz_A']))
    provider = FieldProvider(pes, xyz, w, vectors, 'internal', definition)
    scans = [provider.acquire(np.zeros(6), h, primary=tuple(range(1, 6)))
             for h in [.04, .06]]
    data = dict(xyz=xyz, harmonic_frequencies_cm=w)
    for key in ['cubic', 'quartic']:
        if not np.array_equal(scans[0][key+'_observed'], scans[1][key+'_observed']):
            raise RuntimeError('inconsistent derivative coverage')
        data[key] = np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/(.06**2-.04**2))
        data[key+'_step04'] = np.nan_to_num(scans[0][key])
        data[key+'_step06'] = np.nan_to_num(scans[1][key])
        data[key+'_observed'] = scans[0][key+'_observed']
    data['hessian'] = scans[0]['reference_hessian']
    for key, value in zip(['G','G1','G2','scalar'], metric_jet(provider.geometry, MASSES, 6)):
        data[key] = value
    data['elapsed_s'] = time.perf_counter()-start
    data['derivative_packet_counts'] = np.array([provider.packet_calls[k] for k in ['energy','gradient','hessian']])
    np.savez(FIELD, **data)
    print('Reactant field acquired', data['derivative_packet_counts'], flush=True)
    return data


def field_from(data, suffix=''):
    return SonicVPT2Input(data['hessian']/CM_PER_HARTREE,
        data['cubic'+suffix]/CM_PER_HARTREE, data['quartic'+suffix]/CM_PER_HARTREE,
        *(data[k] for k in ['G','G1','G2','scalar']), 'semidiagonal_model')


def rigid_rotor_tail_bound(Jmax, c_cm, beta, sigma):
    """Infinite-J bound from E_J >= C J(J+1), including all K and M states."""
    a = np.asarray(beta)*c_cm
    x = Jmax+1.
    # f is decreasing on this integration interval. Sum f(j) <= f(x)+int_x^inf f.
    if np.any(a*(2*x+1)**2 < 4):
        raise ValueError('J cutoff is below the decreasing-envelope domain')
    y = x+.5
    first = (2*x+1)**2*np.exp(-a*x*(x+1))
    integral = np.exp(a/4)*(2*y*np.exp(-a*y*y)/a+np.sqrt(np.pi)*erfc(np.sqrt(a)*y)/a**1.5)
    return (first+integral)/sigma


def corrected_rates(baseline_rates, harmonic_logq, anharmonic_logq,
                    quantum_rotor_logratio, classical_rotor_logratio):
    """Replace statistical factors at the same electronic energy origin."""
    arrays = [np.asarray(x,float) for x in [baseline_rates,harmonic_logq,
        anharmonic_logq,quantum_rotor_logratio,classical_rotor_logratio]]
    if any(a.shape!=arrays[0].shape or not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError('finite matching rate and log-partition vectors required')
    if np.any(arrays[0]<0):raise ValueError('nonnegative baseline rates required')
    factor = np.exp(arrays[1]-arrays[2]+arrays[3]-arrays[4])
    return arrays[0]*factor, factor


def qualified_cached_reference():
    """Refuse a rate cache whose PES field or reactant inputs have changed."""
    from qualify_pas_rates import field_fingerprint
    cached = json.loads((REPORT/'pas_model_rate_constants.json').read_text())
    record = json.loads(OUTPUT.read_text())
    previous = json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    archive = np.load(ARCHIVE)
    reference = np.load(REPORT/'tiered_irc_fields.npz')
    fingerprint = field_fingerprint(archive['internal_H'],reference['internal_0_reference_C'],
        reference['internal_0_reference_Q'],
        tuple(archive['internal_metric_'+k] for k in ['G','G1','G2','scalar']),record,previous)
    if cached['charts']['internal']['field_fingerprint']!=fingerprint:
        raise RuntimeError('cached full QNF rates do not match current molecular field')
    rows = cached['charts']['internal']['reference_convergence']
    return max((r for r in rows if r.get('half_width')==12 and 'rate_s1' in r),
               key=lambda r:r['maximum_quanta']), fingerprint


def rotor(xyz, sigma, *, constants_MHz=None):
    """Exact asymmetric rigid rotor; physical symmetry weights supplied once."""
    abc = (rotational_constants_MHz(Structure(['C','O','H','H'], xyz.tolist(), [12,16,1,1]))
           if constants_MHz is None else tuple(constants_MHz))
    parameters = NativeRotorParameters(*abc)
    energies, weights, rows = [], [], []
    beta = HC_OVER_KB_CM_K/TEMPERATURES
    # C J(J+1) bounds every eigenvalue from below. Remaining J contributions
    # are bounded by sum (2J+1)^2 exp[-beta*C*J(J+1)]/sigma.
    c_cm = abc[-1]/29979.2458
    maximum = int(np.ceil(np.sqrt(32/(min(beta)*c_cm))))
    for J in range(maximum+1):
        e = np.linalg.eigvalsh(rotational_hamiltonian(parameters, J))/29979.2458
        if np.min(e)<-1e-8:raise ValueError('negative rigid rotor eigenvalue')
        energies.extend(np.maximum(e, 0.))
        weights.extend(np.full(len(e), (2*J+1)/sigma))
        # Do not retain hundreds of cached high-order Watson matrices.
        rotational_hamiltonian.cache_clear()
        centrifugal_distortion_operators.cache_clear()
        angular_momentum_operators.cache_clear()
        if J in [maximum//2, maximum]:
            q = logsumexp(np.log(weights)[None,:]-beta[:,None]*np.array(energies)[None,:], axis=1)
            bound = rigid_rotor_tail_bound(J,c_cm,beta,sigma)
            rows.append(dict(Jmax=J, log_partition=q, omitted_partition_upper_bound=bound,
                             relative_tail_upper_bound=bound/np.exp(q)))
    return dict(constants_MHz=abc, energies_cm=np.array(energies), weights=np.array(weights),
                convergence=rows, maximum_J=maximum, symmetry_number=sigma)


def run(steps=500000, replicas=4):
    start = time.perf_counter()
    out = dict(schema='matrix.complete_h2co_rates.v1', status='running', machine='local laptop',
        temperatures_K=TEMPERATURES, complete_molecular_rate_qualified=False,
        potential='WHB2017 POTLIB H2CO; DOI 10.1098/rsta.2016.0194',
        coordinate_contract='same maximum-Cs SMITH definition at TS and minimum',
        energy_origin='reactant electronic minimum; resonance-free PT ZPE counted once',
        field_coverage='complete cubic, quartic with repeated indices; four-distinct quartics omitted',
        LAM_assignment='no internal rotor coordinate in this six-mode local H2CO model; global large-amplitude channel completion remains a separate test',
        no_electronic_jobs=True, no_TS_state_filtering=True,
        classical_rotation_replaced=True, reactant_harmonic_approximation_replaced=True)
    save(out)
    data = acquire_reactant()
    out['reactant_acquisition'] = dict(file=str(FIELD.relative_to(ROOT)),
        sha256=hashlib.sha256(FIELD.read_bytes()).hexdigest(),
        elapsed_s=float(data['elapsed_s']), derivative_packets=data['derivative_packet_counts'],
        planned_hessian_packets=25, finite_dimensionless_steps=[.04,.06])
    beta = HC_OVER_KB_CM_K/TEMPERATURES
    controls = dict(steps=steps,walkers=2,energy_bins=256,check_interval=1000,
                    minimum_visits_per_bin=10,precision='float64',device='cpu')
    models = []
    for suffix in ['_step04','_step06','']:
        field = field_from(data, suffix)
        ground = anharmonic_zero_point_energy(field)
        hdc = solve_sonic_hdcpt2(field, temperatures_K=tuple(TEMPERATURES),
                               partition_model='matched_spt',max_total_quanta=8)
        models.append((ground, replace(hdc,zero_point_cm=ground['zero_point_cm'])))
    ground, hdc = models[-1]
    model = HDCPolynomialEnergy(hdc.zero_point_cm,hdc.fundamentals_cm,hdc.x_matrix_cm)
    out['reactant'] = dict(ground=ground, fundamentals_cm=hdc.fundamentals_cm,
        x_matrix_cm=hdc.x_matrix_cm, domains={}, finite_difference_controls=[])
    for g, m in models:
        p = matched_occupation_partition(HDCPolynomialEnergy(m.zero_point_cm,m.fundamentals_cm,m.x_matrix_cm),
            inverse_temperatures=beta,max_total_quanta=8,max_partition_states=30000)
        out['reactant']['finite_difference_controls'].append(dict(zero_point_cm=g['zero_point_cm'],
            fundamentals_cm=m.fundamentals_cm, log_partition=p['log_partition']))
    sampled = None
    for cutoff in [6,8,10]:
        matched = matched_occupation_partition(model,inverse_temperatures=beta,
                                               max_total_quanta=cutoff,max_partition_states=30000)
        sample_logs = []
        diagnostics = []
        for r in range(replicas):
            sampled = sample_hdcpt2_quantum_wang_landau(hdc,max_total_quanta=cutoff,
                temperatures_K=tuple(TEMPERATURES),seed=902300+100*cutoff+r,**controls)
            if sampled.max_total_quanta!=cutoff:raise RuntimeError('WL changed occupation domain')
            sample_logs.append(sampled.log_partition_vibrational)
            diagnostics.append(dict(refinements=sampled.refinement_count,
                final_log_modification_factor=sampled.final_log_modification_factor,
                state_count=sampled.state_count))
        mean = logsumexp(sample_logs,axis=0)-np.log(replicas)
        finite = matched['log_partition']+np.log1p(-matched['tail_fraction'])
        out['reactant']['domains'][str(cutoff)] = dict(matched_log_partition=matched['log_partition'],
            tail_fraction=matched['tail_fraction'], WL_log_partition=mean,
            replica_log_partition=sample_logs, diagnostics=diagnostics,
            WL_relative_error_same_finite_model=np.expm1(mean-finite),
            requested_domain_retained=True, high_occupation_completion='matched last-gap harmonic cones; accuracy tested by cutoff increments, not a global potential certificate')
        save(out)
        print('reactant WL cutoff',cutoff,'relative error',np.expm1(mean-finite),flush=True)
    previous = json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    rotors = {}
    for label, sigma in [('minimum',2),('saddle',1)]:
        rotors[label] = rotor(np.array(previous[label]['xyz_A']),sigma)
        out[label+'_rotation'] = {k:v for k,v in rotors[label].items() if k not in ['energies_cm','weights']}
        save(out)
        print(label,'quantum rotor Jmax',rotors[label]['maximum_J'],flush=True)
    convolution = convolve_discrete_levels(sampled,rotors['minimum']['energies_cm'],rotors['minimum']['weights'])
    out['reactant']['convolution'] = dict(included_sectors=convolution['included_sectors'],
        state_count_relative_residual=convolution['state_count_residual']/convolution['expected_weighted_state_count'],
        log_partition_statistical=convolution['log_partition_statistical'],
        occupation_independent_rotor=True)
    baseline, fingerprint = qualified_cached_reference()
    qR = out['reactant']['domains']['10']['matched_log_partition']
    qR = np.array(qR)
    original = json.loads(OUTPUT.read_text())
    harmonic = np.array([logvib(np.array(original['reactant_frequencies_cm']),t) for t in TEMPERATURES])
    rotq = np.array(rotors['saddle']['convergence'][-1]['log_partition'])-rotors['minimum']['convergence'][-1]['log_partition']
    classic = np.array([logrot(np.array(previous['saddle']['xyz_A']),MASSES,1,t)-logrot(data['xyz'],MASSES,2,t) for t in TEMPERATURES])
    rates, factor = corrected_rates(baseline['rate_s1'],harmonic,qR,rotq,classic)
    out['finite_QNF_rate_control'] = dict(rate_s1=rates,
        prior_RRHO_rate_s1=baseline['rate_s1'],statistical_factor=factor,
        reactant_anharmonic_factor=np.exp(harmonic-qR),quantum_rotor_ratio_factor=np.exp(rotq-classic),
        occupation_cutoff=baseline['maximum_quanta'],action_half_width=12.,
        source_flux='cached full resonant finite QNF; exact small-system spectral control, not large-system WL production',
        source_field_fingerprint=fingerprint,
        TS_all_retained_states=True,additional_path_factor=1,
        qualified_temperature_range_K=[500,1000],physical_global_rate=False)
    out['remaining_qualification_gates'] = [
        'action-dependent regularized HDC/WL TS flux versus full resonant small-system control',
        'state-dependent rovibrational coupling and centrifugal distortion, including nuclear-spin convention',
        'physical SCT continuation for every retained excited TS channel and its omitted-tail bound',
        'independent microcanonical Miller CRP with rotational convolution versus canonical flux',
        'absolute comparison to a documented same-PES, same-dimensionality rate reference']
    out['status']='statistical_factors_measured_global_qualification_pending'
    out['elapsed_s']=time.perf_counter()-start
    save(out)
    return out


def qualify_frozen_and_flux():
    """Frozen-bias WL measurement and independent finite-bath flux gates."""
    from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
    from matrix_kinetics.advanced_tunneling import miller_hdc_thermal_flux
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    out = json.loads(TARGET.read_text())
    r = out['reactant']
    model = HDCPolynomialEnergy(r['ground']['zero_point_cm'],r['fundamentals_cm'],r['x_matrix_cm'])
    before = time.perf_counter()
    controls = dict(max_total_quanta=10,energy_bins=96,window_bins=48,ladders=8,
        adaptation_steps=1000000,measurement_steps=1500000,burn_in_steps=50000,
        target_log_modification_factor=.001,seed=334455)
    result = sample_hdc_windowed_wang_landau(model,temperatures_K=tuple(TEMPERATURES),**controls)
    s = result['sampling']
    exact = np.array(r['domains']['10']['matched_log_partition'])+np.log1p(-np.array(r['domains']['10']['tail_fraction']))
    r['frozen_REWL'] = dict(converged=result['converged'],controls=controls,
        log_partition=result['log_partition_vibrational'],
        relative_error_same_finite_model=np.expm1(result['log_partition_vibrational']-exact),
        relative_standard_error=s.partition_standard_error/s.partition_sums,
        diagnostics=s.diagnostics,elapsed_s=time.perf_counter()-before)
    rotor_r = out['minimum_rotation']['convergence'][-1]['log_partition']
    rotor_ts = out['saddle_rotation']['convergence'][-1]['log_partition']
    logrot_ratio = np.array(rotor_ts)-rotor_r
    r['frozen_REWL']['rovibrational_log_partition'] = result['log_partition_vibrational']+rotor_r
    save(out)
    print('frozen REWL',result['converged'],r['frozen_REWL']['relative_error_same_finite_model'],flush=True)
    record = json.loads(OUTPUT.read_text())
    archive = np.load(ARCHIVE)
    reference = np.load(REPORT/'tiered_irc_fields.npz')
    nf = normal_form(archive['internal_H'],reference['internal_0_reference_C'],
        reference['internal_0_reference_Q'],
        tuple(archive['internal_metric_'+k] for k in ['G','G1','G2','scalar']),
        barrier=record['electronic_barrier_cm'])
    out['TS_HDC_finite_flux_probes'] = []
    for cutoff in [4,6,8,10]:
        for width in [4.,8.,12.]:
            row = dict(max_total_quanta=cutoff,half_width=width,TS_states_removed=[])
            try:
                flux = miller_hdc_thermal_flux(nf,action_interval=[-width,width],
                    temperatures_K=TEMPERATURES,log_reactant_partition=r['domains']['10']['matched_log_partition'],
                    max_total_quanta=cutoff,reactant_floor_cm=model.zero_point_cm,
                    method='enumeration',action_points=257)
                row.update(result=flux,rovibrational_rates_s1=flux['rates_s1']*np.exp(logrot_ratio))
            except (ValueError,RuntimeError) as error:
                row['rejected'] = str(error)
            out['TS_HDC_finite_flux_probes'].append(row)
            save(out)
            print('finite HDC control',cutoff,width,row.get('rejected',row.get('rovibrational_rates_s1')),flush=True)
    out['TS_HDC_domain_at_action'] = []
    for action in [-12.,-8.,-4.,0.,4.,8.,12.]:
        m = transition_state_hdc_polynomial_energy(nf,action)
        cap, upper = _certified_polynomial_cutoff(m.fundamentals_cm,m.x_matrix_cm,m.y_tensor_cm,10)
        out['TS_HDC_domain_at_action'].append(dict(action=action,
            certified_occupation_cutoff=cap,requested_occupation_cutoff=10,
            fundamentals_cm=m.fundamentals_cm,x_matrix_cm=m.x_matrix_cm,
            energy_upper_bound_cm=upper))
    out['status']='frozen_WL_and_statistical_factors_measured_TS_completion_unqualified'
    save(out)
    return out


def qualify_wl_flux():
    """WL versus exact finite small-system HDC flux; no tail-state deletion."""
    from matrix_kinetics.advanced_tunneling import miller_hdc_thermal_flux
    out = json.loads(TARGET.read_text())
    r = out['reactant']
    if not r['frozen_REWL']['converged']:
        raise RuntimeError('reactant frozen-WL partition has not converged')
    record = json.loads(OUTPUT.read_text())
    archive = np.load(ARCHIVE)
    reference = np.load(REPORT/'tiered_irc_fields.npz')
    nf = normal_form(archive['internal_H'],reference['internal_0_reference_C'],
        reference['internal_0_reference_Q'],
        tuple(archive['internal_metric_'+k] for k in ['G','G1','G2','scalar']),
        barrier=record['electronic_barrier_cm'])
    common = dict(action_interval=[-12.,12.],temperatures_K=TEMPERATURES,
        log_reactant_partition=r['frozen_REWL']['log_partition'],
        max_total_quanta=6,reactant_floor_cm=r['ground']['zero_point_cm'])
    rotor_logratio = (np.array(out['saddle_rotation']['convergence'][-1]['log_partition'])
                      -out['minimum_rotation']['convergence'][-1]['log_partition'])
    exact_rows = []
    for points in [129,257,513]:
        exact = miller_hdc_thermal_flux(nf,**common,method='enumeration',action_points=points)
        exact_rows.append(dict(action_points=points,rates_s1=exact['rates_s1']*np.exp(rotor_logratio)))
    out['finite_HDC_WL_flux'] = dict(complete_rate_claimed=False,
        occupation_cutoff=6, finite_action_interval=[-12.,12.],
        ground_energy='resonance-free perturbative vacuum; HDC spacings only',
        all_states_in_declared_domain_retained=True,
        reactant_partition='qualified frozen REWL, ten-quanta domain',
        rotations='quantum asymmetric rigid rotor, sigma_R=2, sigma_TS=1',
        exact_small_system_action_grid_controls=exact_rows,sampling_controls=[])
    save(out)
    for steps in [500000,2000000]:
        before = time.perf_counter()
        controls = dict(steps=steps,walkers=2,energy_bins=128,check_interval=1000,
            minimum_visits_per_bin=10,precision='float64',device='cpu')
        flux = miller_hdc_thermal_flux(nf,**common,method='wang_landau',
            action_points=257,replicas=4,seed=472991,sampling_controls=controls)
        rates = flux['rates_s1']*np.exp(rotor_logratio)
        row = dict(steps_per_action_per_replica=steps,action_points=257,replicas=4,
            rates_s1=rates,relative_error_same_finite_HDC_model=rates/exact_rows[-1]['rates_s1']-1,
            relative_standard_error=flux['standard_error_s1']/flux['rates_s1'],
            replica_rates_s1=flux['replica_rates_s1']*np.exp(rotor_logratio),
            elapsed_s=time.perf_counter()-before,
            adaptive_WL_estimator=True,frozen_TS_measurement=False,
            global_qualification=False)
        out['finite_HDC_WL_flux']['sampling_controls'].append(row)
        save(out)
        print('finite HDC WL',steps,'relative errors',row['relative_error_same_finite_HDC_model'],flush=True)
    return out


def acquire_rovibrational_controls():
    """Use SONIC's native full metric; no new electronic property points."""
    from matrix_trinity.curvilinear_vpt2 import SonicAcquiredField, _modalize_sonic_field
    from matrix_trinity.sonic_rovibrational import acquire_sonic_rovibrational_constants
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_chem import Phy,get_physical_constants
    data = dict(np.load(FIELD))
    field = field_from(data)
    previous = json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    pes = FormaldehydeSurface()
    w, vectors = modes(pes,data['xyz'],MASSES)
    provider = FieldProvider(pes,data['xyz'],w,vectors,'internal',
        saddle_definition(np.array(previous['saddle']['xyz_A'])))
    w, modal, *_ = _modalize_sonic_field(field)
    displacement = modal/(np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
    acquired = SonicAcquiredField(field,dict(sonic_displacements_per_dimensionless_mode=displacement.tolist()))
    for step in [.02,.01]:
        constants = acquire_sonic_rovibrational_constants(acquired,
            geometry_at_s=lambda s:provider.geometry(s)/get_physical_constants()[Phy.TO_ANG],
            masses_amu=MASSES,derivative_step_dimensionless=step)
        np.savez(REPORT/f'complete_h2co_rovibrational_step{step}.npz',**vars(constants))
        print('SONIC rovibrational metric',step,'B0',constants.ground_b_cm,flush=True)


def summarize_qualification():
    """Publish explicit numerical gates; never promote a local control to k(T)."""
    out = json.loads(TARGET.read_text())
    beta = HC_OVER_KB_CM_K/TEMPERATURES
    original = json.loads(OUTPUT.read_text())
    previous = json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    data = dict(np.load(FIELD))
    for label in ['minimum','saddle']:
        rot = out[label+'_rotation']
        c_cm = rot['constants_MHz'][-1]/29979.2458
        for row in rot['convergence']:
            bound = rigid_rotor_tail_bound(row['Jmax'],c_cm,beta,rot['symmetry_number'])
            row.update(omitted_partition_upper_bound=bound,
                       relative_tail_upper_bound=bound/np.exp(row['log_partition']))
    qR = np.array(out['reactant']['domains']['10']['matched_log_partition'])
    harmonic = np.array([logvib(np.array(original['reactant_frequencies_cm']),t) for t in TEMPERATURES])
    rot_ratio = (np.array(out['saddle_rotation']['convergence'][-1]['log_partition'])
                 -out['minimum_rotation']['convergence'][-1]['log_partition'])
    classical = np.array([logrot(np.array(previous['saddle']['xyz_A']),MASSES,1,t)
        -logrot(data['xyz'],MASSES,2,t) for t in TEMPERATURES])
    finite = out['finite_QNF_rate_control']
    baseline, fingerprint = qualified_cached_reference()
    finite['source_field_fingerprint'] = fingerprint
    rates, factor = corrected_rates(finite['prior_RRHO_rate_s1'],harmonic,qR,rot_ratio,classical)
    finite.update(rate_s1=rates,statistical_factor=factor,
                  reactant_anharmonic_factor=np.exp(harmonic-qR))
    # Reuse the native SONIC rovibrational acquisition, with independent
    # geometry-metric steps. These are diagnostics, not a TS correction.
    rv = []
    for step in [.02,.01]:
        target = REPORT/f'complete_h2co_rovibrational_step{step}.npz'
        if target.exists():
            c = dict(np.load(target))
            rv.append(dict(metric_step=step,equilibrium_b_cm=c['equilibrium_b_cm'],
                ground_b_cm=c['ground_b_cm'],alpha_cm=c['alpha_cm'],
                high_T_rigid_partition_ground_to_equilibrium_ratio=float(
                    np.sqrt(np.prod(c['equilibrium_b_cm'])/np.prod(c['ground_b_cm'])))))
    out['reactant']['rovibrational_diagnostic'] = dict(results=rv,
        source='matrix_trinity.sonic_rovibrational.acquire_sonic_rovibrational_constants',
        applied_to_rates=False,reason='matching stable-TS and state-dependent rotor treatment not yet qualified')
    domains = out['reactant']['domains']
    tail_change = abs(np.expm1(np.array(domains['8']['matched_log_partition'])-qR))
    fd = out['reactant']['finite_difference_controls']
    fd_change = abs(np.expm1(np.array(fd[0]['log_partition'])-fd[1]['log_partition']))
    rewl = out['reactant']['frozen_REWL']
    out['qualification_gates'] = dict(
        tolerance_relative=.01,
        reactant_derivative_step_relative_change=fd_change,
        reactant_tail_cutoff_8_to_10_relative_change=tail_change,
        reactant_frozen_WL_relative_error=abs(np.array(rewl['relative_error_same_finite_model'])),
        reactant_frozen_WL_relative_standard_error=rewl['relative_standard_error'],
        reactant_partition_numerically_qualified_per_temperature=(
            (fd_change<.01)&(tail_change<.01)&
            (abs(np.array(rewl['relative_error_same_finite_model']))<.01)&
            (np.array(rewl['relative_standard_error'])<.01)),
        TS_regularized_excited_tail_qualified=False,
        state_dependent_SAM_rotation_qualified=False,
        physical_excited_channel_continuation_qualified=False,
        complete_absolute_rate_qualified_per_temperature=np.zeros(len(TEMPERATURES),dtype=bool))
    source = ROOT/'benchmarks/clary_tunneling/public_pes/h2co'
    out['PES_source_sha256'] = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.rglob('*')) if p.is_file() and p.suffix not in {'.o','.mod','.dylib'}}
    out['status']='reactant_qualified_complete_rate_not_yet_qualified'
    regression = REPORT/'complete_rate_regression.xml'
    if regression.exists():
        import xml.etree.ElementTree as ET
        root = ET.parse(regression).getroot()
        suites = [root] if root.tag=='testsuite' else list(root.findall('testsuite'))
        out['regression'] = {key:sum(int(s.get(key,0)) for s in suites)
                             for key in ['tests','failures','errors','skipped']}
    save(out)
    lines = [
        'H2CO -> H2 + CO: qualification of complete rate constants',
        'Local laptop only. Complete absolute rates: NOT YET QUALIFIED.',
        '',
        'Existing owners used: SMITH/GF/TRINITY/SENTINEL/LOCK; no replacement solver.',
        'Common Cs internal chart at minimum and TS. WHB2017 POTLIB PES.',
        'Independent resonance-free PT ZPE; HDCPT2 only for excitation spacings.',
        '',
        'Reactant: finite 25-Hessian-packet acquisition on the analytic PES.',
        'Cubic field complete; repeated-index quartics; no four-distinct quartics.',
        'Frozen replica-exchange WL: 8 ladders, 96 bins, 1.5 million measurement steps.',
        'Validation uses exact small-system finite sums and matched last-gap tails.',
        'Initial ordinary WL estimates are retained as failed controls, not production evidence.',
        '',
        'T / K | finite resonant QNF control / s^-1 | anharmonic reactant factor | quantum rotor factor',
    ]
    for i,t in enumerate(TEMPERATURES):
        lines.append(f'{t:.0f} | {rates[i]:.8e} | {finite["reactant_anharmonic_factor"][i]:.8f} | {finite["quantum_rotor_ratio_factor"][i]:.8f}')
    lines += [
        '',
        'These finite QNF controls retain all TS states in their declared bath.',
        'The prior bath/action convergence certificate covers 500--1000 K only.',
        'The 1500 K row is a nonconverged bath-tail diagnostic.',
        'Equilibrium rigid rotors include sigma_R=2, sigma_TS=1, no extra path factor.',
        'They are not a complete state-dependent vibration-rotation treatment.',
        '',
        'Remaining gates:',
        *['- '+gate for gate in out['remaining_qualification_gates']],
        '',
        'HDC occupation positivity is certified only through six quanta at all tested actions.',
        'Eight- and ten-quanta attempts are rejected, with no repair or state deletion.',
        'Regularized physical excited-channel completion must precede any complete-rate claim.',
        'The existing DVR potential completions require physical field and metric consistency;',
        'an arbitrary damping parameter is not a qualification of the SCTST tail.',
        '',
        'Detailed values, error budgets, failed controls, source hashes and provenance:',
        str(TARGET),
    ]
    if 'finite_HDC_WL_flux' in out:
        f = out['finite_HDC_WL_flux']
        last = f['sampling_controls'][-1]
        error = np.max(abs(np.array(last['relative_error_same_finite_HDC_model'])))
        action = f['exact_small_system_action_grid_controls']
        increment = np.max(abs(np.array(action[-2]['rates_s1'])/action[-1]['rates_s1']-1))
        lines += ['', 'Additional finite HDC/WL flux controls:',
            f'Maximum WL error against the same finite exact model: {100*error:.6f}%.',
            f'Maximum action-grid increment (257 to 513 nodes): {100*increment:.6f}%.',
            'These tests use six-quanta TS support and do not qualify its excited tail.',
            'The TS WL estimator here is adaptive; frozen-measurement validation is separate.',
            'Regression: '+str(out.get('regression',{}))]
    (REPORT/'complete_h2co_rate_qualification.txt').write_text('\n'.join(lines)+'\n')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=500000)
    parser.add_argument('--replicas',type=int,default=4)
    parser.add_argument('--phase',choices=['statistics','frozen-flux','wl-flux','rovib','summary'],default='statistics')
    args=parser.parse_args()
    if args.phase=='statistics':run(args.steps,args.replicas)
    elif args.phase=='frozen-flux':qualify_frozen_and_flux()
    elif args.phase=='wl-flux':qualify_wl_flux()
    elif args.phase=='rovib':acquire_rovibrational_controls()
    else:summarize_qualification()
