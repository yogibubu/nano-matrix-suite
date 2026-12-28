"""Quantify the invalid-core sector in the formal canonical SCTST trace.

The continuation of a quadratic E(I) over the real action axis is a FORMAL
canonical diagnostic. In particular it is even in B, including when B<0;
it does not construct a physical transmission for that invalid channel.
Production slope guards are unchanged. No SCT/Wagner rates are inferred
from this trace. Existing HDC, last-gap, REWL and rotor owners are reused.
"""
from dataclasses import replace
import hashlib
import json
import pickle
import time

import numpy as np
from scipy.constants import atomic_mass, h, k
from scipy.special import expit, log_expit, log_ndtr

from audit_hch4_sctst_core import REFERENCE
from qualify_pas_hch4 import REPORT, MASSES, serial
from qualify_hch4_reactant_statistics import quantum_rotor
from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau


TARGET = REPORT / 'hch4_invalid_core_flux.json'


def formal_flux_weights(a, b, c, beta, *, origin, half_width=16., order=512):
    """Integral P'(I) exp[-beta*(A+B I+C I^2-origin)] and tail upper bound.

    The positive-C Gaussian tail is bounded using P'(I)<=2*pi*exp(-2*pi*|I|).
    Returned quantities exclude c_light/beta and the molecular partition ratio.
    Negative B is deliberately retained, without clipping or state deletion.
    This mathematical integral alone does not certify a physical channel.
    """
    a, b, c = [np.asarray(v, float) for v in (a, b, c)]
    beta = np.asarray(beta, float)
    if (a.ndim != 1 or b.shape != a.shape or c.shape != a.shape or not len(a)
            or beta.ndim != 1 or not len(beta) or np.any(c <= 0) or np.any(beta <= 0)
            or not all(np.all(np.isfinite(v)) for v in (a, b, c, beta))
            or not np.isfinite(origin) or not np.isfinite(half_width) or half_width <= 0
            or isinstance(order, bool) or not isinstance(order, int) or order < 16):
        raise ValueError('finite quadratic coefficients, positive C/beta and quadrature controls required')
    if np.min(a-b*b/(4*c)) < origin-1e-7:
        raise ValueError('formal channel minimum is below the declared energy origin')
    nodes, weights = np.polynomial.legendre.leggauss(order)
    action = half_width*nodes
    weights *= half_width
    kernel = np.log(2*np.pi)+log_expit(2*np.pi*action)+log_expit(-2*np.pi*action)
    result = np.zeros((len(a), len(beta)))
    tails = np.zeros_like(result)
    for first in range(0, len(a), 1024):
        last = min(first+1024, len(a))
        energy = (a[first:last, None]-origin+b[first:last, None]*action
                  + c[first:last, None]*action*action)
        for j, inverse in enumerate(beta):
            result[first:last, j] = np.exp(kernel-inverse*energy) @ weights
    for j, inverse in enumerate(beta):
        root = np.sqrt(inverse*c)
        for sign in (-1, 1):
            d = sign*inverse*b+2*np.pi
            t = root*half_width+d/(2*root)
            log_tail = (np.log(2*np.pi)+.5*np.log(np.pi)-np.log(root)
                        - inverse*(a-origin)+d*d/(4*inverse*c)
                        + log_ndtr(-np.sqrt(2)*t))
            tails[:, j] += np.exp(log_tail)
    return result, tails


def signed_integral_control(a, b, c, beta, origin, *, half_width=16., order=1024):
    """Independent dE/dI integral including finite-interval endpoint terms."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    action = half_width*nodes
    weights *= half_width
    e = a-origin+b*action+c*action*action
    direct = np.array([v*np.dot(weights, (b+2*c*action)*expit(2*np.pi*action)*np.exp(-v*e))
                       for v in beta])
    parts = formal_flux_weights([a], [b], [c], beta, origin=origin,
                                half_width=half_width, order=order)[0][0]
    lo, hi = -half_width, half_width
    boundary = (expit(2*np.pi*lo)*np.exp(-beta*(a-origin+b*lo+c*lo*lo))
                - expit(2*np.pi*hi)*np.exp(-beta*(a-origin+b*hi+c*hi*hi)))
    return direct, parts+boundary


def run():
    start = time.monotonic()
    nf = pickle.loads(REFERENCE.read_bytes())
    source_path = REPORT/'hch4_coupled_primary/reactant_statistical_qualification.json'
    source = json.loads(source_path.read_text())
    if not source['complete_reactant_vibrational_statistics_qualified']:
        raise ValueError('reactant statistical model is not qualified')
    temperatures = np.asarray(source['temperatures_K'])
    beta = 1.438776877/temperatures
    r0 = json.loads((REPORT/'hch4_coupled_primary/bound_reactant_hdc_inputs.json').read_text())['records'][-1]['zero_point_cm']

    def model(action):
        return replace(transition_state_hdc_polynomial_energy(nf, action),
                       zero_point_cm=saddle_channel_ground_energy(nf, action))

    zero, minus, plus = model(0.), model(-1.), model(1.)

    def coefficients(states):
        a = zero.energies(states)
        m, p = minus.energies(states), plus.energies(states)
        return a, (p-m)/2, (p+m)/2-a

    xyz = np.array(json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']['xyz_A'])
    rotation = quantum_rotor(xyz, ['H', 'C', 'H', 'H', 'H', 'H'], [1, 12, 1, 1, 1, 1], 3, temperatures)
    mu = MASSES[-1]*MASSES[:5].sum()/MASSES.sum()*atomic_mass
    # Exact Laplace transform of the convolution with the supplied quantum
    # rotor spectrum: sum_l w_l exp(-beta E_l), not a classical rotor factor.
    log_prefactor = (np.log(k*temperatures/h)+1.5*np.log(h*h/(2*np.pi*mu*k*temperatures))
        + np.log(1e6)+rotation['log_partition']
        - np.asarray(source['complete_rovibrational_log_partition'])-beta*r0)
    prefactor = np.exp(log_prefactor)
    output = dict(schema='matrix.hch4.invalid_core_flux.v1',
        temperatures_K=temperatures, units='cm3 molecule^-1 s^-1',
        calculation='formal canonical quadratic SCTST trace; NOT a physical completion of invalid channels',
        allowed_physical_models=['SCTST+Wagner', 'SCTST+SCT'],
        propagation_used=False, new_electronic_jobs=0, new_PES_evaluations=0,
        reactant_statistics_source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        normal_form_source_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        rotation='quantum TS rigid rotor, sigma_TS=3; existing quantum methane rotor sigma_R=12; no extra path factor',
        energy_origin_cm=r0, occupation_domains=[],
        physical_invalid_channel_error_bounded=False, physical_complete_rates_produced=False)
    details = {}
    for maximum in (3, 4, 5):
        certified, edge = _certified_polynomial_cutoff(zero.fundamentals_cm, zero.x_matrix_cm,
                                                     zero.y_tensor_cm, maximum)
        if certified != maximum:
            raise ValueError('occupation polynomial exceeds its native certified domain')
        states = np.array(list(occupation_shells(11, maximum)), int)
        a, b, c = coefficients(states)
        values, tails = formal_flux_weights(a, b, c, beta, origin=r0)
        bad = b <= 0
        matched = matched_occupation_partition(zero, inverse_temperatures=beta,
                                              max_total_quanta=maximum)
        if matched['explicit_budget_limited']:
            raise MemoryError('occupation completion changed the declared domain')
        lookup = {tuple(n): i for i, n in enumerate(states)}
        ids = np.array([lookup[tuple(n)] for n in matched['tail_anchor_states']])
        gaps = matched['tail_frequencies_cm']
        log_factors = -np.log(-np.expm1(-beta[:, None, None]*np.where(np.isfinite(gaps), gaps, np.inf)[None])).sum(axis=2)
        factors = np.expm1(log_factors).T
        all_tail = (values[ids]*factors).sum(axis=0)
        bad_tail = (values[ids]*factors*bad[ids, None]).sum(axis=0)
        finite, bad_finite = values.sum(axis=0), values[bad].sum(axis=0)
        total, bad_total = finite+all_tail, bad_finite+bad_tail
        bound = tails.sum(axis=0)+(tails[ids]*factors).sum(axis=0)
        output['occupation_domains'].append(dict(maximum_total_quanta=maximum,
            native_monotonic_occupation_certificate=True, explicit_states=len(states),
            invalid_slope_states=int(sum(bad)), formal_finite_rate=prefactor*finite,
            formal_completed_rate=prefactor*total, formal_invalid_sector_rate=prefactor*bad_total,
            formal_invalid_sector_fraction=bad_total/total,
            infinite_occupation_tail_rate_fraction=all_tail/total,
            formal_action_tail_relative_upper_bound=bound/total,
            minimum_quadratic_channel_energy_cm=float(min(a-b*b/(4*c))),
            occupation_completion='native disjoint last-gap harmonic cones; full anchor action dependence, gaps fixed at I=0'))
        details[maximum] = (states, a, b, c, values, ids, factors, bad, prefactor*all_tail, prefactor*bad_tail, edge)
        print('completed formal domain', maximum, serial(output['occupation_domains'][-1]), flush=True)

    states, a, b, c, values, ids, factors, bad, tail_rates, bad_tail_rates, edge = details[5]
    refined, _ = formal_flux_weights(a, b, c, beta, origin=r0, order=1024)
    coarse, _ = formal_flux_weights(a, b, c, beta, origin=r0, half_width=12., order=512)
    output['quadrature_order_512_to_1024_relative_change'] = refined.sum(axis=0)/values.sum(axis=0)-1
    output['action_half_width_12_to_16_relative_change'] = values.sum(axis=0)/coarse.sum(axis=0)-1
    output['completed_domain_4_to_5_relative_change'] = (
        output['occupation_domains'][-1]['formal_completed_rate'] /
        output['occupation_domains'][-2]['formal_completed_rate']-1)
    invalid = int(np.flatnonzero(bad)[np.argmin(a[bad])])
    direct, parts = signed_integral_control(a[invalid], b[invalid], c[invalid], beta, r0)
    output['invalid_channel_signed_vs_parts_relative_difference'] = direct/parts-1
    output['lowest_invalid_state'] = dict(occupation=states[invalid], A_B_C_cm=[a[invalid], b[invalid], c[invalid]])

    def observables(rows, invalid_only=False):
        indices = np.array([lookup5[tuple(row)] for row in rows])
        return values[indices]*bad[indices, None] if invalid_only else values[indices]

    lookup5 = {tuple(n): i for i, n in enumerate(states)}
    controls = dict(max_total_quanta=5, energy_bins=96, window_bins=48, ladders=8,
        energy_max_cm=edge, adaptation_steps=1000000, measurement_steps=1500000,
        burn_in_steps=50000, target_log_modification_factor=.001,
        observable_stride=512, seed=741025)
    sampled = sample_integer_windowed_wang_landau(zero.fundamentals_cm, zero.x_matrix_cm,
        inverse_temperatures=beta, observables={'flux': observables,
            'invalid_flux': lambda rows: observables(rows, True)}, **controls)
    density = sampled.diagnostics['density_of_states_by_ladder']
    wl = {}
    for name in ('flux', 'invalid_flux'):
        means = sampled.microcanonical_properties[name]['mean_by_ladder'].copy()
        if np.nanmax(abs(means.imag)) > 1e-12*max(1., float(np.nanmax(abs(means)))):
            raise ValueError('nonreal frozen flux observable')
        means = means.real
        # Native DOS anchors the isolated ground exactly to one state. Its
        # observable is known exactly too; no stochastic subtraction is used.
        means[:, 0] = values[0] if name == 'flux' else 0.
        if np.any((density > 1e-10) & ~np.all(np.isfinite(means), axis=2)):
            raise RuntimeError('unmeasured frozen bin with nonzero DOS')
        finite_by_ladder = np.einsum('lb,lbt->lt', density, np.nan_to_num(means))*prefactor
        wl[name] = finite_by_ladder+(tail_rates if name == 'flux' else bad_tail_rates)
    reference = output['occupation_domains'][-1]
    output['frozen_WL'] = dict(controls=controls, converged=sampled.diagnostics['converged'],
        measurement_complete=sampled.diagnostics['measurement_complete'],
        adaptive_observations_used=False, energy_range_truncated=sampled.diagnostics['energy_range_truncated'],
        formal_completed_rate=wl['flux'].mean(axis=0),
        relative_difference_to_exact_same_model=wl['flux'].mean(axis=0)/reference['formal_completed_rate']-1,
        relative_standard_error=wl['flux'].std(axis=0, ddof=1)/np.sqrt(8)/wl['flux'].mean(axis=0),
        formal_invalid_sector_rate=wl['invalid_flux'].mean(axis=0),
        invalid_sector_relative_difference_to_exact_same_model=wl['invalid_flux'].mean(axis=0)/reference['formal_invalid_sector_rate']-1,
        invalid_sector_relative_standard_error=wl['invalid_flux'].std(axis=0, ddof=1)/np.sqrt(8)/wl['invalid_flux'].mean(axis=0))
    output['TS_rotation_relative_J_tail_bound'] = rotation['relative_infinite_J_tail_bound']
    output['single_invalid_scalar_channel_unitarity_upper_bound'] = prefactor
    output['unitarity_bound_scope'] = ('One independent scalar channel with 0<=P<=1 above the common reactant ground, convolved with the same rigid rotor; not an incoming-channel mapping or a bound on coupled-channel changes.')
    output['conclusion'] = ('The formal canonical contribution of the invalid-slope sector is quantified, including the native infinite occupation completion. Its small value is not a rigorous error bound for SCTST+Wagner or SCTST+SCT: the real-axis quadratic canonical integral is even in B. No physical transmission, classical replacement, or matched rate is assigned to invalid channels.')
    output['formal_numerical_checks_passed'] = bool(
        output['frozen_WL']['converged'] and output['frozen_WL']['measurement_complete']
        and not output['frozen_WL']['energy_range_truncated']
        and max(abs(output['quadrature_order_512_to_1024_relative_change'])) < 1e-6
        and max(abs(output['action_half_width_12_to_16_relative_change'])) < 1e-6
        and max(abs(output['completed_domain_4_to_5_relative_change'])) < .01
        and max(abs(output['frozen_WL']['relative_difference_to_exact_same_model'])) < .02
        and max(output['frozen_WL']['relative_standard_error']) < .01)
    output['elapsed_seconds'] = time.monotonic()-start
    TARGET.write_text(json.dumps(serial(output), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(TARGET.with_suffix('.npz'), temperatures_K=temperatures,
        occupation_states=states, A_cm=a, B_cm=b, C_cm=c,
        formal_scaled_flux_weights=values, invalid_slope_mask=bad,
        frozen_DOS=density, energy_bin_edges_cm=sampled.energy_bin_edges_cm,
        WL_formal_completed_rates=wl['flux'], WL_formal_invalid_rates=wl['invalid_flux'],
        TS_rotation_energies_cm=rotation['energies_cm'], TS_rotation_weights=rotation['weights'])
    lines = ['T_K,formal_canonical_completed_rate_cm3_molecule_s,formal_invalid_sector_rate_cm3_molecule_s,formal_invalid_sector_percent,formal_WL_rate_cm3_molecule_s,formal_WL_relative_SE']
    for j, temperature in enumerate(temperatures):
        lines.append(f"{temperature:g},{reference['formal_completed_rate'][j]:.12e},"
            f"{reference['formal_invalid_sector_rate'][j]:.12e},"
            f"{100*reference['formal_invalid_sector_fraction'][j]:.12e},"
            f"{output['frozen_WL']['formal_completed_rate'][j]:.12e},"
            f"{output['frozen_WL']['relative_standard_error'][j]:.12e}")
    TARGET.with_suffix('.csv').write_text('\n'.join(lines)+'\n')
    print('FINAL', json.dumps(serial(output['frozen_WL'])), flush=True)
    return output


if __name__ == '__main__':
    run()
