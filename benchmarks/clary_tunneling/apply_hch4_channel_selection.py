"""Apply the user-selected omission policy to the existing HCH4 rate trace.

All modes remain in the model. Frozen WL still walks the complete occupation
domain; the reactive observable of an omitted channel is zero, without
renormalizing the DOS. The same selection is prescribed for both requested
continuations. This script updates the canonical sum, not their missing tails.
"""
import hashlib
import json
import pickle
import time
from dataclasses import replace

import numpy as np
from scipy.constants import atomic_mass, h, k
from scipy.special import logsumexp

from audit_hch4_sctst_core import REFERENCE
from qualify_pas_hch4 import REPORT, MASSES, serial
from matrix_kinetics.occupation_selection import select_saddle_occupation_channels
from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau

SOURCE = REPORT/'hch4_invalid_core_flux.json'
TARGET = REPORT/'hch4_selected_channels.json'
POLICY = 'omit_nonpositive_saddle_slope'


def run():
    started = time.monotonic()
    source = json.loads(SOURCE.read_text())
    if not source['formal_numerical_checks_passed']:
        raise ValueError('source trace failed its numerical controls')
    packet = np.load(SOURCE.with_suffix('.npz'))
    states = packet['occupation_states']
    slopes = packet['B_cm']
    values = packet['formal_scaled_flux_weights']
    temperatures = packet['temperatures_K']
    beta = 1.438776877/temperatures
    selection = select_saddle_occupation_channels(states, slopes, invalid_channel_policy=POLICY)
    retained = selection['retained_mask']
    nf = pickle.loads(REFERENCE.read_bytes())
    energy = replace(transition_state_hdc_polynomial_energy(nf, 0.),
                     zero_point_cm=saddle_channel_ground_energy(nf, 0.))
    lookup = {tuple(n): i for i, n in enumerate(states)}
    reactant = json.loads((REPORT/'hch4_coupled_primary/reactant_statistical_qualification.json').read_text())
    mu = MASSES[-1]*MASSES[:5].sum()/MASSES.sum()*atomic_mass
    rotq = logsumexp(np.log(packet['TS_rotation_weights'])[None, :]
                    - beta[:, None]*packet['TS_rotation_energies_cm'], axis=1)
    prefactor = np.exp(np.log(k*temperatures/h)
        + 1.5*np.log(h*h/(2*np.pi*mu*k*temperatures))+np.log(1e6)+rotq
        - np.asarray(reactant['complete_rovibrational_log_partition'])
        - beta*source['energy_origin_cm'])
    controls = []
    for maximum in (3, 4, 5):
        explicit = states.sum(axis=1) <= maximum
        matched = matched_occupation_partition(energy, inverse_temperatures=beta,
                                              max_total_quanta=maximum)
        if matched['explicit_budget_limited']:
            raise MemoryError('native completion changed the occupation domain')
        ids = np.array([lookup[tuple(n)] for n in matched['tail_anchor_states']])
        gaps = np.where(np.isfinite(matched['tail_frequencies_cm']), matched['tail_frequencies_cm'], np.inf)
        factors = np.expm1(-np.log(-np.expm1(-beta[:, None, None]*gaps[None])).sum(axis=2)).T
        # Positive retained sums, not subtraction of two noisy partition sums.
        finite = values[explicit & retained].sum(axis=0)*prefactor
        tail = (values[ids[retained[ids]]]*factors[retained[ids]]).sum(axis=0)*prefactor
        controls.append(dict(maximum_total_quanta=maximum,
            retained_explicit_channels=int(sum(explicit & retained)),
            omitted_explicit_channels=int(sum(explicit & ~retained)),
            canonical_selected_rate=finite+tail, finite_rate=finite,
            infinite_retained_cone_rate=tail,
            infinite_retained_cone_rate_fraction=tail/(finite+tail)))

    tail = controls[-1]['infinite_retained_cone_rate']

    def selected_flux(rows):
        ids = np.array([lookup[tuple(row)] for row in rows])
        return values[ids]*retained[ids, None]

    sampling_controls = source['frozen_WL']['controls']
    sampled = sample_integer_windowed_wang_landau(energy.fundamentals_cm, energy.x_matrix_cm,
        inverse_temperatures=beta, observables={'selected_flux': selected_flux}, **sampling_controls)
    density = sampled.diagnostics['density_of_states_by_ladder']
    means = sampled.microcanonical_properties['selected_flux']['mean_by_ladder']
    if np.nanmax(abs(means.imag)) > 1e-12:
        raise ValueError('nonreal frozen observable')
    means = means.real.copy()
    ground = lookup[(0,)*states.shape[1]]
    means[:, 0] = values[ground]*retained[ground]
    if np.any((density > 1e-10) & ~np.all(np.isfinite(means), axis=2)):
        raise RuntimeError('unmeasured nonempty frozen bin')
    replicas = np.einsum('lb,lbt->lt', density, np.nan_to_num(means))*prefactor+tail
    exact = controls[-1]['canonical_selected_rate']
    baseline = np.asarray(source['occupation_domains'][-1]['formal_completed_rate'])
    changed = (exact/baseline-1)
    selection_summary = {key: value for key, value in selection.items()
        if key not in {'retained_mask', 'omitted_mask', 'retained_occupations',
                       'omitted_occupations', 'omitted_saddle_slopes_cm'}}
    selection_summary.update(retained_explicit_channels=int(sum(retained)),
        omitted_explicit_channels=int(sum(~retained)),
        complete_occupation_masks_artifact=TARGET.with_suffix('.npz').name)
    result = dict(schema='matrix.hch4.selected_occupation_channels.v1',
        user_decision='omit the channels with nonpositive reactive action slope at the saddle',
        invalid_channel_policy=POLICY, policy_required_for=['SCTST+Wagner', 'SCTST+SCT'],
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        source_coefficients_sha256=hashlib.sha256(SOURCE.with_suffix('.npz').read_bytes()).hexdigest(),
        occupation_selection=selection_summary, temperatures_K=temperatures,
        units='cm3 molecule^-1 s^-1', canonical_selected_rate=exact,
        relative_change_to_full_formal_trace=changed,
        omitted_formal_contribution_fraction=-changed,
        occupation_domain_controls=controls,
        selected_domain_4_to_5_relative_change=exact/controls[-2]['canonical_selected_rate']-1,
        frozen_WL=dict(converged=sampled.diagnostics['converged'],
            measurement_complete=sampled.diagnostics['measurement_complete'],
            energy_range_truncated=sampled.diagnostics['energy_range_truncated'],
            full_occupation_measure_retained=True, selected_weights_renormalized=False,
            canonical_selected_rate=replicas.mean(axis=0),
            relative_difference_to_exact_same_model=replicas.mean(axis=0)/exact-1,
            relative_standard_error=replicas.std(axis=0, ddof=1)/np.sqrt(len(replicas))/replicas.mean(axis=0)),
        occupation_tail_policy='omit an entire cone iff its fixed-action anchor is omitted; positive tail gaps are I-independent',
        same_selection_for_both_continuations=True,
        both_matched_rates_computed=False,
        finite_action_monotonicity_certified=False,
        omitted_physical_flux_rigorously_bounded=False,
        approximation_status='user-selected omission, supported by the preceding formal thermal-weight diagnostic',
        new_PES_evaluations=0, multidimensional_propagation_used=False,
        elapsed_seconds=time.monotonic()-started)
    result['selection_numerical_checks_passed'] = bool(
        result['frozen_WL']['converged'] and result['frozen_WL']['measurement_complete']
        and not result['frozen_WL']['energy_range_truncated']
        and max(abs(result['frozen_WL']['relative_difference_to_exact_same_model'])) < .02
        and max(result['frozen_WL']['relative_standard_error']) < .01
        and max(abs(result['selected_domain_4_to_5_relative_change'])) < .01)
    TARGET.write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(TARGET.with_suffix('.npz'), occupation_states=states,
        retained_mask=retained, omitted_mask=~retained, saddle_slopes_cm=slopes,
        WL_selected_rates=replicas)
    lines = ['T_K,canonical_selected_rate_cm3_molecule_s,relative_change,WL_rate_cm3_molecule_s,WL_relative_SE']
    for j, t in enumerate(temperatures):
        lines.append(f"{t:g},{exact[j]:.12e},{changed[j]:.12e},"
            f"{replicas[:, j].mean():.12e},{result['frozen_WL']['relative_standard_error'][j]:.12e}")
    TARGET.with_suffix('.csv').write_text('\n'.join(lines)+'\n')
    print(json.dumps(serial({key: value for key, value in result.items() if key != 'occupation_selection'}), indent=2))
    return result


if __name__ == '__main__':
    run()
