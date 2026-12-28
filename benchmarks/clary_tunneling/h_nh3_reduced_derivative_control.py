"""Retrospective P/A derivative-coverage control on the existing NH3 TS.

No new Hessian/gradient/PES acquisition. The full IRC and statistical measure
are retained. The control isolates reduced potential derivative coverage in
the saddle core; it does not validate a reduced acquisition end to end.
"""
from itertools import combinations
import hashlib
import json
import pickle
import time
import numpy as np
from complete_h_nh3_kinetics import OUT, ROOT, DEST, input_data, compute_spectra, complete_statistics, serial
from matrix_gf import pas_coverage_projection
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from hch4_statistical_fields import intrinsic_restriction
from produce_complete_h2co_constants import production_model


def run():
    start = time.perf_counter()
    d = input_data('H_NH3')
    path = DEST/'H_NH3/owner_aligned_fields/TS_field.npz'
    packet = dict(np.load(path))
    n = len(packet['hessian'])
    active = range(1, n)
    original_ground = anharmonic_zero_point_energy(intrinsic_restriction(packet, active))['zero_point_cm']
    frequencies = d['nf'].field.signed_frequencies_cm
    groups = []
    for i in active:
        group = next((g for g in groups if abs(frequencies[i]-frequencies[g[0]]) < .05), None)
        if group is None:
            groups.append([i])
        else:
            group.append(i)
    candidates = []
    for count in [0, 1, 2]:
        for primaries in combinations(active, count):
            if any(set(primaries) & set(g) and not set(g) <= set(primaries) for g in groups):
                continue
            auxiliary = sorted(set(active)-set(primaries))
            projected = pas_coverage_projection(packet['cubic'], packet['quartic'],
                reaction_mode=0, primary_modes=primaries, auxiliary_modes=auxiliary)
            reduced = dict(packet, cubic=projected['cubic'], quartic=projected['quartic'])
            ground = anharmonic_zero_point_energy(intrinsic_restriction(reduced, active))['zero_point_cm']
            candidates.append(dict(primary_transverse_modes=list(primaries), auxiliary_modes=auxiliary,
                                   ground_error_cm=ground-original_ground))
        if any(abs(r['ground_error_cm']) <= 10 for r in candidates):
            break
    passing = [r for r in candidates if abs(r['ground_error_cm']) <= 10]
    if not passing:
        raise ValueError('no candidate with at most two transverse primaries meets 10 cm-1')
    selected = min(passing, key=lambda r: (len(r['primary_transverse_modes']), abs(r['ground_error_cm'])))
    p = pas_coverage_projection(packet['cubic'], packet['quartic'], reaction_mode=0,
        primary_modes=selected['primary_transverse_modes'], auxiliary_modes=selected['auxiliary_modes'])
    reduced = dict(packet, cubic=p['cubic'], quartic=p['quartic'])
    field = intrinsic_restriction(reduced, range(n))
    modal = TransitionStateField.from_trinity(field, barrier_energy_cm=d['nf'].field.barrier_energy_cm,
                                            basis_id='H_NH3:retrospective_P_A_TS')
    nf = solve_transition_state_normal_form(modal, resonance_window_cm=100., maximum_terms=100000)
    A = production_model(nf, 0).energies(d['states'])
    minus = production_model(nf, -1).energies(d['states'])
    plus = production_model(nf, 1).energies(d['states'])
    B, C = (plus-minus)/2, (plus+minus)/2-A
    if np.any(B <= 0) or np.any(C <= 0):
        raise ValueError('reduced model invalidates an existing explicit channel')
    new = dict(d, nf=nf, model=production_model(nf, 0), A=A, B=B, C=C)
    energy, table, diagnostics = compute_spectra(new)
    # Compare only SCTST and our continuation. The original Wagner comparator
    # belongs to the unreduced core; it is not substituted for a reduced one.
    stats = complete_statistics(new, energy, table[:, [1, 3]], save_spectra=False)
    full = json.loads((OUT/'rates.json').read_text())
    baseline = np.asarray(full['raw_rates'])[[1, 3]]
    relative = stats['rates']/baseline-1
    result = dict(schema='matrix.h_nh3.retrospective_pas.v1', temperatures_K=d['T'],
        primary_modes_total=[0, *selected['primary_transverse_modes']],
        primary_transverse_frequencies_cm=frequencies[selected['primary_transverse_modes']],
        auxiliary_modes=selected['auxiliary_modes'], spectator_modes=[],
        candidates=candidates, threshold_cm=10., selected_ground_error_cm=selected['ground_error_cm'],
        full_transverse_ground_cm=original_ground, names=['SCTST', 'SCTST+SCT'],
        rates=stats['rates'], full_rates=baseline, relative_rate_change=relative,
        potential_coverage='native pas_coverage_projection including mixed auxiliary semidiagonal energy extension',
        kinetic_metric='full archived metric derivatives retained in both models',
        path='full archived IRC channel fields retained; only saddle potential coverage changes',
        acquisition_independently_validated=False, classification_is_retrospective=True,
        full_dimension_retained=True, new_PES_or_QM_or_DVR_observations=0,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [path, OUT/'rates.json',
                                 ROOT/'benchmarks/clary_tunneling/h_nh3_reduced_derivative_control.py',
                                 ROOT/'packages/matrix-gf/src/matrix_gf/pas_reduction.py']},
        elapsed_seconds=time.perf_counter()-start, diagnostics=diagnostics)
    (OUT/'reduced_derivative_control.json').write_text(json.dumps(serial(result), indent=2, allow_nan=False)+'\n')
    (OUT/'reduced_TS_normal_form.pickle').write_bytes(pickle.dumps(nf))
    print('PRIMARY', result['primary_modes_total'], 'ZPE ERROR', selected['ground_error_cm'], flush=True)
    print('RELATIVE RATE CHANGES', relative, 'SECONDS', result['elapsed_seconds'], flush=True)
    return result


if __name__ == '__main__':
    run()
