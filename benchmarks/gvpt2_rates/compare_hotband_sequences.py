"""Compare assigned experimental hot-band spacings with a saved full modal field.

Assignments, measured spacings and source identities belong to input data.
The solver, resonance expansion and property contractions are molecule-general.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
from scipy.constants import h, c, k
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result, solve_sonic_gvpt2_adaptive
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.gvpt2_rates import GVPT2RateReference, gvpt2_rate_reference


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {'complex_value': [value.real,value.imag]}
    raise TypeError(type(value).__name__)


def decode(value):
    return complex(*value['complex_value']) if set(value) == {'complex_value'} else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=Path, required=True)
    parser.add_argument('--assignments', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--energy-tolerance-cm', type=float, default=.01)
    parser.add_argument('--max-states', type=int, default=2048)
    parser.add_argument('--max-expansions', type=int, default=5)
    parser.add_argument('--skip-rates', action='store_true')
    parser.add_argument('--max-quanta', type=int, default=3)
    parser.add_argument('--fermi-window-cm', type=float, default=200.)
    parser.add_argument('--dd-window-cm', type=float, default=100.)
    parser.add_argument('--martin-threshold-cm', type=float, default=1.)
    args = parser.parse_args()
    started = perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(args.field)
    assignments = json.loads(args.assignments.read_text())
    field = SonicVPT2Input(*(data[k] for k in ('f2','f3','f4','g0','g1','g2')), 0.,
                            quartic_coverage=assignments['quartic_coverage'])
    modes = len(data['frequencies_cm'])
    vectors = {}
    for label, index in assignments['modes_one_based'].items():
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= modes:
            raise ValueError('one-based assigned mode indices required')
        n = np.zeros(modes, int)
        n[index-1] = 1
        vectors[label] = n
    seeds = set()
    for case in assignments['sequences']:
        a, b = vectors[case['carrier']], vectors[case['spectator']]
        seeds.update((tuple(a), tuple(b), tuple(a+b)))
    controls = dict(energy_tolerance_cm=args.energy_tolerance_cm, stable_expansions=1,
        max_expansions=args.max_expansions, max_states=args.max_states,
        resonance_policy='gdv', max_total_quanta=args.max_quanta,
        max_mode_quanta=args.max_quanta, fermi_window_cm=args.fermi_window_cm,
        dd_window_cm=args.dd_window_cm, martin_threshold_cm=args.martin_threshold_cm)
    identity = dict(field_sha256=hashlib.sha256(args.field.read_bytes()).hexdigest(),
        assignments_sha256=hashlib.sha256(args.assignments.read_bytes()).hexdigest(),
        solver_sha256=hashlib.sha256((CODE/'packages/matrix-trinity/src/matrix_trinity/curvilinear_vpt2.py').read_bytes()).hexdigest(),
        controls=controls)
    checkpoint = out/'gvpt2_checkpoint.json'
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(),object_hook=decode)
        cached_identity = dict(cached['identity'])
        # Older checkpoints used these same solver defaults implicitly.
        cached_identity['controls'] = dict(fermi_window_cm=200., dd_window_cm=100.,
            martin_threshold_cm=1., **cached_identity['controls']) if not any(
                key in cached_identity['controls'] for key in
                ('fermi_window_cm','dd_window_cm','martin_threshold_cm')) else cached_identity['controls']
        if cached_identity != identity:
            raise ValueError('cached GVPT2 field, assignments or controls differ')
        values = cached['result']
        for key in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):
            values[key] = np.asarray(values[key])
        values['states'] = tuple(tuple(row) for row in values['states'])
        values['blocks'] = tuple(values['blocks'])
        values['resonances'] = tuple(values['resonances'])
        result = SonicGVPT2Result(**values)
        print('Resuming saved GVPT2 state and polyads',flush=True)
    else:
        print('Adaptive GVPT2:', modes, 'modes;',len(seeds),'target states',flush=True)
        result = solve_sonic_gvpt2_adaptive(field, seed_states=tuple(sorted(seeds)), **controls)
        checkpoint.write_text(json.dumps(dict(identity=identity,result=asdict(result)),default=encode,allow_nan=False)+'\n')
    print('Converged energy targets:',len(result.states),'states;',round(perf_counter()-started,2),'s',flush=True)
    index = {state: i for i, state in enumerate(result.states)}
    e = result.energies_cm
    ground = index[(0,)*modes]
    rows, pairs = [], []
    for case in assignments['sequences']:
        a, b = vectors[case['carrier']], vectors[case['spectator']]
        ia, ib, upper = index[tuple(a)], index[tuple(b)], index[tuple(a+b)]
        carrier = float(e[ia]-e[ground])
        hot = float(e[upper]-e[ib])
        spacing = hot-carrier
        rows.append(dict(label=case['label'], carrier=case['carrier'], spectator=case['spectator'],
            carrier_cm=carrier, hot_transition_cm=hot, spacing_cm=spacing,
            experimental_spacing_cm=case['experimental_spacing_cm'],
            spacing_error_cm=spacing-case['experimental_spacing_cm'],
            spectator_energy_cm=float(e[ib]-e[ground]),
            experimental_carrier_cm=case['experimental_carrier_cm'],
            carrier_error_cm=carrier-case['experimental_carrier_cm']))
        pairs.extend(((ia, ground), (upper, ib)))
    pairs = np.asarray(pairs, int)
    # Repeated carriers share the same cold reference edge.
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    if not args.skip_rates:
        if not all(k in data for k in ('d1','d2','d3')):
            raise ValueError('saved dipole derivatives required or select --skip-rates')
        print('Contracting',len(unique),'selected transition moments',flush=True)
        rate_path = out/'selected_rate_reference.json'
        if rate_path.exists():
            reference = GVPT2RateReference.load(rate_path)
            if (reference.coordinate_id != 'saved-modal-field:'+identity['field_sha256']
                    or reference.provenance.get('assignments') != assignments
                    or not np.array_equal(reference.occupations,np.asarray(result.states))
                    or not np.array_equal(reference.energies_cm,e)
                    or not np.array_equal(reference.pairs,unique)):
                raise ValueError('cached transition reference differs from current states/field')
            print('Reusing saved transition contractions',flush=True)
        else:
            reference = gvpt2_rate_reference(result, field,
                SonicPropertyDerivatives(data['d1'],data['d2'],data['d3']), unique,
                coordinate_id='saved-modal-field:'+identity['field_sha256'],
                allowed=np.ones(len(unique),bool), provenance=dict(assignments=assignments,
                    metric_derivatives_retained=True, reference_space='adaptive selected energy targets'))
            reference.save(rate_path)
        for i, row in enumerate(rows):
            cold_rate, hot_rate = reference.rates_s_inverse[inverse[2*i:2*i+2]]
            row.update(cold_A_s_inverse=float(cold_rate), hot_A_s_inverse=float(hot_rate))
            row['intrinsic_strength_ratio_hot_over_cold'] = float(hot_rate/cold_rate*(row['carrier_cm']/row['hot_transition_cm'])**3) if cold_rate else None
            temperature = float(assignments['temperature_K'])
            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError('positive finite absorption temperature required')
            beta = h*c*100/(k*temperature)
            row['temperature_K'] = temperature
            row['net_absorption_area_ratio_hot_over_cold'] = (
                float(hot_rate/cold_rate*(row['carrier_cm']/row['hot_transition_cm'])**2
                    *np.exp(-beta*row['spectator_energy_cm'])
                    *np.expm1(-beta*row['hot_transition_cm'])/np.expm1(-beta*row['carrier_cm']))
                if cold_rate else None)
    errors = np.array([row['spacing_error_cm'] for row in rows])
    report = dict(schema='matrix.trinity.assigned-hotband-comparison.v1', input=assignments,
        sequences=rows, spacing_rmse_cm=float(np.sqrt(np.mean(errors**2))),
        spacing_mean_absolute_error_cm=float(abs(errors).mean()),
        energy_targets_tolerance_cm=args.energy_tolerance_cm, energy_states=len(result.states),
        diagnostics=result.diagnostics, seconds=perf_counter()-started,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.field,args.assignments,Path(__file__))},
        scope='Assigned measured spacings versus direct adaptive GVPT2 differences. Full modal tensors and metric retained. No empirical carrier shift or parameter fit. Rate convergence is separate from energy-target convergence.')
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=encode)+'\n')
    np.savez_compressed(out/'selected_energies.npz', states=np.array(result.states), energies_cm=e,
                        deperturbed_cm=result.deperturbed_cm, frequencies_cm=result.frequencies_cm)
    print(json.dumps(dict(rows=rows,spacing_rmse_cm=report['spacing_rmse_cm'],seconds=report['seconds']),indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
