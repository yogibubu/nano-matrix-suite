"""Common-state occupation law constrained to b(indole)=0.30.

This explicitly uses indole as a calibration anchor, not a held-out test.
Only the remaining affine-law slope is optimized on the existing MC benchmark.
Double-hybrid data are not inputs. No orbitals or wavefunctions are changed.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from fit_static_occupation_law import read, sha, stats, EV


def fit_slope(x, y, weights, bounds):
    value = float((weights*x) @ y / ((weights*x) @ x))
    return float(np.clip(value, *bounds))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    occ = read(args.data/'occupations.json')
    prior = read(args.data/'common_law.json')
    diagnostics = read(args.data/'statewise_diagnostic_rejected.json')
    rows = diagnostics['rows']
    descriptors = prior['ensemble_descriptors']
    anchor_q = descriptors['indole']
    anchor_b = .30
    # b(q)=anchor_b+slope*(q-anchor_q); enforce 0<=b(0),b(1)<=1.
    intervals = [sorted([(0-anchor_b)/delta, (1-anchor_b)/delta])
                 for delta in [-anchor_q, 1-anchor_q]]
    bounds = (max(b[0] for b in intervals), min(b[1] for b in intervals))
    q = np.array([descriptors[r['lower'].rsplit('/', 1)[0]] for r in rows])
    response = np.array([sum(r['response_ev']) for r in rows])
    target = np.array([r['target_ev'] for r in rows])
    weights = np.array([r['weight'] for r in rows])
    baseline = np.array([r['baseline_bos0_ev'] for r in rows])
    base_anchor = baseline + anchor_b*response
    x = response*(q-anchor_q)
    slope = fit_slope(x, target-base_anchor, weights, bounds)
    predicted = base_anchor + x*slope
    cv = np.empty(len(rows))
    folds = []
    for group in sorted({r['group'] for r in rows}):
        keep = np.array([r['group'] != group for r in rows])
        fitted = fit_slope(x[keep], (target-base_anchor)[keep], weights[keep], bounds)
        cv[~keep] = base_anchor[~keep] + x[~keep]*fitted
        folds.append(dict(held_out=group, slope=fitted, indole_anchor_retained=True))
    low = anchor_b - slope*anchor_q
    high = anchor_b + slope*(1-anchor_q)
    coefficients = {g:float(anchor_b+slope*(value-anchor_q)) for g,value in descriptors.items()}
    np.testing.assert_allclose(coefficients['indole'], .30, rtol=0, atol=1e-14)
    assert 0 <= low <= 1 and 0 <= high <= 1
    energies = {}
    for name in ['S0', 'Lb', 'La']:
        r = occ['states']['indole/'+name]['energy_record']
        energies[name] = r['average20_energy'] + (anchor_b-.2)*(r['Kos']-r['Cos'])
    result = dict(
        request=dict(driver_sha256=sha(Path(__file__)),
                     source_sha256={p.name:sha(p) for p in [args.data/'occupations.json', args.data/'common_law.json', args.data/'statewise_diagnostic_rejected.json']},
                     law='b(q)=0.30+slope*(q-q_indole)',
                     constraint='User-requested common b=0.30 for the S0/Lb/La indole ensemble',
                     exchange=.20, CAS_parallel=.20,
                     fit='Weighted squared MC excitation errors, with fixed indole anchor; same benchmark weighting as common_law.json',
                     double_hybrid_data_used=False, orbital_optimization=False),
        host=platform.node(), anchor_q=anchor_q, anchor_b=anchor_b,
        b_at_q0=low, b_at_q1=high, slope=slope, slope_bounds=bounds,
        training_statistics=stats(predicted-target, weights),
        leave_species_out_statistics_conditional_on_indole_anchor=stats(cv-target, weights),
        constant_30_statistics=stats(base_anchor-target, weights),
        benchmark_only_occupation_law_statistics=prior['fits'][1]['training_statistics'],
        ensemble_coefficients=coefficients, folds=folds,
        predictions=[dict(id=r['id'], common_b=float(b), predicted_ev=float(v), error_ev=float(v-r['target_ev']))
                     for r,b,v in zip(rows, anchor_b+slope*(q-anchor_q), predicted)],
        indole_calibration_anchor=dict(common_b=anchor_b, Lb_ev=(energies['Lb']-energies['S0'])*EV,
                                      La_ev=(energies['La']-energies['S0'])*EV,
                                      gap_ev=(energies['La']-energies['Lb'])*EV),
        limitation='Indole is now part of calibration. This constrained affine diagnostic does not establish a first-principles or universal occupation-to-coefficient relation. Cross-validation is conditional on the retained indole anchor.')
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['b_at_q0', 'b_at_q1', 'slope', 'training_statistics', 'leave_species_out_statistics_conditional_on_indole_anchor', 'indole_calibration_anchor']}, indent=2))


if __name__ == '__main__':
    main()
