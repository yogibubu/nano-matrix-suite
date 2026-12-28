"""Explore an occupation-only 20-to-30 percent crossover.

Indole fixes the upper calibration anchor, and the benchmark determines the
power in b(D)=.20+.10*min(1,(D/Dstar)**p). One ensemble-average descriptor and
one common coefficient are used for each system/CAS. No DH data are read.
This is explicitly supervised calibration, not a first-principles derivation.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.optimize import minimize_scalar
from fit_static_occupation_law import read, sha, stats


def coefficient(d, anchor, power):
    return .20+.10*np.minimum(1., (np.asarray(d)/anchor)**power)


def optimize(d, anchor, base, response, target, weights):
    def objective(power):
        error = base+response*coefficient(d, anchor, power)-target
        return float(weights @ error**2)
    grid = np.geomspace(.1, 64., 2001)
    index = int(np.argmin([objective(p) for p in grid]))
    candidates = [(objective(grid[index]), grid[index])]
    if 0 < index < len(grid)-1:
        result = minimize_scalar(objective, bounds=(grid[index-1], grid[index+1]), method='bounded', options={'xatol':1e-10})
        assert result.success
        candidates.append((result.fun, result.x))
    return float(min(candidates)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    occ = read(args.data/'occupations.json')
    rows = read(args.data/'statewise_diagnostic_rejected.json')['rows']
    descriptors = {}
    for key, state in occ['states'].items():
        group = key.rsplit('/',1)[0]
        index = state['descriptor']
        values = {name:index[name] for name in ['I_ND', 'I_D', 'I_T', 'static_fraction']}
        occupations = np.asarray(index['spin_natural_occupations'])
        positive = occupations[(occupations>0)&(occupations<1)]
        values['entropy'] = float(-np.sum(positive*np.log(positive)+(1-positive)*np.log(1-positive)))
        for name, value in values.items():
            descriptors.setdefault(name, {}).setdefault(group, []).append(value)
    descriptors = {name:{g:float(np.mean(values)) for g,values in groups.items()} for name,groups in descriptors.items()}
    base = np.array([r['baseline_bos0_ev'] for r in rows])
    response = np.array([sum(r['response_ev']) for r in rows])
    target = np.array([r['target_ev'] for r in rows])
    weights = np.array([r['weight'] for r in rows])
    fits = []
    for name,groups in descriptors.items():
        anchor = groups['indole']
        d = np.array([groups[r['lower'].rsplit('/',1)[0]] for r in rows])
        power = optimize(d, anchor, base, response, target, weights)
        b = coefficient(d, anchor, power)
        prediction = base+response*b
        cv = np.empty(len(rows)); folds = []
        for group in sorted({r['group'] for r in rows}):
            keep = np.array([r['group'] != group for r in rows])
            fitted = optimize(d[keep], anchor, base[keep], response[keep], target[keep], weights[keep])
            cv[~keep] = base[~keep]+response[~keep]*coefficient(d[~keep], anchor, fitted)
            folds.append(dict(held_out=group, power=fitted))
        coefficients = {g:float(coefficient(value, anchor, power)) for g,value in groups.items()}
        np.testing.assert_allclose(coefficients['indole'], .30, rtol=0, atol=1e-14)
        fits.append(dict(descriptor=name, Dstar=anchor, power=power,
                         training_statistics=stats(prediction-target, weights),
                         conditional_leave_species_out_statistics=stats(cv-target, weights),
                         ensemble_coefficients=coefficients, folds=folds,
                         predictions=[dict(id=r['id'], common_b=float(bi), predicted_ev=float(v), error_ev=float(v-r['target_ev'])) for r,bi,v in zip(rows,b,prediction)]))
    out = dict(request=dict(driver_sha256=sha(Path(__file__)),
                            source_sha256={p.name:sha(p) for p in [args.data/'occupations.json',args.data/'statewise_diagnostic_rejected.json']},
                            law='b(D)=.20+.10*min(1,(D/Dstar)**p)',
                            ensemble='Equal-weight mean of individual state descriptors; one b per state set',
                            descriptor_candidates=['I_ND','I_D','I_T','static_fraction','entropy'],
                            power_search_interval=[.1,64.], HF_exchange=.20,CAS_parallel=.20,
                            anchor='Indole S0/Lb/La fixes Dstar and b=.30; not held out',
                            double_hybrid_data_used=False, orbital_optimization=False),
               host=platform.node(),descriptors=descriptors,fits=fits,
               limitation='Exploratory supervised descriptor/model comparison. Conditional CV does not include descriptor selection or indole-anchor selection. Extensive indices can spuriously classify larger or disconnected systems. No independent validation or nonempirical derivation.')
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    for f in fits:
        print(f['descriptor'],f['power'],f['training_statistics'],f['conditional_leave_species_out_statistics'],f['ensemble_coefficients'],flush=True)


if __name__ == '__main__':
    main()
