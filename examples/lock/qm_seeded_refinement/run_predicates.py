#!/usr/bin/env python3
"""Reproducible QM prediction and seven-parameter experimental predicate fit.

Uses the public 2-methylfuran data already frozen with primary-source hashes.
This qualifies the general fit route; it is not a two-top PI validation.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(path) for path in (ROOT/'packages').glob('*/src')]

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import build_qm_seeded_lam_request, fit_lam_assigned_spectrum, read_qm_seed


def build_report(workers=2, max_nfev=300, resume=None):
    directory = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('lock_qm_example',directory/'run.py')
    example = importlib.util.module_from_spec(spec); spec.loader.exec_module(example)
    seed = read_qm_seed(directory/'qm_predicates_seed.json')
    data = json.loads((directory/'qm_predicate_observations.json').read_text())
    request = build_qm_seeded_lam_request(seed,data['observations'],lam_states=9,validation_fraction=.25,workers=workers)
    previous = json.loads(Path(resume).read_text()) if resume is not None else None
    if previous is not None:
        if previous['inputs'] != {name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in previous['inputs']}:
            raise ValueError("cannot resume after a source input changed")
        fitted_values = {row['path']:row['value'] for row in previous['fit']['variables']}
        for row in request['variables']:
            row['initial'] = fitted_values[row['path']]
    request['levels_per_j'] = 70
    request['options'].update(max_nfev=max_nfev,assembly_backend='compiled',diagonalizer_backend='scipy',loss='linear')
    baseline,_ = example._surface_and_variables(json.loads((directory/'qm_seed.json').read_text()),48)
    # This run refines the seven declared core parameters. Other optional
    # operator templates in the extended example are absent, not unit-valued.
    baseline = replace(baseline,lam_quartic_kinetic_MHz=None,p2_rotational_metric_MHz=None,
                       p_rotational_cubic_MHz=None,sextic_distortion_MHz=None)
    from matrix_rovib.lam_fit import _lam_variable, _apply_lam_variables
    variables = tuple(_lam_variable(row, baseline, i) for i,row in enumerate(request['variables']))
    start = _apply_lam_variables(baseline, variables, np.array([row['initial'] for row in variables]))
    with threadpool_limits(limits=1):
        before = time.perf_counter()
        predicted,_ = example._predict(start,request['observations'],workers=workers)
        prediction_seconds = time.perf_counter()-before
        print(f'QM prediction: {prediction_seconds:.3f} s; analytic Jacobian, {len(request["variables"])} variables',flush=True)
        if previous is not None:
            np.testing.assert_allclose(predicted,[row['calculated_MHz'] for row in previous['fit']['comparisons']],rtol=0,atol=2e-6)
        before = time.perf_counter()
        result = fit_lam_assigned_spectrum(baseline,request)
        seconds = time.perf_counter()-before
    observations = request['observations']
    residual = predicted-np.array([row['frequency_MHz'] for row in observations])
    training = np.array([row['role']=='training' for row in observations])
    fitted = result.to_dict()
    bound_contacts = []
    for variable, output in zip(request['variables'], fitted['variables'], strict=True):
        for side in ('lower', 'upper'):
            bound = variable.get(side)
            if bound is not None and abs(output['value']-bound) <= 1e-7*max(1.,abs(bound)):
                bound_contacts.append({'name':output['name'],'side':side,'bound':bound})
    return {
        'schema':'matrix.lock.qm_predicate_refinement_qualification.v1',
        'molecule':'2-methylfuran','method':seed['method'],
        'scope':'QM-seeded one-top fit with general predicates and deterministic held-out observations; independent of the two-top PI qualification',
        'qm_provenance':seed['provenance'],'experimental_provenance':data['source'],
        'inputs':{name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in
                  ('qm_seed.json','qm_predicates_seed.json','qm_predicate_observations.json')},
        'initial_training_rms_MHz':float(np.sqrt(np.mean(residual[training]**2))),
        'initial_validation_rms_MHz':float(np.sqrt(np.mean(residual[~training]**2))),
        'prediction_seconds':prediction_seconds,'fit_seconds':seconds,
        'request':request,'fit':fitted,
        'bound_contacts':bound_contacts,
        'training_weighted_rms':float(np.sqrt(fitted['metrics']['data_chi_square']/fitted['metrics']['training_count'])),
        'reproduces_experimental_uncertainty':fitted['metrics']['data_chi_square'] <= fitted['metrics']['training_count'],
        'resume_history': [] if previous is None else [*previous.get('resume_history',[]),
            {'status':previous['fit']['status'],'optimizer':previous['fit']['optimizer'],
             'fit_seconds':previous['fit_seconds'],'metrics':previous['fit']['metrics']}],
        'qm_training_rms_MHz':float(np.sqrt(np.mean(residual[training]**2))) if previous is None else previous['qm_training_rms_MHz'],
        'qm_validation_rms_MHz':float(np.sqrt(np.mean(residual[~training]**2))) if previous is None else previous['qm_validation_rms_MHz'],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--max-nfev',type=int,default=300)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    report=build_report(args.workers,args.max_nfev,args.resume)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['fit']['status'],'seconds':report['fit_seconds'],
                      'initial_rms_MHz':report['initial_training_rms_MHz'],
                      'final':report['fit']['metrics']},indent=2))
    return int(not report['fit']['success'])


if __name__=='__main__':
    raise SystemExit(main())
