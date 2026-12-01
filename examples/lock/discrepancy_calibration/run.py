#!/usr/bin/env python3
"""Three bounded molecular refits separating fit, calibration and block testing."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_rovib import fit_lam_assigned_spectrum  # noqa: E402
from matrix_rovib.lam_global_fit import _backend  # noqa: E402
from matrix_rovib.spin_prediction_uncertainty import spin_fit_information  # noqa: E402
from matrix_rovib.spectral_discrepancy_intervals import spectral_discrepancy_intervals,spectroscopic_discrepancy_features  # noqa: E402


def dump(path,payload):path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


def run(out):
    config=json.loads(Path(__file__).with_name('config.json').read_text())
    source=ROOT/config['frozen_evidence'];original=json.loads((source/'request.json').read_text())
    observation=original['observations'];n=len(observation)
    previous=np.array([i for i,o in enumerate(observation) if o['role']=='validation'],int)
    eligible=np.array([i for i,o in enumerate(observation) if o['role']=='training'],int)
    descriptors=spectroscopic_discrepancy_features(observation);keys=descriptors['block_keys']
    labels=sorted(set(keys[eligible]),key=lambda b:float(b.split('=')[1]))
    # Persist all splits before fitting or reading any residuals.
    plans=[]
    for fold in range(config['folds']):
        test_blocks=labels[fold::3];cal_blocks=labels[(fold+1)%3::3];fit_blocks=labels[(fold+2)%3::3]
        ids=lambda blocks:[int(i) for i in eligible if keys[i] in blocks]
        plans.append(dict(fold=fold,physical_fit=ids(fit_blocks),calibration=ids(cal_blocks),validation=ids(test_blocks)))
    out.mkdir(parents=True,exist_ok=True);dump(out/'plan.json',dict(config=config,folds=plans,previously_examined_indices=previous.tolist()))
    qmdir=ROOT/'examples/lock/qm_seeded_refinement';example=runpy.run_path(str(qmdir/'run.py'))
    seed=json.loads((qmdir/'qm_seed.json').read_text())
    from dataclasses import replace
    surface,_=example['_surface_and_variables'](seed,48)
    surface=replace(surface,lam_quartic_kinetic_MHz=None,p2_rotational_metric_MHz=None,p_rotational_cubic_MHz=None,sextic_distortion_MHz=None)
    reports=[]
    for split in plans:
        directory=out/f"fold_{split['fold']}";directory.mkdir(exist_ok=True)
        request=deepcopy(original)
        for variable in request['variables']:variable['initial']=1.
        for i,row in enumerate(request['observations']):row['role']='training' if i in split['physical_fit'] else 'validation'
        request['options'].update(max_nfev=config['maximum_fit_evaluations_per_fold'],workers=1,jacobian_workers=1,
            checkpoint_path=str(directory/'checkpoint.json'),linearization_path=str(directory/'linearization.npz'))
        dump(directory/'request.json',request)
        started=time.monotonic();fit=fit_lam_assigned_spectrum(surface,request).to_dict();seconds=time.monotonic()-started
        dump(directory/'fit.json',fit)
        count=max((r['evaluation'] for r in fit['optimizer']['iteration_trace']),default=1)
        summary=dict(split,fit_success=fit['success'],fit_evaluations=count,fit_seconds=seconds,convergence=fit.get('convergence'))
        print(f"fold {split['fold']}: fit={fit['success']}, {count} evaluations, {seconds:.2f} s",flush=True)
        if not fit['success']:
            summary['status']='physical_fit_not_qualified';reports.append(summary);continue
        checkpoint=json.loads((directory/'checkpoint.json').read_text())
        diagnostic=deepcopy(request);diagnostic['observations']=checkpoint['observations']
        x=np.array([v['value'] for v in fit['variables']])
        for row,value in zip(diagnostic['variables'],x,strict=True):row['initial']=float(value)
        context=_backend(surface,diagnostic);pred=context['predict'](x)[0];jac=context['jac'](x)[:n]
        np.testing.assert_allclose(pred,[r['calculated_MHz'] for r in fit['comparisons']],atol=1e-6,rtol=0.)
        linear=np.load(directory/'linearization.npz');lo=linear['lower'];hi=linear['upper'];scale=linear['scales']
        active=(abs(x-lo)<=1e-7*np.maximum(1.,abs(lo)))|(abs(x-hi)<=1e-7*np.maximum(1.,abs(hi)))
        free=np.flatnonzero(~active);physical=np.array(split['physical_fit'],int)
        sigma=np.array([o['uncertainty_MHz'] for o in observation])
        info=spin_fit_information(jac[physical][:,free]/sigma[physical,None],linear['jacobian'][len(physical):,free],parameter_scales=scale[free])
        known=np.diag(sigma*sigma)+jac[:,free]@np.asarray(info['covariance'])@jac[:,free].T
        residual=np.asarray(pred)-np.array([o['frequency_MHz'] for o in observation])
        np.savez_compressed(directory/'calibration_inputs.npz',features=descriptors['features'],residuals=residual,
            known_covariance=known,predictions=pred,training=np.array(split['physical_fit'],int),
            calibration=np.array(split['calibration'],int),validation=np.array(split['validation'],int),
            block_keys=keys,groups=descriptors['groups'],feature_names=np.array(descriptors['feature_names']))
        discrepancy=spectral_discrepancy_intervals(descriptors['features'],residual,known,pred,
            calibration_indices=split['calibration'],validation_indices=split['validation'],training_indices=split['physical_fit'],
            block_keys=keys,groups=descriptors['groups'],feature_names=descriptors['feature_names'],
            confidence=config['confidence'],validation_status=config['validation_status'])
        intervals=np.array(discrepancy['conditional_intervals_MHz']);observed=np.array([o['frequency_MHz'] for o in observation])
        covered=(observed>=intervals[:,0])&(observed<=intervals[:,1]);support=np.array(discrepancy['supported_predictions'])
        retrospective=dict(count=len(previous),covered=int(covered[previous].sum()),supported_count=int(support[previous].sum()),
            interpretation='previously examined 19 rows; retrospective and correlated across folds; not 57 new tests')
        summary.update(status='calibrated_retrospective_diagnostic',active_bound_parameters=[request['variables'][i]['name'] for i in np.flatnonzero(active)],
            original_19_retrospective=retrospective,discrepancy=discrepancy,
            known_covariance_scope='experimental noise plus local free-direction covariance, conditional on active bounds; interpreted only outside the physical-fit rows; no residual variance rescaling',
            physical_parameters_unchanged_by_calibration=True)
        dump(directory/'information.json',info);dump(directory/'report.json',summary);reports.append(summary)
    report=dict(schema=config['schema'],config=config,folds=reports,
        all_physical_fits_converged=all(r['fit_success'] for r in reports),
        actual_fit_evaluations=sum(r['fit_evaluations'] for r in reports),maximum_fit_evaluations=config['maximum_total_fit_evaluations'],
        source_configuration_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(Path(__file__).with_name('config.json').read_bytes()).hexdigest(),
        new_QM_jobs=0,previous_freeze_modified=False,coverage_guaranteed=False,
        conclusion='conditional discrepancy diagnostics and extrapolation flags; finite independent-block coverage requires adequate independent calibration blocks; no new blind validation')
    dump(out/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    with threadpool_limits(limits=1):report=run(args.out.resolve())
    print(json.dumps({k:report[k] for k in ['all_physical_fits_converged','actual_fit_evaluations','maximum_fit_evaluations','conclusion']},indent=2))
    return 0 if report['all_physical_fits_converged'] else 1


if __name__=='__main__':raise SystemExit(main())
