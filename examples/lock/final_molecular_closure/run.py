#!/usr/bin/env python3
"""Bounded final molecular qualification; reuse the general native fit engine."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import replace
import csv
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
from matrix_rovib.spin_prediction_uncertainty import spin_fit_information,spin_prediction_uncertainty  # noqa: E402
from matrix_rovib.fit_convergence import assess_statistical_convergence  # noqa: E402


def dump(path,payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(out):
    config=json.loads(Path(__file__).with_name('config.json').read_text())
    directory=ROOT/config['source_directory'];start=ROOT/config['starting_checkpoint']
    previous=json.loads(start.read_text());seed=json.loads((directory/'qm_seed.json').read_text())
    for name,sha in previous['inputs'].items():
        if digest(directory/name)!=sha:raise ValueError('source input differs from resumed checkpoint: '+name)
    example=runpy.run_path(str(directory/'run.py'))
    request=deepcopy(previous['request'])
    x0=np.array([r['value'] for r in previous['fit']['variables']])
    for row,value in zip(request['variables'],x0,strict=True):
        row['initial']=float(value);row.pop('prior',None)
    request['lam_states']=config['lam_states'];request['levels_per_j']=None
    request['options'].update(method='trust_region',max_nfev=config['maximum_fit_evaluations'],
        convergence={'mode':'statistical','joint_tolerance':config['stationarity_joint_tolerance'],
                     'line_tolerance':config['stationarity_line_tolerance_sigma']},
        checkpoint_path=str(out/'checkpoint.json'),linearization_path=str(out/'linearization.npz'),
        workers=config['workers'],jacobian_workers=config['workers'],tracking='overlap')
    def surface(grid):
        s,_=example['_surface_and_variables'](seed,grid)
        return replace(s,lam_quartic_kinetic_MHz=None,p2_rotational_metric_MHz=None,
                       p_rotational_cubic_MHz=None,sextic_distortion_MHz=None)
    base=surface(config['grid_size'])
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'request.json',request)
    t=time.monotonic()
    result=fit_lam_assigned_spectrum(base,request).to_dict()
    fit_seconds=time.monotonic()-t;dump(out/'fit.json',result)
    x=np.array([r['value'] for r in result['variables']])
    restart=deepcopy(request)
    for row,value in zip(restart['variables'],x,strict=True):row['initial']=float(value)
    dump(out/'restart.json',restart)
    # The backend exposes the same physical predictor with every row retained
    # for diagnostics. It does not optimize or use holdout rows in the fit.
    context=_backend(base,restart)
    final=np.asarray(context['predict'](x)[0]);physical_jac=context['jac'](x)[:len(final)]
    qm_request=deepcopy(restart)
    for row in qm_request['variables']:row['initial']=1.
    qm_context=_backend(base,qm_request)
    initial=np.asarray(qm_context['predict'](np.ones(len(x)))[0])
    observations=request['observations'];observed=np.array([r['frequency_MHz'] for r in observations])
    sigma=np.array([r['uncertainty_MHz'] for r in observations]);training=np.array([r['role']=='training' for r in observations])
    reference_request=deepcopy(restart);reference_request['lam_states']=config['reference_lam_states']
    reference=_backend(surface(config['reference_grid_size']),reference_request)
    full=np.asarray(reference['predict'](x)[0]);delta=full-final
    reduced_request=deepcopy(restart);reduced_request['lam_states']=9
    reduced=_backend(base,reduced_request)
    legacy=np.asarray(reduced['predict'](x)[0])
    # Replay the serialized restart, independently rebuilding all states.
    replay_request=json.loads((out/'restart.json').read_text())
    replay_context=_backend(base,replay_request)
    replay=np.asarray(replay_context['predict'](x)[0])
    replay_error=float(np.max(abs(replay-final)))
    # The fit linearization retains exactly training data then QM rows.
    linear=np.load(out/'linearization.npz')
    stationarity=assess_statistical_convergence(linear['residual'],linear['jacobian'],x,
        linear['lower'],linear['upper'],data_count=int(training.sum()),
        joint_tolerance=config['stationarity_joint_tolerance'],line_tolerance=config['stationarity_line_tolerance_sigma'])
    lo=np.asarray(linear['lower']);hi=np.asarray(linear['upper']);scales=np.asarray(linear['scales'])
    active=(abs(x-lo)<=1e-7*np.maximum(1.,abs(lo)))|(abs(x-hi)<=1e-7*np.maximum(1.,abs(hi)))
    free=np.flatnonzero(~active)
    qm_jac=np.asarray(linear['jacobian'])[training.sum():]
    info=spin_fit_information(physical_jac[training][:,free]/sigma[training,None],qm_jac[:,free],parameter_scales=scales[free])
    uncertainty=spin_prediction_uncertainty(final,physical_jac[:,free],info,
        numerical_comparisons={'joint_48_to_72_grid_and_full_LAM':delta},observable_units=['MHz']*len(final))
    uncertainty['conditioning']='parameters at active bounds fixed; local free-direction covariance; QC model discrepancy uncalibrated'
    dump(out/'prediction_uncertainty.json',uncertainty);dump(out/'information.json',info)
    def metrics(values,mask):
        r=values[mask]-observed[mask]
        return dict(count=int(mask.sum()),rms_MHz=float(np.sqrt(np.mean(r*r))),maximum_MHz=float(np.max(abs(r))))
    before={'training':metrics(initial,training),'validation':metrics(initial,~training)}
    after={'training':metrics(final,training),'validation':metrics(final,~training)}
    reference_metrics={'training':metrics(full,training),'validation':metrics(full,~training)}
    names=[r['name'] for r in request['variables']]
    physical_scales=[seed['rotational_MHz'][a] for a in 'ABC']+[seed['torsion']['F_MHz'],
        seed['torsion']['rho']*np.cos(np.deg2rad(seed['torsion']['axis_angle_a_degree'])),
        seed['torsion']['V3_cm-1'],seed['torsion']['V6_cm-1']]
    units=['MHz']*4+['dimensionless','cm-1','cm-1']
    table=[]
    for i,(name,unit,scale) in enumerate(zip(names,units,physical_scales,strict=True)):
        table.append(dict(name=name,unit=unit,QM_initial=float(scale),fitted=float(scale*x[i]),
            fitted_scale=float(x[i]),QM_displacement_sigma=float((x[i]-1)/next(p['sigma'] for p in result['predicates'] if p['path']==request['variables'][i]['path'])),
            active_bound=bool(active[i]),qm_variance_fraction=None if active[i] else info['qm_variance_fraction'][list(free).index(i)]))
    with (out/'parameters.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    with (out/'residuals.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['label','role','observed_MHz','QM_MHz','fitted_MHz','full_reference_MHz','residual_MHz','numerical_change_MHz','conditional_sigma_MHz'])
        for i,row in enumerate(observations):writer.writerow([row['label'],row['role'],observed[i],initial[i],final[i],full[i],final[i]-observed[i],delta[i],uncertainty['standard_uncertainty'][i]])
    improved=after['training']['rms_MHz']<before['training']['rms_MHz'] and after['validation']['rms_MHz']<before['validation']['rms_MHz']
    numerical=bool(np.max(abs(delta))<=config['numerical_frequency_budget_MHz'])
    measurement=bool(result['metrics']['data_chi_square']<=training.sum())
    passed=bool(result['success'] and stationarity['converged'] and improved and numerical and replay_error<=1e-6)
    evidence=dict(schema=config['schema'],molecule=config['molecule'],status='qualified_exploratory_model' if passed else 'qualification_incomplete',
        fit_success=result['success'],stationarity=stationarity,QM=before,fitted=after,full_reference=reference_metrics,
        improves_training_and_unseen_lines=bool(improved),measurement_accuracy_reproduced=measurement,
        numerical_qualified=numerical,maximum_joint_refinement_MHz=float(np.max(abs(delta))),
        numerical_budget_MHz=config['numerical_frequency_budget_MHz'],
        maximum_legacy_9_state_difference_MHz=float(np.max(abs(legacy-final))),legacy_9_state_contraction_adopted=False,
        restart_replay_maximum_MHz=replay_error,fit_seconds=fit_seconds,fit_evaluations=max((r['evaluation'] for r in result['optimizer']['iteration_trace']),default=1),
        preliminary_resume_evaluations=config['preliminary_resume_evaluations'],maximum_total_fit_evaluations=30,
        parameters=table,active_bound_parameters=[names[i] for i in np.flatnonzero(active)],
        free_covariance_parameter_names=[names[i] for i in free],
        data_rank=result['metrics']['data_rank'],augmented_rank=result['metrics']['augmented_rank'],
        QM_information_rows=int(len(qm_jac)),duplicated_variable_priors_removed=True,
        experimental_intensities_available=False,new_QM_jobs=0,
        minimum_tracking_overlap=result['tracking_diagnostics'].get('minimum_principal_overlap'),
        validation_roles_sha256=hashlib.sha256(json.dumps([(r['label'],r['role']) for r in observations]).encode()).hexdigest(),
        geometry_scope='published QM inertia constants and internal-axis direction; no new Cartesian geometry reconstruction',
        uncertainty_scope=uncertainty['conditioning'],
        scope='bounded one-top QM-seeded frequency refinement; not BELGI equivalence, independent model-error calibration, or experimental intensity validation',
        input_sha256={str((directory/n).relative_to(ROOT)):digest(directory/n) for n in previous['inputs']},
        starting_checkpoint_sha256=digest(start),config_sha256=digest(Path(__file__).with_name('config.json')))
    intervals=uncertainty['conditional_95_percent_intervals']
    covered=sum(int(intervals[i][0]<=observed[i]<=intervals[i][1]) for i in np.flatnonzero(~training) if intervals[i] is not None)
    evidence['conditional_validation_interval_coverage']=dict(covered=covered,count=int((~training).sum()),
        model_discrepancy_calibrated=False,interpretation='conditional local parameter intervals do not cover missing physical-model error')
    dump(out/'report.json',evidence)
    print(json.dumps({key:evidence[key] for key in ['status','fit_evaluations','stationarity','QM','fitted','maximum_joint_refinement_MHz','maximum_legacy_9_state_difference_MHz','active_bound_parameters']},indent=2),flush=True)
    return passed


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    with threadpool_limits(limits=1):passed=run(args.out.resolve())
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
