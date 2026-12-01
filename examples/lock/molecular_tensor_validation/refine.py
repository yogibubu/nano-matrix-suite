"""Fixed-model molecular sensitivity to explicitly assumed QM correlations.

No experimental residual sets a prior width or correlation. Restart from the
last accepted seven-parameter fit, retaining its frozen blind partition.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import fit_lam_assigned_spectrum
from matrix_rovib.lam_fit import _lam_variable,_apply_lam_variables

ROOT=Path(__file__).resolve().parents[3]


def run(out):
    source=ROOT/'docs/reports/lock_qm_predicate_refinement_20261017.json'
    previous=json.loads(source.read_text())
    directory=ROOT/'examples/lock/qm_seeded_refinement'
    spec=importlib.util.spec_from_file_location('molecular_qm_seed_example',directory/'run.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    seed=json.loads((directory/'qm_seed.json').read_text())
    surface,_=module._surface_and_variables(seed,48)
    surface=replace(surface,lam_quartic_kinetic_MHz=None,p2_rotational_metric_MHz=None,
        p_rotational_cubic_MHz=None,sextic_distortion_MHz=None)
    request=deepcopy(previous['request'])
    accepted={row['path']:row['value'] for row in previous['fit']['variables']}
    for variable in request['variables']:
        variable['initial']=accepted[variable['path']]
        # Same theoretical source enters once, through the covariance payload.
        variable.pop('prior',None)
    request.pop('prior_covariance',None)
    request['options'].update(max_nfev=300,workers=1,jacobian_workers=1,block_workers=1)
    raw=deepcopy(request);raw['variables']=[];raw['predicates']=[]
    raw.pop('predicate_covariance',None)
    variables=tuple(_lam_variable(v,surface,k) for k,v in enumerate(request['variables']))
    theoretical=_apply_lam_variables(surface,variables,np.ones(len(variables)))
    with threadpool_limits(limits=1):
        qm,_=module._predict(theoretical,raw['observations'],workers=1)
    observed=np.array([r['frequency_MHz'] for r in request['observations']])
    training=np.array([r['role']=='training' for r in request['observations']])
    predicates=request['predicates'];sigmas=np.array([r['sigma'] for r in predicates])
    # An auditable sensitivity hypothesis, not an inferred QC covariance:
    # shared structural fractional error among ABC, shared Fourier fit error V3/V6.
    correlation=np.eye(len(predicates))
    paths=[r['path'] for r in predicates]
    groups=[[i for i,p in enumerate(paths) if p.startswith(prefix)] for prefix in ('R.','potential.')]
    for group in groups:
        for i in group:
            for j in group:
                if i!=j:correlation[i,j]=.5
    scenarios=[('diagonal',0.,1.),('correlated',.5,1.),('correlated_half_width',.5,.5),('correlated_double_width',.5,2.)]
    reports=[]
    for name,rho,width in scenarios:
        local=deepcopy(request)
        corr=np.eye(len(predicates)) if rho==0 else correlation
        c=(sigmas*width)[:,None]*corr*(sigmas*width)[None,:]
        for row,sigma in zip(local['predicates'],sigmas*width,strict=True):row['sigma']=float(sigma)
        local['predicate_covariance']=c.tolist()
        start=time.perf_counter()
        with threadpool_limits(limits=1):result=fit_lam_assigned_spectrum(surface,local).payload
        seconds=time.perf_counter()-start
        values=np.array([r['calculated_MHz'] for r in result['comparisons']]);delta=values-observed
        contacts=[dict(path=v['path'],side=side,value=v['value']) for v,definition in
            zip(result['variables'],local['variables'],strict=True) for side in ('lower','upper')
            if side in definition and abs(v['value']-definition[side])<=1e-7*max(1.,abs(definition[side]))]
        record=dict(name=name,correlation_hypothesis=rho,width_multiplier=width,seconds=seconds,
            request=local,fit=result,bound_contacts=contacts,
            training_rms_MHz=float(np.sqrt(np.mean(delta[training]**2))),
            validation_rms_MHz=float(np.sqrt(np.mean(delta[~training]**2))))
        physical_centres={
            'R.0.0.scale':('A','MHz',seed['rotational_MHz']['A']),
            'R.1.1.scale':('B','MHz',seed['rotational_MHz']['B']),
            'R.2.2.scale':('C','MHz',seed['rotational_MHz']['C']),
            'F.0.0.scale':('F','MHz',seed['torsion']['F_MHz']),
            'rho.0.0.scale':('rho_a','dimensionless',seed['torsion']['rho']*np.cos(np.deg2rad(seed['torsion']['axis_angle_a_degree']))),
            'potential.cos.3':('V3','cm-1',seed['torsion']['V3_cm-1']),
            'potential.cos.6':('V6','cm-1',seed['torsion']['V6_cm-1']),
        }
        record['parameter_comparison']=[]
        for value in result['variables']:
            label,units,centre=physical_centres[value['path']]
            record['parameter_comparison'].append(dict(name=label,units=units,qm=centre,
                fitted=centre*value['value'],fractional_change=value['value']-1,
                formal_standard_error=abs(centre)*value['standard_error']))
        record['residual_groups']={}
        for role,mask in (('training',training),('validation',~training)):
            for family,key in (('upper_J','J'),('torsional_state','torsional_state'),('symmetry','lam_symmetry')):
                for label in sorted({str(row['upper'].get(key)) for row in request['observations']}):
                    selected=mask & np.array([str(row['upper'].get(key))==label for row in request['observations']])
                    if np.any(selected):
                        errors=delta[selected]
                        record['residual_groups'][f'{role}/{family}/{label}']=dict(count=int(sum(selected)),
                            mean_MHz=float(np.mean(errors)),rms_MHz=float(np.sqrt(np.mean(errors**2))),
                            maximum_absolute_MHz=float(np.max(abs(errors))))
        record['uncertainty_scope']='formal covariance conditional on the seven-parameter model; large spectral residuals invalidate a precision-accuracy interpretation'
        reports.append(record)
        report=dict(schema='matrix.lock.molecular_qm_correlation_sensitivity.v1',molecule='2-methylfuran',
            source_report=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            qm_source=seed['source'],experimental_source=previous['experimental_provenance'],
            covariance_provenance='explicit sensitivity hypotheses using the existing declared widths; no measured QC coefficient covariance available',
            shared_error_groups=groups,training_count=int(sum(training)),validation_count=int(sum(~training)),
            initial_qm_training_rms_MHz=float(np.sqrt(np.mean((qm-observed)[training]**2))),
            initial_qm_validation_rms_MHz=float(np.sqrt(np.mean((qm-observed)[~training]**2))),
            initial_qm_frequencies_MHz=qm.tolist(),scenarios=reports,
            policy='fixed Hamiltonian, bounds, theoretical centers and blind partition; no duplicate parameter priors; every scenario restarts from the same accepted point',
            scope='molecular workflow and model diagnosis; assumed correlations are not calibrated QM uncertainty and a bounded optimum is not proof of physical model adequacy')
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps({key:record[key] for key in ('name','seconds','training_rms_MHz','validation_rms_MHz','bound_contacts')}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.out)
