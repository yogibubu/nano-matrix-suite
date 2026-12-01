#!/usr/bin/env python3
"""Fixed-parameter qualification of a frozen affine-operator LAM checkpoint.

No molecular constants or species names are encoded here. The input surface,
operator manifest, saved basis reference, and state registry define the model.
"""
from __future__ import annotations
import argparse
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.signal import resample
from threadpoolctl import threadpool_limits
from matrix_rovib import read_lam_rotation_surface, prepare_lam_rotation_workspace, solve_lam_rotation
from matrix_rovib.lam_fit import track_lam_rotation_states


def frequencies(solved, observations, mapping=None):
    def energy(selector):
        J=selector['J'];k=selector['reference_index']
        if mapping is not None:k=mapping[J][k]
        return solved.blocks[J].energies_MHz[k]
    return np.asarray([energy(r['upper'])-energy(r['lower']) for r in observations])


def mapped(reference,current,observations):
    prefix={J:range(1+max((r[s]['reference_index'] for r in observations for s in ('lower','upper') if r[s]['J']==J),default=-1)) for J in reference.blocks}
    mapping,diagnostic=track_lam_rotation_states(reference,current,diagnostic_indices=prefix)
    return frequencies(current,observations,mapping),mapping,diagnostic


def periodic_refinement(surface, sizes):
    if not all(surface.periodic) or len(sizes)!=surface.dimension:
        raise ValueError('quadrature refinement requires one size per periodic axis')
    old=surface.grid_shape
    def interpolate(a):
        result=np.asarray(a)
        if result.shape[:len(old)]!=old:
            # Validated surface records may also contain global constant tensors.
            return result.copy()
        for axis,size in enumerate(sizes):result=resample(result,size,axis=axis)
        return result.real if not np.iscomplexobj(a) else result
    updates={}
    for field in fields(surface):
        value=getattr(surface,field.name)
        if isinstance(value,np.ndarray):updates[field.name]=interpolate(value)
    if surface.spin_tensor_surfaces_MHz:
        updates['spin_tensor_surfaces_MHz']={k:interpolate(v) for k,v in surface.spin_tensor_surfaces_MHz.items()}
    updates['coordinates']=tuple(q[0]+np.arange(n)*(q[1]-q[0])*len(q)/n for q,n in zip(surface.coordinates,sizes,strict=True))
    return replace(surface,**updates)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('surface','request','checkpoint','result','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expanded-states',type=int,required=True)
    p.add_argument('--expanded-grid',type=int,nargs='+')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args(); started=time.perf_counter()
    request=json.loads(a.request.read_text());cp=json.loads(a.checkpoint.read_text());result=json.loads(a.result.read_text())
    if not all(v['path'].startswith('operator.') for v in request['variables']):
        raise ValueError('this audit requires an affine operator fit with a frozen primitive core')
    surface=read_lam_rotation_surface(a.surface);manifest=request['operator_manifest']
    variables=request['variables'];x=np.asarray([v['value'] for v in cp['variables']]);obs=cp['observations'];nlam=request['lam_states']
    jvalues=sorted({r[s]['J'] for r in obs for s in ('lower','upper')});training=np.array([r['role']=='training' for r in obs]);sigma=np.array([r['uncertainty_MHz']/np.sqrt(r.get('weight',1.)) for r in obs])
    def parameters(values):return {v['path'][9:]:float(z)*v.get('multiplier',1.) for v,z in zip(variables,values,strict=True)}
    common=dict(j_values=jvalues,lam_state_count=nlam,level_count=request.get('levels_per_j'),operator_manifest=manifest,workers=a.workers)
    checks={};derivatives=[]
    with threadpool_limits(limits=1):
        workspace=prepare_lam_rotation_workspace(surface,lam_state_count=nlam,operator_manifest=manifest)
        frozen=None;kcount=cp.get('k_contraction_states')
        if kcount is not None:
            seed=solve_lam_rotation(surface,workspace=workspace,operator_parameters_MHz=parameters(cp['k_contraction_reference_values']),k_contraction_states=kcount,**common)
            frozen=seed.k_contractions
        def local(values):
            return solve_lam_rotation(surface,workspace=workspace,operator_parameters_MHz=parameters(values),k_contraction_states=kcount,k_contractions=frozen,**common)
        current=local(x);base=frequencies(current,obs)
        expected=np.array([r['calculated_MHz'] for r in result['comparisons']])
        checks['checkpoint_reproduction_max_Hz']=float(np.max(abs(base-expected))*1.e6)
        with np.load(result['linearization']['path']) as data:
            j=data['jacobian'].copy();scales=data['scales'].copy()
        derivative_cache=a.output.with_suffix('.derivatives.json')
        input_digests={name:hashlib.sha256(getattr(a,name).read_bytes()).hexdigest() for name in ('surface','request','checkpoint','result')}
        if derivative_cache.exists():
            cached=json.loads(derivative_cache.read_text())
            if cached['recipe']!='central_whitened_directions.v1' or cached['input_sha256']!=input_digests:
                raise ValueError('saved derivative checks do not match this checkpoint')
            derivatives=cached['checks']
            print(json.dumps({'event':'reuse_derivatives','path':str(derivative_cache)}),flush=True)
        else:
            rng=np.random.default_rng(20261019)
            for k in range(3):
                direction=scales*rng.normal(size=len(x))
                predicted=j[:sum(training)]@direction
                h=.1/max(np.max(abs(predicted)),1.e-30)
                h=min(h,.001)
                for factor in ((1.,.5) if k==0 else (1.,)):
                    step=h*factor
                    plus=local(x+step*direction);fp,_,dp=mapped(current,plus,obs)
                    minus=local(x-step*direction);fm,_,dm=mapped(current,minus,obs)
                    finite=(fp[training]-fm[training])/(2*sigma[training])
                    analytic=step*predicted
                    error=finite-analytic
                    derivatives.append(dict(direction=k,step=step,maximum_error_sigma=float(np.max(abs(error))),relative_norm_error=float(np.linalg.norm(error)/max(np.linalg.norm(analytic),1.e-30)),minimum_principal_overlap=min(dp['minimum_principal_overlap'],dm['minimum_principal_overlap'])))
                    print(json.dumps({'event':'derivative','check':derivatives[-1]}),flush=True)
            derivative_cache.write_text(json.dumps({'recipe':'central_whitened_directions.v1','input_sha256':input_digests,'checks':derivatives},indent=2)+'\n')
        full=solve_lam_rotation(surface,workspace=workspace,operator_parameters_MHz=parameters(x),**common)
        fullfreq,mapping,diagnostic=mapped(current,full,obs)
        checks['remove_k_contraction']=dict(maximum_change_Hz=float(np.max(abs(fullfreq-base))*1.e6),rms_change_Hz=float(np.sqrt(np.mean((fullfreq-base)**2))*1.e6),overlaps=diagnostic)
        fullobs=json.loads(json.dumps(obs))
        for row in fullobs:
            for side in ('lower','upper'):
                s=row[side];s['reference_index']=mapping[s['J']][s['reference_index']]
        enlarged=solve_lam_rotation(surface,operator_parameters_MHz=parameters(x),**{**common,'lam_state_count':a.expanded_states})
        largefreq,_,diagnostic=mapped(full,enlarged,fullobs)
        checks['expand_lam_basis']=dict(states=a.expanded_states,maximum_change_Hz=float(np.max(abs(largefreq-fullfreq))*1.e6),rms_change_Hz=float(np.sqrt(np.mean((largefreq-fullfreq)**2))*1.e6),overlaps=diagnostic)
        if a.expanded_grid:
            finer=periodic_refinement(surface,a.expanded_grid)
            refined=solve_lam_rotation(finer,operator_parameters_MHz=parameters(x),**{**common,'lam_state_count':a.expanded_states})
            from scipy.signal import resample as resample_vectors
            vectors=enlarged.basis.vectors.reshape(surface.grid_shape+(-1,))
            for axis,size in enumerate(a.expanded_grid):vectors=resample_vectors(vectors,size,axis=axis)*np.sqrt(surface.grid_shape[axis]/size)
            bridge=replace(enlarged,basis=replace(enlarged.basis,vectors=vectors.reshape(-1,vectors.shape[-1])))
            # Use states in the enlarged basis, not the original energy indices.
            _,large_mapping,_=mapped(full,enlarged,fullobs)
            largeobs=json.loads(json.dumps(fullobs))
            for row in largeobs:
                for side in ('lower','upper'):
                    s=row[side];s['reference_index']=large_mapping[s['J']][s['reference_index']]
            finefreq,_,diagnostic=mapped(bridge,refined,largeobs)
            checks['refine_quadrature']=dict(grid_sizes=a.expanded_grid,maximum_change_Hz=float(np.max(abs(finefreq-largefreq))*1.e6),overlaps=diagnostic,scope='quadrature of the unchanged Fourier-interpolated fields')
        observed=np.array([r['frequency_MHz'] for r in obs]);raw=fullfreq-observed
        checks['uncontracted_metrics']=dict(training_rms_MHz=float(np.sqrt(np.mean(raw[training]**2))),validation_rms_MHz=float(np.sqrt(np.mean(raw[~training]**2))),all_line_rms_MHz=float(np.sqrt(np.mean(raw**2))))
    # Gates are explicit fractions of the smallest training uncertainty.
    sigma_min=float(min(sigma[training]));gates={
        'restart':checks['checkpoint_reproduction_max_Hz']<.1,
        'derivatives':max(d['maximum_error_sigma'] for d in derivatives)<1.e-3,
        'remove_k_contraction':checks['remove_k_contraction']['maximum_change_Hz']<.01*sigma_min*1.e6,
        'expand_lam_basis':checks['expand_lam_basis']['maximum_change_Hz']<.01*sigma_min*1.e6,
    }
    if 'refine_quadrature' in checks:gates['refine_quadrature']=checks['refine_quadrature']['maximum_change_Hz']<.01*sigma_min*1.e6
    tracking_limit=float(request.get('options',{}).get('tracking_minimum_principal_overlap',.8))
    minimum_overlap=min([d['minimum_principal_overlap'] for d in derivatives]+[d['overlaps']['minimum_principal_overlap'] for d in checks.values() if isinstance(d,dict) and 'overlaps' in d])
    gates['state_tracking']=minimum_overlap>=tracking_limit
    payload=dict(schema='matrix.lock.lam_checkpoint_qualification.v1',checks=checks,derivative_checks=derivatives,gates=gates,passed=all(gates.values()),minimum_training_uncertainty_MHz=sigma_min,source={name:dict(path=str(getattr(a,name)),sha256=hashlib.sha256(getattr(a,name).read_bytes()).hexdigest()) for name in ('surface','request','checkpoint','result')},wall_seconds=time.perf_counter()-started)
    payload['gate_tolerances']=dict(restart_Hz=.1,derivative_sigma=1.e-3,frequency_sigma_fraction=.01,minimum_principal_overlap=tracking_limit)
    payload['derivative_evidence']=dict(path=str(derivative_cache),sha256=hashlib.sha256(derivative_cache.read_bytes()).hexdigest())
    a.output.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2),flush=True)
    raise SystemExit(0 if payload['passed'] else 1)


if __name__=='__main__':main()
