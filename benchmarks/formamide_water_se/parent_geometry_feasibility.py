"""Native MORPHEUS parent-only geometry feasibility, never an isotope SE fit.

Preserves raw B0 residuals alongside the established planar-target projection.
Predicate widths are tightened only if the requested maximum shifts are exceeded.
Failure of this penalty search does not prove constrained infeasibility.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize


def project(b):
    signs=np.array([-1.,-1.,1.]);scale=b[2]
    constraint=lambda r:scale*np.sum(signs/(b*(1+r)))
    gradient=lambda r:-scale*signs/b/(1+r)**2
    fit=minimize(lambda r:.5*float(r@r),np.zeros(3),jac=lambda r:r,method='SLSQP',
        constraints={'type':'eq','fun':constraint,'jac':gradient},options={'ftol':1e-18,'maxiter':200})
    if abs(constraint(fit.x))>1e-12:raise ValueError('Planar projection failed')
    return b*(1+fit.x)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('request','correction-result','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    config=json.loads(args.request.read_text());correction=json.loads(args.correction_result.read_text())
    for path in (Path(config['software_root'])/'packages').glob('*/src'):sys.path.insert(0,str(path))
    from matrix_morpheus.api import read_observations,fit_semiexperimental_geometry
    from matrix_morpheus.contracts import SemiexperimentalFitRequest,QMParameterPredicate,VibrationalCorrection
    from matrix_morpheus.measurement_model import _predicate_primitive,_mass_vector_for_isotopes,_principal_moments_from_masses,ROTCONST_TO_MOMENT
    from matrix_smith.coordinate_kernel.primitives import eval_primitives
    from matrix_chem import read_enriched_xyz
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
    manifest=dict(request_sha256=hashlib.sha256(args.request.read_bytes()).hexdigest(),
        correction_sha256=hashlib.sha256(args.correction_result.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_QM=0,
        scope='Parent-only conditional geometry feasibility; not an isotope SE fit')
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=manifest:
        raise ValueError('Feasibility checkpoint changed')
    save(out/'request.json',manifest)
    parent=next(o for o in read_observations(Path(config['observations'])) if o.label=='parent')
    B0=np.array(parent.constants.as_tuple());delta=np.array(correction['DeltaVib_MHz']);raw=B0-delta;target=project(raw)
    step=.001;J=np.column_stack([(project(raw+np.eye(3)[k]*step)-project(raw-np.eye(3)[k]*step))/(2*step) for k in range(3)])
    covariance=np.array(parent.covariance_MHz2) if parent.covariance_MHz2 is not None else np.diag(1/np.array(parent.weights.as_tuple()))
    covariance=J@covariance@J.T/config['parent_priority']
    parent=replace(parent,correction=VibrationalCorrection(*(B0-target),source='Explicit transverse parent; separate planar projection',convention='subtract'),
        weights=None,covariance_MHz2=tuple(map(tuple,(covariance+covariance.T)/2)))
    records=[]
    for name,spec in config['references'].items():
        centers=json.loads(Path(spec['centers']).read_text());geometry=Path(spec['geometry'])
        limits=np.array([config['angle_limit_deg'] if c['pattern'].startswith('A(') else config['distance_limit_A'] for c in centers])
        for pair in config['pairs']:
            sigmas=limits.copy()
            for iteration in range(12):
                fitout=out/name/pair/f'round_{iteration:02d}'
                fit=fit_semiexperimental_geometry(SemiexperimentalFitRequest(initial_geometry=geometry,observations=(parent,),
                    observable='rotational_constants',rotational_components=pair,
                    qm_predicates=tuple(QMParameterPredicate(c['pattern'],c['value'],float(s),c['source']) for c,s in zip(centers,sigmas)),
                    coordinate_model='cartesian_symmetry',rigid_fragments=False,uncertainty_model=config['uncertainty_model'],robust_loss='none'),
                    max_iter=2000,outdir=fitout)
                coordinates=np.array(fit.final_coordinates_angstrom);parameters=[]
                for c,limit in zip(centers,limits):
                    primitive=_predicate_primitive(QMParameterPredicate(c['pattern'],c['value'],float(limit)))
                    value=float(eval_primitives([primitive],coordinates)[0])
                    if c['pattern'].startswith('A('):value=math.degrees(value)
                    parameters.append(dict(parameter=c['pattern'],reference=c['value'],value=value,shift=value-c['value']))
                ratios=np.array([abs(p['shift'])/l for p,l in zip(parameters,limits)])
                atoms=read_enriched_xyz(geometry).atoms;masses=_mass_vector_for_isotopes(atoms,tuple(None for _ in atoms))
                Be=ROTCONST_TO_MOMENT/_principal_moments_from_masses(coordinates,masses)
                record=dict(reference=name,pair=pair,iteration=iteration,within_limits=bool(ratios.max()<=1),
                    max_limit_ratio=float(ratios.max()),Be_MHz=Be.tolist(),B0_predicted_MHz=(Be+delta).tolist(),
                    parent_raw_B0_residual_MHz=(Be+delta-B0).tolist(),parent_projected_Be_residual_MHz=(Be-target).tolist(),
                    parameters=parameters,scope=manifest['scope'])
                save(fitout/'feasibility.json',record);print(json.dumps(record),flush=True)
                if ratios.max()<=1:break
                sigmas/=np.maximum(1,ratios*1.12)
            records.append(record);save(out/'summary.json',dict(raw_target_MHz=raw.tolist(),planar_target_MHz=target.tolist(),
                projection_shift_MHz=(target-raw).tolist(),results=records,final_SE=False))


if __name__=='__main__':main()
