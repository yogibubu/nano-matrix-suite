"""Conditional MORPHEUS ESALC-C refinement of an unresolved exchange centroid.

The arithmetic sector centroid avoids an unverified exchange/spin assignment.
BC RMS is a declared deterministic objective, not a published covariance.
"""
import argparse, json, math, os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_morpheus.api import fit_bounded_semiexperimental_geometry
    from matrix_morpheus.contracts import SemiexperimentalFitRequest, IsotopologueObservation, RotationalConstants, VibrationalCorrection, QMParameterPredicate
    from matrix_morpheus.measurement_model import _predicate_primitive, _constants_vector
    from matrix_smith.coordinate_kernel.primitives import eval_primitives
    from matrix_chem import read_enriched_xyz
    cfg=json.loads(a.request.read_text());partition=json.loads(Path(cfg['partition']).read_text())
    eq=np.array(partition['equilibrium_B_MHz']);remainder=np.array(partition['remainder_in_spectral_frame_MHz'])
    observed=np.mean(np.array(cfg['observed_states_ABC_MHz']),axis=0)
    a.output.mkdir(parents=True,exist_ok=True);records=[]
    candidates=cfg.get('complete_tensor_candidates',cfg.get('finite_J_candidates',cfg.get('spectral_candidates',[])))
    for candidate in candidates:
        candidate_label=cfg.get('candidate_labels',{}).get(candidate,Path(candidate).parent.name)
        if not candidate_label or Path(candidate_label).name!=candidate_label:
            raise ValueError('Candidate labels must be single directory names')
        results=json.loads(Path(candidate).read_text())
        if 'complete_tensor_candidates' in cfg:
            # Completed observables already contain their matched background;
            # adding the partition remainder here would count it twice.
            tensor_key=cfg.get('complete_tensor_key','tensor_MHz')
            sectors=[dict(sector=s['exchange_eigenvalue'],tensor_MHz=s[tensor_key]) for s in results['sectors']]
            results=dict(results=[dict(tag='central',full_resolvent=dict(sectors=sectors))])
            remainder=np.zeros((3,3))
        if 'finite_J_candidates' in cfg:
            from scipy.optimize import least_squares
            from scipy.linalg import eigvalsh
            from matrix_rovib.native_rotor import angular_momentum_operators
            if not results.get('complete'):raise ValueError('Complete finite-J branches required')
            fixed_A=float(cfg['fixed_A_in_MW_Hamiltonian_MHz']);sector_rows=[];extraction=[]
            angular={J:angular_momentum_operators(J,'Ir') for J in range(1,6)}
            def lines(constants):
                energies=[0.]
                for J in range(1,6):
                    ops=angular[J];rotor=sum(v*(op@op) for v,op in zip(constants,ops))
                    energies.append(float(eigvalsh(rotor,subset_by_index=(0,0))[0]))
                return np.diff(energies)
            for sector in sorted({r['sector'] for r in results['rows']}):
                rr=sorted((r for r in results['rows'] if r['sector']==sector),key=lambda r:r['J'])
                targets=np.array([r['frequency_MHz'] for r in rr]);Js=np.array([r['J'] for r in rr]);mask=Js>=2
                # B-C is a nuisance of the same fixed-A rigid-rotor reduction
                # used experimentally. Only its fitted sum is used in SE.
                def constants(v):return [fixed_A,.5*(v[0]+v[1]),.5*(v[0]-v[1])]
                fitted=least_squares(lambda v:(lines(constants(v))[Js-1]-targets)[mask],[4050.,100.],bounds=([3000.,0.],[5000.,1000.]),xtol=1e-13,ftol=1e-13,gtol=1e-13)
                values=constants(fitted.x);sector_rows.append(dict(sector=sector,tensor_MHz=np.diag(values).tolist()))
                extraction.append(dict(sector=sector,B_plus_C_MHz=float(fitted.x[0]),nuisance_B_minus_C_MHz=float(fitted.x[1]),fixed_A_MHz=fixed_A,
                    line_residuals_MHz=(lines(values)[Js-1]-targets).tolist(),J_upper=Js.tolist()))
            results=dict(results=[dict(tag='central',full_resolvent=dict(sectors=sector_rows))])
            remainder=np.zeros((3,3))
            (a.output/(candidate_label+'_finite_J_extraction.json')).write_text(json.dumps(extraction,indent=2)+'\n')
        for row in results['results']:
            if row['tag'] not in cfg['zpe_functions']:continue
            sectors=row['full_resolvent']['sectors']
            constants=np.array([np.linalg.eigvalsh(np.array(s['tensor_MHz'])+remainder)[::-1] for s in sectors])
            delta=constants.mean(axis=0)-eq
            if 'finite_J_candidates' in cfg:delta[0]=0. # Fixed A is not a measured vibrational correction.
            for reference,spec in cfg['references'].items():
                geometry=read_enriched_xyz(Path(spec['geometry']))
                x=np.array(geometry.coordinates_angstrom)
                center_path=Path(spec.get('predicate_geometry',spec['geometry']))
                center_geometry=read_enriched_xyz(center_path)
                if tuple(center_geometry.atoms)!=tuple(geometry.atoms):
                    raise ValueError('Starting and predicate geometries require identical atom order')
                center_x=np.array(center_geometry.coordinates_angstrom)
                predicate_source=spec.get('predicate_reference',reference)
                centers=[];predicates=[];limits={}
                for pattern in cfg['patterns']:
                    primitive=_predicate_primitive(QMParameterPredicate(pattern,1.,1.))
                    v=float(eval_primitives([primitive],center_x)[0]);angular=pattern.startswith(('A(','D('))
                    if angular:v=math.degrees(v)
                    limit=cfg['angle_limit_deg'] if angular else cfg['distance_limit_A']
                    centers.append(v);predicates.append(QMParameterPredicate(pattern,v,limit,predicate_source));limits[pattern]=limit
                obs=IsotopologueObservation('parent',RotationalConstants(*observed),correction=VibrationalCorrection(*delta,convention='subtract',source=cfg.get('correction_source','Full-field minus explicit-path local counterterm plus four-LAM sector centroid')))
                # The identifiable Ka=0 combination is B+C in MHz. A rank-one
                # sum projector on the default inertia moments would instead
                # fit I_B+I_C, a different nonlinear structural constraint.
                request=SemiexperimentalFitRequest(initial_geometry=Path(spec['geometry']),observations=(obs,),observable='rotational_constants',rotational_components='BC',qm_predicates=tuple(predicates),coordinate_model='cartesian_symmetry',rigid_fragments=False,robust_loss='none')
                out=a.output/candidate_label/row['tag']/reference
                result=fit_bounded_semiexperimental_geometry(request,max_deviations=limits,outdir=out,
                    observation_priorities={'parent':float(cfg.get('parent_priority',1.))},predicate_priority=cfg.get('predicate_priority',1.),
                    experimental_projector=np.array([[.5,.5],[.5,.5]]) if cfg.get('fit_sum_BC_only') else None)
                final=np.array(result['coordinates_angstrom']);params=[]
                for predicate,v in zip(predicates,centers):
                    fitted=float(eval_primitives([_predicate_primitive(predicate)],final)[0])
                    angular=predicate.label_pattern.startswith(('A(','D('))
                    if angular:fitted=math.degrees(fitted)
                    params.append(dict(parameter=predicate.label_pattern,reference=v,SE=fitted,shift=fitted-v,unit='degree' if angular else 'angstrom'))
                be=_constants_vector(geometry.atoms,final,(obs,))
                predicted=be+delta;residual=predicted-observed
                moved=final-final.mean(axis=0);initial=x-x.mean(axis=0)
                u,_,vt=np.linalg.svd(moved.T@initial);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
                observed_report=observed.tolist();observed_report[0]=None
                residual_report=residual.tolist();residual_report[0]=None
                record=dict(reference=reference,spectral_candidate=candidate,zpe_function=row['tag'],
                    starting_geometry=spec['geometry'],predicate_geometry=str(center_path),predicate_reference=predicate_source,
                    initial_equilibrium_ABC_MHz=_constants_vector(geometry.atoms,x,(obs,)).tolist(),
                    predicate_equilibrium_ABC_MHz=_constants_vector(geometry.atoms,center_x,(obs,)).tolist(),
                    objective=result['objective'],
                    conditional_SE=True,final_DeltaVib_ready=False,reference_partition_scope=partition['scope'],
                    coordinate_model='ORACLE/Smith ESALC-C',weighting='Declared BC-centroid metric, optionally projected onto B+C, plus predicates; no invented covariance',
                    observable=request.observable,experimental_projection_space='Rotational constants in MHz',
                    parent_priority=cfg.get('parent_priority',1.),
                    A_experimental=False,exchange_sector_assignment='Not required for arithmetic centroid',
                    experimental_information_rank=result['experimental_projected_rank'],
                    fit_sum_BC_only=cfg.get('fit_sum_BC_only',False),
                    observed_centroid_ABC_MHz=observed_report,delta_centroid_MHz=delta.tolist(),
                    predicted_centroid_ABC_MHz=predicted.tolist(),calc_minus_observed_ABC_MHz=residual_report,
                    A_prediction_status='Uncorrected theoretical equilibrium value, excluded' if 'finite_J_candidates' in cfg else 'Excluded',
                    rms_geometry_change_A=float(np.sqrt(np.mean(np.sum((moved@rotation-initial)**2,axis=1)))),
                    rms_BC_MHz=float(np.sqrt(np.mean(residual[1:]**2))),sum_BC_residual_MHz=float(sum(residual[1:])),
                    theoretical_sector_difference_BC_MHz=float(sum(constants[0,1:])-sum(constants[1,1:])),
                    within_limits=result['within_limits'],converged=result['converged'],
                    relative_KKT_residual=result['relative_KKT_residual'],parameters=params,
                    uncertainties='No complete experimental SE covariance: one mass species, strongly correlated B/C, predicates supply missing information',new_QM=0)
                (out/'assessment.json').write_text(json.dumps(record,indent=2)+'\n')
                (out/'SE.xyz').write_text(str(len(final))+'\nConditional exchange-centroid SE; '+reference+'\n'+'\n'.join(f'{atom} {xx:.12f} {yy:.12f} {zz:.12f}' for atom,(xx,yy,zz) in zip(geometry.atoms,final))+'\n')
                records.append(record);(a.output/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
                print(json.dumps({k:v for k,v in record.items() if k!='parameters'}),flush=True)


if __name__=='__main__':main()
