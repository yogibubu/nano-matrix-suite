"""Compare inclusion/exclusion with shared predicates through the MORPHEUS owner.

All molecular inputs, reference geometries, bounds, and isotope labels are
supplied by request.json. Optional planar projection is explicit; C1 requests
use unprojected experimental covariance and a declared native structural rank.
No runtime patches or electronic calculations.
"""
from pathlib import Path
from dataclasses import replace
from datetime import datetime, timezone
import json, csv, math, sys, traceback, argparse
import numpy as np
from scipy.optimize import minimize

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--request',type=Path,default=Path(__file__).resolve().parent/'request.json')
parser.add_argument('--outdir',type=Path)
parser.add_argument('--prepare-only',action='store_true')
arguments=parser.parse_args()
ROOT = (arguments.outdir or arguments.request.parent).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
CONFIG = json.loads(arguments.request.read_text())
for path in (Path(CONFIG['software_root'])/'packages').glob('*/src'):
    sys.path.insert(0, str(path))
from matrix_morpheus.api import read_observations, fit_semiexperimental_geometry
from matrix_morpheus.contracts import SemiexperimentalFitRequest, QMParameterPredicate, VibrationalCorrection
from matrix_morpheus.measurement_model import (
    _predicate_primitive, _mass_vector_for_isotopes,
    _principal_moments_from_masses, ROTCONST_TO_MOMENT,
)
from matrix_smith.coordinate_kernel.primitives import eval_primitives
from matrix_smith.coordinate_kernel.pipeline import b_matrix_analytic
from matrix_chem import read_enriched_xyz, read_molecular_symmetry
from matrix_morpheus.cartesian_coordinates import cartesian_symmetry_coordinate_model


def save(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(item, indent=2)+'\n'); tmp.replace(path)


def state(stage, **details):
    item = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    save(ROOT/'status.json', item); print(json.dumps(item), flush=True)


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def project(b):
    b = np.asarray(b, float); signs = np.array([-1., -1., 1.]); scale = b[2]
    constraint = lambda r: scale*np.sum(signs/(b*(1+r)))
    gradient = lambda r: -scale*signs/b/(1+r)**2
    fitted = minimize(lambda r: .5*float(r@r), np.zeros(3), jac=lambda r:r,
        method='SLSQP', constraints={'type':'eq', 'fun':constraint, 'jac':gradient},
        options={'ftol':1e-18, 'maxiter':200})
    if abs(constraint(fitted.x)) > 1e-12:
        raise ValueError(f'Planar projection failed: {fitted.message}')
    return b*(1+fitted.x)


def observations():
    raw = read_observations(Path(CONFIG['observations']))
    result = []; rows = []; audits = []
    for item in raw:
        b = np.array(item.corrected.as_tuple()); step = .001
        apply_projection = CONFIG.get('planar_projection', True)
        bp = project(b) if apply_projection else b.copy()
        jac = (np.column_stack([(project(b+np.eye(3)[k]*step)-project(b-np.eye(3)[k]*step))/(2*step) for k in range(3)]) if apply_projection else np.eye(3))
        source_cov = np.asarray(item.covariance_MHz2) if item.covariance_MHz2 is not None else np.diag(1/np.array(item.weights.as_tuple()))
        covariance = jac@source_cov@jac.T
        if apply_projection:
            gradient = np.array([1/bp[0]**2, 1/bp[1]**2, -1/bp[2]**2])
            tangent = np.eye(3)-np.outer(gradient, gradient)/(gradient@gradient)
            covariance = tangent@covariance@tangent
            eigen, vectors = np.linalg.eigh(covariance); eigen[0] = 0.
            covariance = (vectors*eigen)@vectors.T
        covariance = (covariance+covariance.T)/2
        correction = VibrationalCorrection(*(np.array(item.constants.as_tuple())-bp),
            source=item.correction.source+('; separate algebraic planar projection' if apply_projection else '; no planar projection'), convention='subtract')
        result.append(replace(item, correction=correction, weights=None,
                              covariance_MHz2=tuple(map(tuple,covariance))))
        audits.append(dict(isotopologue=item.label,covariance_MHz2=covariance.tolist(),
            inertial_defect_before_uA2=float(ROTCONST_TO_MOMENT*(1/b[2]-1/b[0]-1/b[1])),
            inertial_defect_after_uA2=float(ROTCONST_TO_MOMENT*(1/bp[2]-1/bp[0]-1/bp[1]))))
        for k, axis in enumerate('ABC'):
            rows.append(dict(isotopologue=item.label, axis=axis,
                B0_MHz=item.constants.as_tuple()[k], DeltaVib_raw_MHz=item.correction.as_tuple()[k],
                Be_raw_MHz=b[k], projection_shift_MHz=bp[k]-b[k], target_MHz=bp[k]))
    write_csv(ROOT/'planar_projection.csv', rows)
    save(ROOT/'projection_audit.json',dict(method=('Relative-change planar projection; propagated rank-two covariance' if CONFIG.get('planar_projection',True) else 'No projection; original experimental covariance, rank three'),isotopologues=audits))
    parent = next(o for o in result if o.label=='parent')
    other_variances = np.array([np.diag(o.covariance_MHz2) for o in result if o.label!='parent'])
    divisor = CONFIG['parent_priority']*max(np.diag(parent.covariance_MHz2)/np.min(other_variances,axis=0))
    result = tuple(replace(o,covariance_MHz2=tuple(map(tuple,np.array(o.covariance_MHz2)/divisor))) if o.label=='parent' else o for o in result)
    save(ROOT/'weighting.json', dict(parent_covariance_divisor=float(divisor),
         parent_priority=CONFIG['parent_priority'], covariance=('Propagated projected rank-two covariance' if CONFIG.get('planar_projection',True) else 'Unprojected experimental rank-three covariance')+'; same parent covariance in both inclusion cases',
         raw_DeltaVib_unchanged=True, physical_uncertainties='No theoretical correction covariance is available; formal fit uncertainties are conditional'))
    return raw, result


def xyz(path):
    lines=Path(path).read_text().splitlines(); n=int(lines[0]); data=[row.split() for row in lines[2:2+n]]
    return tuple(row[0] for row in data), np.array([[float(v) for v in row[1:4]] for row in data])


def cartesian_rms(a, b, selection=None):
    if selection is not None:a=a[selection]; b=b[selection]
    a=a-a.mean(0); b=b-b.mean(0); u, _, vt=np.linalg.svd(a.T@b)
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    return float(np.sqrt(np.mean(np.sum((a@(u@vt)-b)**2,axis=1))))


def constants(atoms, coordinates, observation):
    isotopes=tuple(observation.substitutions.get(i+1) for i in range(len(atoms)))
    masses=_mass_vector_for_isotopes(atoms,isotopes)
    return ROTCONST_TO_MOMENT/_principal_moments_from_masses(coordinates,masses)


def one_fit(reference, pair, include, iteration, sigmas, centers, geometry, raw, projected,
            penalty_values=None):
    label='with_trial' if include else 'without_trial'
    out=ROOT/reference/pair/f'round_{iteration:02d}'/label
    fitted_observations=tuple(o for o in projected if include or o.label!=CONFIG['trial_isotopologue'])
    targets=[c['value'] for c in centers] if penalty_values is None else penalty_values
    predicates=tuple(QMParameterPredicate(c['pattern'],float(v),float(s),c['source'])
                     for c,s,v in zip(centers,sigmas,targets))
    state('fit', reference=reference, pair=pair, inclusion=label, round=iteration)
    request=SemiexperimentalFitRequest(initial_geometry=geometry, observations=fitted_observations,
        observable='rotational_constants', rotational_components=pair, qm_predicates=predicates,
        coordinate_model='cartesian_symmetry', rigid_fragments=False,
        uncertainty_model=CONFIG['uncertainty_model'], robust_loss='none')
    result=fit_semiexperimental_geometry(request,max_iter=2000,outdir=out)
    coordinates=np.asarray(result.final_coordinates_angstrom); atoms, initial=xyz(geometry)
    parameters=[]; ratios=[]
    for c,s in zip(centers,sigmas):
        primitive=_predicate_primitive(QMParameterPredicate(c['pattern'],c['value'],float(s)))
        value=float(eval_primitives([primitive],coordinates)[0]); angular=c['pattern'].startswith('A(')
        if angular:value=math.degrees(value)
        delta=value-c['value']; limit=CONFIG['angle_limit_deg'] if angular else CONFIG['distance_limit_A']
        ratios.append(abs(delta)/limit)
        parameters.append(dict(parameter=c['pattern'], reference_value=c['value'], SE=value, delta=delta,
                               penalty_sigma=float(s), unit='degree' if angular else 'angstrom'))
    raw_map={o.label:o for o in raw}; residuals=[]
    included_labels={o.label for o in fitted_observations}
    for o in projected:
        calc=constants(atoms,coordinates,o); target=np.array(o.corrected.as_tuple()); original=raw_map[o.label]
        raw_target=np.array(original.corrected.as_tuple())
        for k,axis in enumerate('ABC'):
            residuals.append(dict(isotopologue=o.label,axis=axis,in_fit=o.label in included_labels and axis in pair,
                calculated_MHz=float(calc[k]),projected_target_MHz=float(target[k]),
                calc_minus_projected_MHz=float(calc[k]-target[k]),
                calc_minus_raw_SE_MHz=float(calc[k]-raw_target[k])))
    write_csv(out/'all_isotope_predictions.csv',residuals)
    rms=lambda rr:float(np.sqrt(np.mean([r['calc_minus_projected_MHz']**2 for r in rr])))
    pair_rows=[r for r in residuals if r['axis'] in pair]
    common=[r for r in pair_rows if r['isotopologue'] not in {'parent',CONFIG['trial_isotopologue']}]
    trial=[r for r in pair_rows if r['isotopologue']==CONFIG['trial_isotopologue']]
    diagnostics={r['key']:r['value'] for r in csv.DictReader((out/'semiexp_diagnostics.csv').open())}
    record=dict(reference=reference,pair=pair,include_trial=include,iteration=iteration,result=str(out),
        rms_in_fit_MHz=rms([r for r in pair_rows if r['in_fit']]),
        rms_common_nonparent_MHz=rms(common),rms_trial_MHz=rms(trial),
        trial_residuals_ABC_MHz={r['axis']:r['calc_minus_projected_MHz'] for r in residuals if r['isotopologue']==CONFIG['trial_isotopologue']},
        parent_residuals_ABC_kHz={r['axis']:r['calc_minus_projected_MHz']*1000 for r in residuals if r['isotopologue']=='parent'},
        max_distance_shift_A=max(abs(p['delta']) for p in parameters if p['unit']=='angstrom'),
        max_angle_shift_deg=max(abs(p['delta']) for p in parameters if p['unit']=='degree'),
        rms_geometry_all_atoms_A=cartesian_rms(coordinates,initial),
        rms_geometry_heavy_atoms_A=cartesian_rms(coordinates,initial,np.array([i for i,a in enumerate(atoms) if a!='H'])),
        within_limits=max(ratios)<=1.,max_limit_ratio=float(max(ratios)),rank=int(diagnostics['rank']),
        convergence=diagnostics['convergence_reason'],objective=float(diagnostics['objective']),
        conditional_reduced_chi_square=float(diagnostics['reduced_chi_square']),parameters=parameters)
    save(out/'assessment.json',record)
    return record,np.array(ratios),coordinates


def bounded_predicate_fit(reference, pair, include, centers, geometry, raw, projected):
    """Consensus augmented Lagrangian with the native MORPHEUS inner owner.

    The original reference predicates remain weak quadratic priors. A separate
    box projection enforces their declared physical displacement limits.
    Shifted inner penalties are solver auxiliaries, never new reference data.
    Both primal feasibility and dual stationarity are audited explicitly.
    """
    limits=np.array([CONFIG['angle_limit_deg'] if c['pattern'].startswith('A(')
                     else CONFIG['distance_limit_A'] for c in centers])
    origin=np.array([c['value'] for c in centers]);z=np.zeros(len(centers));u=z.copy()
    rho=float(CONFIG.get('bounded_initial_penalty',1e5));prior=1.
    tolerance=float(CONFIG.get('bounded_tolerance',1e-4));history=[];best=None
    for iteration in range(CONFIG.get('bounded_max_rounds',150)):
        targets=origin+limits*rho/(rho+prior)*(z-u)
        fitted=one_fit(reference,pair,include,iteration,limits/np.sqrt(rho+prior),
            centers,geometry,raw,projected,penalty_values=targets)
        record,ratios,coords=fitted
        t=np.array([p['delta'] for p in record['parameters']])/limits
        previous=z.copy();z=np.clip(t+u,-.999,.999);u+=t-z
        primal=float(np.max(abs(t-z)));dual=float(np.max(abs(z-previous)))
        record.update(bounded_primal=primal,bounded_dual=dual,bounded_penalty=rho,
            penalty_targets=targets.tolist(),original_reference_centers=origin.tolist(),
            uncertainty_caveat='Inner augmented-penalty covariance is algorithmic; not a structural uncertainty')
        history.append(record);save(ROOT/reference/pair/('bounded_with_trial.json' if include else 'bounded_without_trial.json'),history)
        if record['within_limits'] and (best is None or record['rms_in_fit_MHz']<best[0]['rms_in_fit_MHz']):best=fitted
        if primal<tolerance and dual<tolerance and record['within_limits']:
            record['bounded_converged']=True
            return fitted
        if primal>10*max(dual,tolerance):rho*=2;u/=2
        elif dual>10*max(primal,tolerance):rho/=2;u*=2
    if best is not None:
        best[0]['bounded_converged']=False
        return best
    raise RuntimeError('Bounded predicate refinement did not reach a feasible structure')


def export_uncertainties(record, coords):
    out=Path(record['result']); enriched=out/'gicforge_sycart/iter_0001/morpheus_oracle_reference.xyzin'
    ge=read_enriched_xyz(enriched)
    model=cartesian_symmetry_coordinate_model(tuple(ge.atoms),np.asarray(ge.coordinates_angstrom),symmetry=read_molecular_symmetry(enriched))
    mask=model.active_totally_symmetric_mask; basis=model.cartesian_from_q[:,mask]
    table=list(csv.reader((out/'semiexp_covariance.csv').open()))
    if table[0][1:] != [v for v,k in zip(model.labels,mask) if k]:
        raise ValueError('Covariance does not match frozen native ESALC-C labels')
    covariance=np.array([[float(v) for v in row[1:]] for row in table[1:]])
    patterns=[p['parameter'] for p in record['parameters']]+['R(2,7)','R(5,8)','R(3,8)','A(8,7,2)','A(3,5,8)']
    rows=[]
    for pattern in patterns:
        primitive=_predicate_primitive(QMParameterPredicate(pattern,1.,1.))
        value=float(eval_primitives([primitive],coords)[0]); jac=b_matrix_analytic([primitive],coords)[0]@basis
        sigma=math.sqrt(max(0,float(jac@covariance@jac))); angle=pattern.startswith('A(')
        if angle:value=math.degrees(value);sigma=math.degrees(sigma)
        rows.append(dict(reference=record['reference'],pair=record['pair'],include_trial=record['include_trial'],
            parameter=pattern,SE=value,sigma_conditional_residual_scaled=sigma,unit='degree' if angle else 'angstrom'))
    return rows


def run():
    raw, projected=observations(); chosen=[]; comparisons=[]; geometric=[]; history=[]
    for reference,spec in CONFIG['references'].items():
        centers=json.loads(Path(spec['centers']).read_text());geometry=Path(spec['geometry'])
        for pair in CONFIG['pairs']:
            sigmas=np.array(spec['initial_sigmas'][pair]); selected=None
            if CONFIG.get('predicate_optimizer')=='bounded_consensus':
                selected=[bounded_predicate_fit(reference,pair,include,centers,geometry,raw,projected)
                    for include in CONFIG.get('inclusion_modes',[False])]
            for iteration in range(0 if selected is not None else CONFIG['max_rounds']):
                runs=[one_fit(reference,pair,include,iteration,sigmas,centers,geometry,raw,projected) for include in CONFIG.get('inclusion_modes',[False,True])]
                history.extend(r[0] for r in runs);save(ROOT/'all_iterations.json',history)
                ratio=np.max([r[1] for r in runs],axis=0)
                if ratio.max()<=1. or CONFIG.get('fixed_predicates',False):
                    selected=runs;break
                sigmas/=np.maximum(1.,ratio*1.12)
            if selected is None:raise RuntimeError(f'{reference} {pair}: common predicate tuning did not meet limits')
            for record,_,coords in selected:
                if record['rank']!=CONFIG.get('expected_rank',15):raise RuntimeError('Native fit differs from the declared structural rank')
                chosen.append(record)
                if CONFIG.get('predicate_optimizer')!='bounded_consensus':geometric.extend(export_uncertainties(record,coords))
            if len(selected)==1:
                save(ROOT/'selected_results.json',chosen)
                if geometric:write_csv(ROOT/'all_geometric_parameters.csv',geometric)
                state('fixed_control_complete',reference=reference,pair=pair,
                      rms_MHz=selected[0][0]['rms_in_fit_MHz'],within_limits=selected[0][0]['within_limits'])
                continue
            a,b=selected[0][0],selected[1][0]
            comparisons.append(dict(reference=reference,pair=pair,
                rms_without_trial_MHz=a['rms_in_fit_MHz'],rms_with_trial_MHz=b['rms_in_fit_MHz'],
                common_others_rms_without_MHz=a['rms_common_nonparent_MHz'],common_others_rms_with_MHz=b['rms_common_nonparent_MHz'],
                trial_holdout_rms_MHz=a['rms_trial_MHz'],trial_included_rms_MHz=b['rms_trial_MHz'],
                RMS_geometry_change_on_inclusion_A=cartesian_rms(selected[0][2],selected[1][2]),
                max_distance_parameter_change_on_inclusion_A=max(abs(x['SE']-y['SE']) for x,y in zip(a['parameters'],b['parameters']) if x['unit']=='angstrom'),
                max_angle_parameter_change_on_inclusion_deg=max(abs(x['SE']-y['SE']) for x,y in zip(a['parameters'],b['parameters']) if x['unit']=='degree'),
                parent_max_abs_residual_without_kHz=max(abs(v) for v in a['parent_residuals_ABC_kHz'].values()),
                parent_max_abs_residual_with_kHz=max(abs(v) for v in b['parent_residuals_ABC_kHz'].values()),
                identical_predicate_weights=True))
            save(ROOT/'selected_results.json',chosen);write_csv(ROOT/'comparison.csv',comparisons)
            write_csv(ROOT/'all_geometric_parameters.csv',geometric)
            state('comparison_complete',**comparisons[-1])
    save(ROOT/'summary.json',dict(protocol=CONFIG['protocol_id'],coordinate_model='Native ORACLE/SMITH ESALC-C',
        free_parameters=CONFIG.get('expected_rank',15),predicates=len(next(iter(CONFIG['references'].values()))['initial_sigmas'][CONFIG['pairs'][0]]),planar_projection=CONFIG.get('planar_projection',True),QM_jobs=0,comparisons=comparisons,
        inclusion_policy='Assessment of holdout residuals, effect on other isotopes and geometry with identical predicates; no statistical compatibility claim based only on experimental uncertainties',
        raw_and_projected_residuals_separate=True,
        predicate_optimizer=CONFIG.get('predicate_optimizer','one_way_penalty_tightening'),
        uncertainties=('Not exported: augmented inner penalties do not define physical structural uncertainties'
            if CONFIG.get('predicate_optimizer')=='bounded_consensus' else
            'Residual-scaled covariance conditional on predicates, parent reweighting and approximate vibrational model; not total physical uncertainty')))
    state('complete',fits=len(chosen))


if __name__=='__main__':
    try:
        if arguments.prepare_only:observations()
        else:run()
    except Exception as error:
        state('needs_attention',error=str(error),traceback=traceback.format_exc());raise
