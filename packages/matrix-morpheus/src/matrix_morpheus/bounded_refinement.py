"""Direct physical predicate bounds in native ORACLE/Smith ESALC-C space.

Original observations, their covariance and QM priors define the objective.
Inequalities constrain physical primitives; no shifted reference predicates
or augmented inner penalties enter the fit or its diagnostics.
"""
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize,nnls

from matrix_chem import read_enriched_xyz,read_molecular_symmetry
from matrix_smith.coordinate_kernel.primitives import eval_primitives
from matrix_smith.coordinate_kernel.pipeline import b_matrix_analytic
from .cartesian_coordinates import cartesian_symmetry_coordinate_model
from .measurement_model import (_build_measurement_model_cartesian_basis,
    _jacobian_constants_wrt_cartesian_basis,_measurement_vector,_predicate_primitive,
    _predicate_observed_value)


def fit_bounded_semiexperimental_geometry(request, *, max_deviations,
        outdir, max_iter=1000, coordinate_scale_angstrom=.003, resume_from=None,
        observation_priorities=None, predicate_priority=1., stationarity_tolerance=1e-4,
        experimental_projector=None):
    """Fit with exact primitive boxes, preserving native measurement weighting.

    The reference must carry ORACLE symmetry metadata. This entry point uses
    the full totally symmetric Smith Cartesian basis, fixes its rigid frame,
    and supports free atoms with physical primitive QM predicates. Bounds use
    the same angstrom/degree units as those predicates. Robust losses, fixed
    parameters, parameter classes and rigid fragments require other owners.
    Returned Jacobians use original priors, not optimization penalties. No
    Gaussian uncertainty interpretation is assigned to active inequalities.
    Optional observation_priorities define a deterministic MHz/moment RMS
    criterion instead of statistical covariance weighting; published errors
    are left intact. predicate_priority=0 makes predicates hard bands only.
    An optional orthogonal experimental_projector selects identifiable linear
    combinations in the declared experimental residual metric. It is not a
    reconstructed covariance; its rank is reported explicitly.
    """
    request.validate()
    if (request.coordinate_model!='cartesian_symmetry' or request.rigid_fragments
            or request.fixed_parameters or request.parameter_classes or request.robust_loss!='none'
            or request.leave_one_out):
        raise ValueError('Direct bounded owner requires free-atom ESALC-C with ordinary least squares')
    scale=float(coordinate_scale_angstrom)
    if not np.isfinite(scale) or scale<=0:raise ValueError('Positive finite coordinate scale required')
    tolerance=float(stationarity_tolerance)
    if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Positive finite stationarity tolerance required')
    geometry=read_enriched_xyz(request.initial_geometry);symmetry=read_molecular_symmetry(request.initial_geometry)
    if symmetry is None:raise ValueError('Direct bounded ESALC-C requires an ORACLE-enriched reference')
    atoms=tuple(geometry.atoms);x0=np.asarray(geometry.coordinates_angstrom,float)
    coordinates=cartesian_symmetry_coordinate_model(atoms,x0,symmetry=symmetry)
    mask=coordinates.active_totally_symmetric_mask;B=coordinates.cartesian_from_q[:,mask]
    labels=tuple(label for label,active in zip(coordinates.labels,mask) if active)
    model=_build_measurement_model_cartesian_basis(request,atoms,x0,labels,B)
    W=np.asarray(model.whitener) if model.whitener is not None else np.diag(np.sqrt(model.weights))
    prior_priority=float(predicate_priority)
    if not np.isfinite(prior_priority) or prior_priority<0:raise ValueError('Nonnegative finite predicate priority required')
    W=W.copy();W[model.n_experimental_rows:]*=np.sqrt(prior_priority)
    if observation_priorities is not None:
        if set(observation_priorities)!={o.label for o in request.observations}:
            raise ValueError('One explicit priority per fitted isotope required')
        priorities=np.array([observation_priorities[label] for label,axis in model.labels[:model.n_experimental_rows]],float)
        if np.any(priorities<=0) or not np.all(np.isfinite(priorities)):raise ValueError('Positive finite observation priorities required')
        W[:model.n_experimental_rows]=0.
        W[np.arange(model.n_experimental_rows),np.arange(model.n_experimental_rows)]=np.sqrt(priorities)
    projection=None
    if experimental_projector is not None:
        projection=np.asarray(experimental_projector,float);n=model.n_experimental_rows
        if (projection.shape!=(n,n) or not np.all(np.isfinite(projection))
                or not np.allclose(projection,projection.T,atol=1e-12,rtol=0)
                or not np.allclose(projection@projection,projection,atol=1e-12,rtol=0)
                or np.linalg.matrix_rank(projection)==0):
            raise ValueError('Nonzero finite orthogonal experimental residual projector required')
        W[:n]=projection@W[:n]
    row_norms=np.linalg.norm(W[:model.n_experimental_rows],axis=1)
    normalization=float(np.median(row_norms[row_norms>0] if projection is not None else row_norms))
    if not np.isfinite(normalization) or normalization<=0:raise ValueError('Invalid native weighting')
    predicates=request.qm_predicates;patterns=tuple(p.label_pattern for p in predicates)
    if len(set(patterns))!=len(patterns) or set(max_deviations)!=set(patterns):
        raise ValueError('Exactly one physical bound for every distinct reference predicate required')
    primitives=tuple(_predicate_primitive(p) for p in predicates)
    if not primitives or any(p is None for p in primitives):raise ValueError('Explicit physical primitive predicates required')
    centers=np.array([_predicate_observed_value(p,primitive) for p,primitive in zip(predicates,primitives)])
    widths=np.array([_predicate_observed_value(replace(p,value=max_deviations[p.label_pattern]),primitive)
        for p,primitive in zip(predicates,primitives)])
    if np.any(widths<=0) or not np.all(np.isfinite(widths)):raise ValueError('Positive finite primitive bounds required')
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    payload=dict(request=asdict(request),max_deviations=max_deviations,scale=scale)
    if observation_priorities is not None or prior_priority!=1:
        payload.update(observation_priorities=observation_priorities,predicate_priority=prior_priority)
    if projection is not None:payload['experimental_projector']=projection.tolist()
    encoded=json.dumps(payload,sort_keys=True,default=str)
    manifest=dict(schema='matrix.morpheus.bounded_se.v1',request_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
        oracle_reference_sha256=hashlib.sha256(Path(request.initial_geometry).read_bytes()).hexdigest(),
        basis_sha256=hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),coordinate_model='ORACLE/Smith ESALC-C',
        free_coordinates=B.shape[1],original_priors_preserved=prior_priority==1,
        weighting_policy='declared_observation_priorities' if observation_priorities is not None else 'experimental_covariance',
        observation_priorities=observation_priorities,predicate_priority=prior_priority,stationarity_tolerance=tolerance)
    if projection is not None:
        manifest.update(experimental_projector=projection.tolist(),experimental_projected_rank=int(np.linalg.matrix_rank(projection)))
    if resume_from is not None:
        restart=Path(resume_from);previous=json.loads((restart/'bounded_request.json').read_text())
        if any(previous[key]!=manifest[key] for key in ('request_sha256','basis_sha256','oracle_reference_sha256')):
            raise ValueError('Restart and current bounded physical problem differ')
        manifest['restart_sha256']=hashlib.sha256((restart/'bounded_checkpoint.npz').read_bytes()).hexdigest()
    path=out/'bounded_request.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Bounded checkpoint provenance changed')
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    memo={}
    def evaluate(z):
        key=np.ascontiguousarray(z).tobytes()
        if memo.get('key')!=key:
            x=(x0.reshape(-1)+B@(scale*z)).reshape(x0.shape)
            values=_measurement_vector(atoms,x,request,scale*z,labels,model)
            J=_jacobian_constants_wrt_cartesian_basis(atoms,x,request,labels,model,B)*scale
            residual=W@(values-model.observed)/normalization;jac=W@J/normalization
            difference=eval_primitives(list(primitives),x)-centers
            for i,p in enumerate(primitives):
                if p.kind=='dihedral':difference[i]=np.arctan2(np.sin(difference[i]),np.cos(difference[i]))
            ratios=difference/widths
            bound_jac=(b_matrix_analytic(list(primitives),x)@B)*scale/widths[:,None]
            memo.update(key=key,x=x,values=values,residual=residual,jac=jac,ratios=ratios,bound_jac=bound_jac)
        return memo
    objective=lambda z:.5*float(evaluate(z)['residual']@evaluate(z)['residual'])
    gradient=lambda z:evaluate(z)['jac'].T@evaluate(z)['residual']
    margin=1-1e-8
    constraint=lambda z:np.r_[margin+evaluate(z)['ratios'],margin-evaluate(z)['ratios']]
    constraint_jac=lambda z:np.vstack([evaluate(z)['bound_jac'],-evaluate(z)['bound_jac']])
    checkpoint=out/'bounded_checkpoint.npz';history_path=out/'bounded_iterations.json'
    history=json.loads(history_path.read_text()) if history_path.exists() else []
    start=(np.load(checkpoint)['scaled_coordinates'] if checkpoint.exists() else
        np.load(Path(resume_from)/'bounded_checkpoint.npz')['scaled_coordinates'] if resume_from is not None else np.zeros(B.shape[1]))
    initial=evaluate(start)
    curvature=initial['jac'].T@initial['jac']+initial['bound_jac'].T@initial['bound_jac']+np.eye(B.shape[1])
    eigen,axes=np.linalg.eigh(curvature)
    if np.min(eigen)<=0:raise ValueError('Invalid native bounded coordinate preconditioner')
    transform=(axes/np.sqrt(eigen))@axes.T
    def callback(y):
        z=transform@y
        row=dict(iteration=len(history),objective=objective(z),max_limit_ratio=float(abs(evaluate(z)['ratios']).max()))
        history.append(row)
        np.savez_compressed(checkpoint,scaled_coordinates=z,coordinates_angstrom=evaluate(z)['x'])
        history_path.write_text(json.dumps(history,indent=2)+'\n')
    # Preserve the original objective first. A uniform positive rescaling
    # is a fallback for large offsets; assess both feasibility and KKT in
    # the original metric so rescaling cannot create false convergence.
    def optimality(z):
        gradient_z=gradient(z)
        active_z=np.flatnonzero(constraint(z)<1e-5)
        active_jac=constraint_jac(z)[active_z]
        lagrange=(nnls(active_jac.T,gradient_z,maxiter=max(100,20*len(active_z)))[0]
                  if len(active_z) else np.zeros(0))
        residual=gradient_z-active_jac.T@lagrange
        kkt=float(np.linalg.norm(residual,np.inf)/max(1.,np.linalg.norm(gradient_z,np.inf)))
        feasible_z=bool(abs(evaluate(z)['ratios']).max()<=1+1e-10)
        return feasible_z,kkt
    attempts=[];candidates=[]
    initial_objective=objective(start)
    for solver_objective_scale in dict.fromkeys((1.,max(1.,initial_objective))):
        eligible=[z for z in [start]+[c[0] for c in candidates] if optimality(z)[0]]
        seed=min(eligible,key=objective) if eligible else start
        optimized=minimize(lambda y:objective(transform@y)/solver_objective_scale,np.linalg.solve(transform,seed),
            jac=lambda y:(transform.T@gradient(transform@y))/solver_objective_scale,method='SLSQP',
            constraints={'type':'ineq','fun':lambda y:constraint(transform@y),
                         'jac':lambda y:constraint_jac(transform@y)@transform},callback=callback,
            options={'ftol':1e-12,'maxiter':max_iter})
        optimum=transform@optimized.x
        feasible_attempt,kkt_attempt=optimality(optimum)
        candidates.append((optimum.copy(),optimized,solver_objective_scale))
        attempts.append(dict(objective_scale=solver_objective_scale,objective=objective(optimum),
            within_limits=feasible_attempt,relative_KKT_residual=kkt_attempt,iterations=int(optimized.nit)))
        if feasible_attempt and kkt_attempt<tolerance:break
    # Prefer independently qualified candidates; otherwise retain the best
    # feasible result and report the failed stationarity check explicitly.
    def candidate_priority(candidate):
        feasible_candidate,kkt_candidate=optimality(candidate[0])
        return (not (feasible_candidate and kkt_candidate<tolerance),not feasible_candidate,objective(candidate[0]))
    optimum,optimized,solver_objective_scale=min(candidates,key=candidate_priority)
    final=evaluate(optimum);ratios=final['ratios'];g=gradient(optimum)
    np.savez_compressed(checkpoint,scaled_coordinates=optimum,coordinates_angstrom=final['x'])
    active=np.flatnonzero(constraint(optimum)<1e-5);A=constraint_jac(optimum)[active]
    multipliers=nnls(A.T,g,maxiter=max(100,20*len(active)))[0] if len(active) else np.zeros(0)
    stationarity=g-A.T@multipliers
    relative_kkt=float(np.linalg.norm(stationarity,np.inf)/max(1.,np.linalg.norm(g,np.inf)))
    feasible=bool(abs(ratios).max()<=1+1e-10)
    result=dict(schema=manifest['schema'],coordinates_angstrom=final['x'],atoms=atoms,
        converged=feasible and relative_kkt<tolerance,solver_success=bool(optimized.success),solver_message=str(optimized.message),
        objective=objective(optimum)*normalization**2,normalized_objective=objective(optimum),
        solver_objective_scale=solver_objective_scale,solver_attempts=attempts,
        max_limit_ratio=float(abs(ratios).max()),within_limits=feasible,relative_KKT_residual=relative_kkt,
        iterations=int(optimized.nit),total_iterations_saved=len(history),stationarity_tolerance=tolerance,
        coordinate_labels=labels,basis=B,scaled_coordinates=optimum,
        predicted=final['values'],observed=model.observed,measurement_labels=model.labels,
        n_experimental_rows=model.n_experimental_rows,weighted_jacobian=final['jac']*normalization/scale,
        weighted_residual=final['residual']*normalization,bound_jacobian=final['bound_jac']/scale,
        bound_ratios=ratios,active_inequalities=active,multipliers=multipliers,
        weighting_policy=manifest['weighting_policy'],observation_priorities=observation_priorities,predicate_priority=prior_priority,
        experimental_projected_rank=int(np.linalg.matrix_rank(projection)) if projection is not None else model.n_experimental_rows,
        uncertainty_caveat=('Declared fit priorities are not statistical error covariances; active bounds require interval/sensitivity analysis'
            if observation_priorities is not None else 'No covariance from auxiliary penalties; active bounds require constrained interval analysis'))
    np.savez_compressed(out/'bounded_result.npz',**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    (out/'bounded_summary.json').write_text(json.dumps({k:v for k,v in result.items() if not isinstance(v,np.ndarray)},indent=2)+'\n')
    return result
