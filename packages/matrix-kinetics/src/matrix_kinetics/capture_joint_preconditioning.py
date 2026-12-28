"""Exact joint coordinate maps for constrained capture fitting.

Whiten the complete data block for feasibility and the regularized complete
quadratic objective for smoothing. Bounds become explicit linear inequalities.
No function, observation, objective weight or accuracy gate changes here.
"""
import numpy as np
from scipy.linalg import svd,solve_triangular,cholesky,cho_solve,eigvalsh
from matrix_numerics.linear_algebra import adaptive_singular_spectrum
from .capture_constrained_global import solve_linear_constraints,constraint_residuals
from .capture_reduced_global import regularize_quadratic_matrix


def joint_data_map(matrix):
    a=np.asarray(matrix,float)
    certificate=adaptive_singular_spectrum(a)
    if certificate.rank!=a.shape[1]:
        raise ValueError('joint reduced data block is rank deficient under native policy')
    u,s,vh=svd(a,full_matrices=False,check_finite=True)
    transform=vh.T/s
    actual=a@transform
    error=float(np.linalg.norm(actual.T@actual-np.eye(len(s)),ord=np.inf))
    report=dict(original_condition=float(s[0]/s[-1]),native_rank=certificate.rank,
        independent_terms=a.shape[1],cutoff=float(certificate.spectrum.cutoff),
        orthogonality_error=error,condition_bound=float(np.sqrt((1+error)/(1-error))) if error<1 else None,
        coordinates_removed=0,all_physical_bounds_transformed=True)
    return transform,(s[:,None]*vh),report


def phase_one_joint(d,target,shape,shape_lower,initial,*,physical_count,maxiter=500,checkpoint=None,initial_slack=None,accuracy_limit=1.,shape_relaxation=0.):
    d=np.asarray(d,float);y=np.asarray(target,float);s=np.asarray(shape,float);b=np.asarray(shape_lower,float)
    transform,inverse,conditioning=joint_data_map(d)
    p=physical_count;n=d.shape[1];positive=np.eye(n)[:p]
    actual=np.vstack((np.column_stack((np.ones(len(y)),-d)),
        np.column_stack((np.ones(len(y)),d)),np.column_stack((np.zeros(len(b)),s)),
        np.column_stack((np.zeros(p),positive))))
    if not np.isfinite(accuracy_limit) or accuracy_limit<=0 or not np.isfinite(shape_relaxation) or shape_relaxation<0:
        raise ValueError('finite positive accuracy limit and nonnegative shape tolerance required')
    rhs=np.r_[-y,y,b-shape_relaxation,np.zeros(p)]
    coordinate=np.zeros((n+1,n+1));coordinate[0,0]=1.;coordinate[1:,1:]=transform
    slack=max(1.,float(abs(d@initial-y).max())) if initial_slack is None else float(initial_slack)
    unscaled_start=np.r_[slack,inverse@initial]
    # A common unit for all decision variables preserves every condition
    # number and the LP minimizer, while removing the magnitude mismatch
    # seen by SLSQP's initial unit quadratic metric. No target-error tuning.
    unit_scale=max(1.,float(np.linalg.norm(unscaled_start)))
    coordinate*=unit_scale
    matrix=actual@coordinate
    start=unscaled_start/unit_scale
    conditioning.update(common_variable_unit=unit_scale,initial_variable_norm=float(np.linalg.norm(start)),
        objective_common_positive_scale=unit_scale,condition_number_unchanged_by_common_scale=True)
    def progress(z,record):
        if checkpoint is not None:
            original_record=dict(record,objective=record['objective']*unit_scale,
                objective_in_solver_units=record['objective'])
            checkpoint(coordinate@z,original_record)
    result,report,dual=solve_linear_constraints(matrix,rhs,start,bound_count=1,
        linear=np.r_[1.,np.zeros(n)],maxiter=maxiter,checkpoint=progress)
    x=coordinate@result
    dual=dual*unit_scale
    original=constraint_residuals(actual,rhs,x,np.r_[1.,np.zeros(n)],dual,1)
    report['objective_in_solver_units']=report['objective']
    report['objective']=float(x[0])
    report.update(joint_data_conditioning=conditioning,original_coordinates=original,
        accuracy_slack=float(x[0]),within_accuracy_tube=bool(x[0]<=accuracy_limit),
        accuracy_limit=float(accuracy_limit),shape_slack_tolerance_in_observation_units=float(shape_relaxation),
        actual_normalized_error=float(abs(d@x[1:]-y).max()),
        minimum_shape_slack=float((s@x[1:]-b).min(initial=0.)),
        minimum_physical_increment=float(x[1:1+p].min(initial=0.)))
    report['numerically_converged']=bool(report['numerically_converged'] and original['numerically_converged'])
    return x[1:],report,dual


def prepare_smoothing_coordinates(d,target,shape,shape_lower,initial,regularizer,bend,bend_fixed,*,physical_count,accuracy_limit=1.,shape_relaxation=0.):
    """One shared construction of the exact QP for every approved backend."""
    d=np.asarray(d,float);y=np.asarray(target,float);s=np.asarray(shape,float);b=np.asarray(shape_lower,float)
    bb=np.asarray(bend,float);f=np.asarray(bend_fixed,float)
    h=d.T@d+regularizer+bb.T@bb;c=-d.T@y+bb.T@f
    h,conditioning=regularize_quadratic_matrix(h)
    l=cholesky(h,lower=True,check_finite=True)
    r=l.T;rinv=solve_triangular(r,np.eye(len(c)),lower=False)
    center=solve_triangular(l,c,lower=True)
    scale=max(1.,np.linalg.norm(r@initial+center),np.linalg.norm(center))
    transform=scale*rinv;offset=-rinv@center
    limits=np.broadcast_to(np.asarray(accuracy_limit,float),y.shape)
    if np.any(limits<=0) or not np.isfinite(limits).all() or shape_relaxation<0 or not np.isfinite(shape_relaxation):
        raise ValueError('finite positive accuracy limits and nonnegative shape tolerance required')
    positive=np.eye(len(c))[:physical_count]
    actual=np.vstack((d,-d,s,positive));rhs=np.r_[y-limits,-y-limits,b-shape_relaxation,np.zeros(physical_count)]
    matrix=actual@transform;lower=rhs-actual@offset
    start=(r@initial+center)/scale
    whitened=rinv.T@h@rinv
    error=float(np.linalg.norm(whitened-np.eye(len(c)),ord=np.inf))
    return dict(data=d,target=y,shape=s,shape_lower=b,physical_count=physical_count,
        h=h,c=c,conditioning=conditioning,accuracy_limit=limits,shape_relaxation=shape_relaxation,scale=scale,transform=transform,offset=offset,
        actual=actual,rhs=rhs,matrix=matrix,lower=lower,start=start,whitening_error=error)


def finish_smoothing_coordinates(q,z,dual,report):
    """Recover original coefficients/multipliers and enforce the same checks."""
    x=q['offset']+q['transform']@z;original_dual=dual*q['scale']**2
    original=constraint_residuals(q['actual'],q['rhs'],x,q['h']@x+q['c'],original_dual,0)
    error=q['whitening_error'];p=q['physical_count']
    report.update(matrix_regularization=q['conditioning'],quadratic_whitening_error=error,
        quadratic_condition_bound=float((1+error)/(1-error)) if error<1 else None,
        objective_scalar_scale=float(q['scale']),original_coordinates=original,
        actual_normalized_error=float(abs(q['data']@x-q['target']).max()),
        actual_error_over_gate=float((abs(q['data']@x-q['target'])/q['accuracy_limit']).max()),
        shape_slack_tolerance_in_observation_units=float(q['shape_relaxation']),
        minimum_shape_slack=float((q['shape']@x-q['shape_lower']).min(initial=0.)),
        minimum_physical_increment=float(x[:p].min(initial=0.)),
        objective_unchanged_except_common_positive_scale=True)
    report['numerically_converged']=bool(report['numerically_converged'] and original['numerically_converged'])
    return x,report,original_dual


def smooth_joint(d,target,shape,shape_lower,initial,regularizer,bend,bend_fixed,*,physical_count,maxiter=500,checkpoint=None,accuracy_limit=1.,shape_relaxation=0.):
    q=prepare_smoothing_coordinates(d,target,shape,shape_lower,initial,regularizer,bend,bend_fixed,physical_count=physical_count,accuracy_limit=accuracy_limit,shape_relaxation=shape_relaxation)
    def progress(z,record):
        if checkpoint is not None:checkpoint(q['offset']+q['transform']@z,record)
    z,report,dual=solve_linear_constraints(q['matrix'],q['lower'],q['start'],bound_count=0,
        hessian=np.eye(len(q['c'])),maxiter=maxiter,checkpoint=progress)
    return finish_smoothing_coordinates(q,z,dual,report)


def phase_one_checkpoint(d,target,shape,shape_lower,initial,*,physical_count,maxiter=500,
                         checkpoint=None,initial_slack=None,accuracy_limit=1.,shape_relaxation=0.):
    """The identical feasibility LP in increments with native physical bounds."""
    d=np.asarray(d,float);y=np.asarray(target,float);s=np.asarray(shape,float);b=np.asarray(shape_lower,float)
    x0=np.asarray(initial,float).copy();n=len(x0);p=physical_count
    if not np.isfinite(accuracy_limit) or accuracy_limit<=0 or not np.isfinite(shape_relaxation) or shape_relaxation<0:
        raise ValueError('finite positive accuracy limit and nonnegative shape tolerance required')
    matrix=np.vstack((np.column_stack((np.ones(len(y)),-d)),
        np.column_stack((np.ones(len(y)),d)),np.column_stack((np.zeros(len(b)),s))))
    original_rhs=np.r_[-y,y,b-shape_relaxation]
    origin=np.r_[0.,x0]
    rhs=original_rhs-matrix@origin
    lower=np.r_[0.,-x0[:p]]
    slack=max(1.,float(abs(d@x0-y).max())) if initial_slack is None else float(initial_slack)
    linear=np.r_[1.,np.zeros(n)]
    def progress(v,record):
        if checkpoint is not None:
            restored=origin+v
            checkpoint(restored,dict(record,minimum_physical_increment=float(restored[1:1+p].min(initial=0.))))
    v,report,dual=solve_linear_constraints(matrix,rhs,np.r_[slack,np.zeros(n)],bound_count=1+p,
        variable_lower=lower,linear=linear,maxiter=maxiter,checkpoint=progress)
    restored=origin+v
    original=constraint_residuals(matrix,original_rhs,restored,linear,dual,1+p)
    report.update(original_coordinates=original,coordinate_map='checkpoint increments with native physical bounds',
        accuracy_slack=float(restored[0]),within_accuracy_tube=bool(restored[0]<=accuracy_limit),
        accuracy_limit=float(accuracy_limit),shape_slack_tolerance_in_observation_units=float(shape_relaxation),
        actual_normalized_error=float(abs(d@restored[1:]-y).max()),
        minimum_shape_slack=float((s@restored[1:]-b).min(initial=0.)),
        minimum_physical_increment=float(restored[1:1+p].min(initial=0.)),
        source_coefficient_norm=float(np.linalg.norm(x0)),initial_increment_norm=0.,
        numerical_gates_unchanged=True)
    report['numerically_converged']=bool(report['numerically_converged'] and original['numerically_converged'])
    return restored[1:],report,dual


def bound_preserving_block_map(hessian,physical_count):
    """Exact Schur/Cholesky map; physical variables keep diagonal bounds."""
    h=np.asarray(hessian,float);p=int(physical_count);n=len(h)
    if h.shape!=(n,n) or not 0<p<n or not np.isfinite(h).all():
        raise ValueError('finite Hessian and nonempty physical/residual blocks required')
    cross=h[:p,p:];k=h[p:,p:];l=cholesky(k,lower=True)
    response=cho_solve((l,True),cross.T)
    schur=h[:p,:p]-cross@response;schur=.5*(schur+schur.T)
    if np.any(np.diag(schur)<=0):raise ValueError('nonpositive physical Schur diagonal')
    scales=1./np.sqrt(np.diag(schur))
    transform=np.zeros_like(h);transform[:p,:p]=np.diag(scales)
    transform[p:,:p]=-response*scales[None,:]
    transform[p:,p:]=solve_triangular(l.T,np.eye(n-p),lower=False)
    # Keep every floating-point term of T^T H T, including small off-block
    # entries. The ideal block form is a diagnostic, never coefficient pruning.
    mapped=transform.T@h@transform;mapped=.5*(mapped+mapped.T)
    ideal=np.eye(n);ideal[:p,:p]=scales[:,None]*schur*scales[None,:]
    eigen=eigvalsh(mapped)
    if eigen[0]<=0:raise ValueError('mapped quadratic Hessian is not positive definite')
    report=dict(method='physical Schur diagonal and residual Cholesky',
        condition=float(eigen[-1]/eigen[0]),minimum_eigenvalue=float(eigen[0]),maximum_eigenvalue=float(eigen[-1]),
        ideal_block_error=float(np.linalg.norm(mapped-ideal,ord=np.inf)),
        native_physical_bounds_preserved=True,coefficients_pruned=0)
    return transform,mapped,scales,report


def smooth_checkpoint(d,target,shape,shape_lower,initial,regularizer,bend,bend_fixed,*,physical_count,
                      maxiter=500,checkpoint=None,accuracy_limit=1.,shape_relaxation=0.,block_coordinates=False,common_variable_units=False):
    """The same regularized QP translated at its checkpoint with native bounds."""
    if common_variable_units and not block_coordinates:
        raise ValueError('common coordinate unit requires the approved block map')
    q=prepare_smoothing_coordinates(d,target,shape,shape_lower,initial,regularizer,bend,bend_fixed,
        physical_count=physical_count,accuracy_limit=accuracy_limit,shape_relaxation=shape_relaxation)
    x0=np.asarray(initial,float).copy();p=physical_count
    count=2*len(q['target'])+len(q['shape_lower'])
    matrix=q['actual'][:count];original_rhs=q['rhs'][:count];rhs=original_rhs-matrix@x0
    if block_coordinates:
        transform,hessian,scales,block_report=bound_preserving_block_map(q['h'],p)
        linear=transform.T@(q['h']@x0+q['c'])
        unit=max(1.,float(np.linalg.norm(linear,ord=np.inf)/np.linalg.norm(hessian,ord=np.inf))) if common_variable_units else 1.
        transform*=unit;scales*=unit;hessian*=unit**2;linear*=unit
        solved_matrix=matrix@transform;lower=-x0[:p]/scales
        objective_scale=max(1.,np.linalg.norm(hessian,ord=np.inf),np.linalg.norm(linear,ord=np.inf))
        block_report.update(common_variable_unit=unit,common_unit_applied=common_variable_units,
            normalized_hessian_minimum=float(block_report['minimum_eigenvalue']*unit**2/objective_scale),
            normalized_hessian_maximum=float(block_report['maximum_eigenvalue']*unit**2/objective_scale),
            generic_objective_normalization_unchanged=True)
        def restore(v):
            x=x0+transform@v
            # Algebraically x0+scale*v. Distance from the native bound avoids
            # cancellation at zero and is not clipping an exported amplitude.
            x[:p]=scales*(v[:p]-lower)
            return x
    else:
        hessian=q['h'];solved_matrix=matrix;linear=q['h']@x0+q['c'];lower=-x0[:p]
        block_report=None
        def restore(v):return x0+v
    def progress(v,record):
        if checkpoint is not None:checkpoint(restore(v),record)
    delta,report,dual=solve_linear_constraints(solved_matrix,rhs,np.zeros(len(x0)),bound_count=p,
        variable_lower=lower,hessian=hessian,linear=linear,
        maxiter=maxiter,checkpoint=progress)
    x=restore(delta)
    if block_report is not None:report['block_coordinate_conditioning']=block_report
    original=constraint_residuals(matrix,original_rhs,x,q['h']@x+q['c'],dual,p)
    report.update(original_coordinates=original,coordinate_map='block-conditioned checkpoint increments with native physical bounds' if block_coordinates else 'checkpoint increments with native physical bounds',
        matrix_regularization=q['conditioning'],actual_normalized_error=float(abs(q['data']@x-q['target']).max()),
        actual_error_over_gate=float((abs(q['data']@x-q['target'])/q['accuracy_limit']).max()),
        minimum_shape_slack=float((q['shape']@x-q['shape_lower']).min(initial=0.)),
        minimum_physical_increment=float(x[:p].min(initial=0.)),numerical_gates_unchanged=True,
        objective_constant_removed=float(.5*x0@q['h']@x0+q['c']@x0))
    report['numerically_converged']=bool(report['numerically_converged'] and original['numerically_converged'])
    return x,report,dual
