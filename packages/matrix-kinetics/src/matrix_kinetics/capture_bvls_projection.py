"""Lawson--Hanson least-distance reduction using the existing SciPy BVLS.

The adapter preserves every inequality and independently verifies primal and
dual optimality. No electronic data, physical potential or fitted basis is
changed. Source algorithm: https://netlib.org/lawson-hanson/all (LDP).
"""
import numpy as np
from scipy.optimize import lsq_linear


def least_distance_bvls(a,b,maxiter=500,*,tol=1e-13,verbose=0,linear_problem_callback=None,linear_solution_callback=None,nnls_start=None):
    from matrix_kinetics.capture_constrained_global import constraint_residuals
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or b.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('finite compatible halfspaces required')
    n=a.shape[1]
    scale=abs(a).max(1)
    if np.any((scale==0)&(b>0)):raise ValueError('incompatible zero constraint')
    scale=np.where(scale>0,scale,1.);g=a/scale[:,None];h=b/scale
    e=np.vstack((g.T,h));f=np.r_[np.zeros(n),1.]
    norms=np.linalg.norm(e,axis=0);norms=np.where(norms>0,norms,1.)
    if linear_problem_callback is not None:
        linear_problem_callback(dict(matrix=e/norms,target=f,row_scale=scale,column_scale=norms))
    import inspect
    from scipy.optimize._lsq.bvls import bvls as native_bvls
    if 'x_lsq' not in inspect.signature(native_bvls).parameters:
        raise RuntimeError('installed native BVLS warm-start interface changed')
    seed=None if nnls_start is None else np.asarray(nnls_start,float)
    if seed is not None and (seed.shape!=(len(b),) or not np.isfinite(seed).all()):
        raise ValueError('finite saved NNLS weights with matching halfspaces required')
    calls=[];total_iterations=0
    while total_iterations<maxiter:
        delta_estimate=1. if seed is None else max(np.finfo(float).tiny,float(1.-h@seed))
        # LDP gives slack_i = row_scale_i*column_scale_i*gradient_i/delta.
        # Derive internal accuracy from the unchanged primal gate, rather
        # than confuse a small relative NNLS cost change with convergence.
        effective_tol=min(tol,1e-8*delta_estimate/float(np.max(scale*norms)))
        remaining=maxiter-total_iterations
        if seed is None:
            result=lsq_linear(e/norms,f,bounds=(0.,np.inf),method='bvls',tol=effective_tol,max_iter=remaining,verbose=verbose)
        else:
            result=native_bvls(e/norms,f,norms*seed,np.zeros(len(b)),np.full(len(b),np.inf),
                effective_tol,remaining,verbose,rcond=None)
            result.success=bool(result.status>0)
            result.message={0:'The maximum number of iterations is exceeded.',
                1:'The first-order optimality measure is less than tol.',
                2:'The relative change of the cost function is less than tol.'}.get(int(result.status),str(result.status))
        total_iterations+=int(result.nit)
        calls.append(dict(iterations=int(result.nit),status=int(result.status),optimality=float(result.optimality),
            effective_tolerance=effective_tol))
        if linear_solution_callback is not None:
            linear_solution_callback(dict(scaled_weights=result.x,weights=result.x/norms),
                dict(success=bool(result.success),iterations=total_iterations,last_native_iterations=int(result.nit),
                    message=str(result.message),optimality=float(result.optimality),native_calls=calls))
        if result.optimality<=effective_tol or result.status!=2 or total_iterations>=maxiter:
            break
        next_seed=result.x/norms
        if seed is not None and np.array_equal(next_seed,seed):break
        seed=next_seed
    lam=result.x/norms;delta=float(1.-h@lam);residual=e@lam-f
    report=dict(success=bool(result.success and result.optimality<=effective_tol),native_success=bool(result.success),
        iterations=total_iterations,native_calls=calls,message=str(result.message),
        denominator=delta,nnls_optimality=float(result.optimality),nnls_residual=float(np.linalg.norm(residual)),
        coefficients_pruned=0,inequalities=len(b),variables=n,
        maxiter=maxiter,tolerance=tol,effective_nnls_tolerance=effective_tol,warm_started=nnls_start is not None,method='Lawson-Hanson LDP with scipy.optimize.lsq_linear BVLS')
    error_bound=32*np.finfo(float).eps*(1.+abs(h*lam).sum())
    if delta<=error_bound:
        report.update(numerically_converged=False,state='NO_STABLE_PRIMAL_RECOVERY',
            dual_nonnegative=bool(np.all(lam>=0)),farkas_direction_norm=float(np.linalg.norm(g.T@lam)),
            farkas_positive_bound=float(h@lam))
        return None,report,None
    x=(g.T@lam)/delta;dual=(lam/delta)/scale
    checked=constraint_residuals(a,b,x,x,dual,0)
    report.update(checked,state='PRIMAL_RECOVERED',solution_norm=float(np.linalg.norm(x)),solution_max_abs=float(abs(x).max()))
    report['numerically_converged']=bool(report['success'] and checked['numerically_converged'])
    return x,report,dual
