"""Constrained smoothing of an existing finite capture energy--gradient field.

No basis selection, target clipping, coefficient pruning or electronic calls.
Native SLSQP enforces full-field linear inequalities. Failure is explicit.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import Bounds, LinearConstraint, minimize


def bending_rows(radii, slope_design, fixed_slopes, energy_gate=1e-4):
    """Integral of squared normalized radial curvature, using slope differences.

    Input slopes are dV/dR in Eh/angstrom. The ray coordinate u=(R-a)/span
    and energy V/energy_gate give integral (d²(V/gate)/du²)² du.
    The fixed field and every switch derivative must already be included.
    """
    r=np.asarray(radii,float);a=np.asarray(slope_design,float);v=np.asarray(fixed_slopes,float)
    if (r.ndim!=1 or len(r)<2 or a.ndim!=2 or len(a)!=len(r) or v.shape!=r.shape
        or np.any(np.diff(r)<=0) or not all(np.isfinite(t).all() for t in (r,a,v))
        or not np.isfinite(energy_gate) or energy_gate<=0):
        raise ValueError('ordered radial slope design and fixed field required')
    dr=np.diff(r);span=r[-1]-r[0]
    scale=span**1.5/(energy_gate*np.sqrt(dr))
    return np.diff(a,axis=0)*scale[:,None],np.diff(v)*scale


@dataclass
class WhitenedGlobalBasis:
    """Invertible ridge-Cholesky coordinates; retains every residual column."""
    physical_scales: np.ndarray
    kernel_map: np.ndarray
    data_matrix: np.ndarray
    regularizer: np.ndarray
    physical_floor: np.ndarray

    @classmethod
    def from_factor(cls,factor,design,physical_ridge=1e-8):
        a=np.asarray(design,float).reshape(len(factor.kernel),-1)
        t=a*factor.weights[:,None];scales=np.linalg.norm(t,axis=0)
        if np.any(scales==0) or not np.isfinite(scales).all():
            raise ValueError('unobserved physical column')
        n=len(factor.kernel);p=a.shape[1]
        # alpha=L^-T v; co=W*alpha/t_cov. This is a coordinate change only.
        lt=solve_triangular(np.tril(factor.factor[0]).T,np.eye(n),lower=False)
        cmap=factor.weights[:,None]*lt/factor.scale
        data=np.column_stack((t/scales,(factor.kernel@cmap)*factor.weights[:,None]))
        # t_cov*co.T K co = L^-1 Kbar L^-T, evaluated directly.
        gram=lt.T@(factor.kernel*factor.weights[:,None]*factor.weights[None,:]/factor.scale)@lt
        reg=np.zeros((p+n,p+n));reg[:p,:p]=physical_ridge*np.eye(p)
        reg[p:,p:]=factor.ridge*.5*(gram+gram.T)
        floor=np.zeros(p);floor[::4]=1e-12
        return cls(scales,cmap,data,reg,floor)

    def query_matrix(self,physical_design,kernel_cross,weights=1.):
        a=np.asarray(physical_design,float).reshape(-1,len(self.physical_scales))
        k=np.asarray(kernel_cross,float)
        return np.column_stack((a/self.physical_scales,k@self.kernel_map))*np.asarray(weights)

    def coefficients(self,x):
        p=len(self.physical_scales)
        return self.physical_floor+np.asarray(x[:p])/self.physical_scales,self.kernel_map@x[p:]


def constraint_residuals(matrix,lower,x,gradient,multipliers,bound_count,*,variable_lower=None):
    """Check primal/dual feasibility and projected bound KKT independently."""
    a=np.asarray(matrix);b=np.asarray(lower);x=np.asarray(x);g=np.asarray(gradient)
    lam=np.asarray(multipliers,float)
    if lam.shape!=(len(b),) or not np.isfinite(lam).all():
        return dict(numerically_converged=False,reason='missing finite constraint multipliers')
    slack=a@x-b
    reduced=g-a.T@lam
    bound_lower=np.zeros(bound_count) if variable_lower is None else np.asarray(variable_lower,float)[:bound_count]
    lo=np.zeros(len(x),bool);lo[:bound_count]=x[:bound_count]<=bound_lower+1e-8
    projected=reduced.copy();projected[lo]=np.minimum(reduced[lo],0.)
    scale=max(1.,np.linalg.norm(g,ord=np.inf),np.linalg.norm(a.T@lam,ord=np.inf))
    kkt=float(np.linalg.norm(projected,ord=np.inf)/scale)
    complementarity=float(np.max(abs(lam*slack),initial=0.)/max(1.,np.linalg.norm(lam,ord=np.inf)))
    primal=float(max(0.,-slack.min(initial=0.),(bound_lower-x[:bound_count]).max(initial=0.)))
    dual=float(max(0.,-lam.min(initial=0.)))
    return dict(primal_violation=primal,projected_kkt=kkt,complementarity=complementarity,
                dual_violation=dual,numerically_converged=bool(primal<=1e-8 and kkt<=1e-8
                    and complementarity<=1e-8 and dual<=1e-8))


def solve_linear_constraints(matrix,lower,initial,*,bound_count,hessian=None,linear=None,
                             maxiter=500,checkpoint=None,variable_lower=None):
    """One fixed SLSQP solve, linear constraints, analytic objective/Jacobian.

    Variables [0:bound_count] have zero or explicitly supplied native lower
    bounds; all others are free. The matrix
    is kept dense, including coefficients below 1e-9. No solver fallback.
    """
    a=np.asarray(matrix,float);b=np.asarray(lower,float);x=np.asarray(initial,float).copy()
    if (a.ndim!=2 or a.shape!=(len(b),len(x)) or not 0<=bound_count<=len(x)
        or not all(np.isfinite(z).all() for z in (a,b,x))):
        raise ValueError('finite compatible full linear constraints required')
    h=np.zeros((len(x),len(x))) if hessian is None else np.asarray(hessian,float)
    c=np.zeros(len(x)) if linear is None else np.asarray(linear,float)
    if h.shape!=(len(x),len(x)) or c.shape!=x.shape or not np.isfinite(h).all() or not np.isfinite(c).all():
        raise ValueError('finite quadratic objective required')
    h=.5*(h+h.T)
    objective_scale=max(1.,np.linalg.norm(h,ord=np.inf),np.linalg.norm(c,ord=np.inf))
    row_scale=np.max(abs(a),axis=1)
    if np.any((row_scale==0)&(b>0)):
        raise ValueError('inconsistent exactly zero constraint row')
    row_scale=np.where(row_scale>0,row_scale,1.)
    normalized=a/row_scale[:,None];normalized_rhs=b/row_scale
    lo=np.full(len(x),-np.inf);lo[:bound_count]=0.
    if variable_lower is not None:
        supplied=np.asarray(variable_lower,float)
        if supplied.shape!=(bound_count,) or not np.isfinite(supplied).all():
            raise ValueError('finite lower bounds for the bounded variable prefix required')
        lo[:bound_count]=supplied
    state=dict(iterations=0)
    def callback(z):
        state['iterations']+=1
        if checkpoint is not None:
            checkpoint(z,dict(iteration=state['iterations'],minimum_slack=float((a@z-b).min()),
                              objective=float(.5*z@h@z+c@z)))
    result=minimize(lambda z:(.5*z@h@z+c@z)/objective_scale,x,
        jac=lambda z:(h@z+c)/objective_scale,method='SLSQP',bounds=Bounds(lo,np.inf),
        constraints=[LinearConstraint(normalized,normalized_rhs,np.inf)],callback=callback,
        options=dict(maxiter=maxiter,ftol=1e-12,disp=False))
    multipliers=np.asarray(getattr(result,'multipliers',[]))*objective_scale/row_scale
    report=constraint_residuals(a,b,result.x,h@result.x+c,multipliers,bound_count,variable_lower=lo)
    report.update(success=bool(result.success),message=str(result.message),iterations=int(result.nit),
        objective_scale=float(objective_scale),objective=float(.5*result.x@h@result.x+c@result.x),
        coefficient_count=len(x),inequality_count=len(b),solver='scipy.optimize.SLSQP',maxiter=maxiter,
        nonzero_below_1e9=int(np.count_nonzero((abs(a)>0)&(abs(a)<1e-9))),coefficients_pruned=0)
    report['numerically_converged']=bool(result.success and report['numerically_converged'])
    return result.x,report,multipliers


def phase_one(data_matrix,target,shape_matrix,shape_lower,initial,*,physical_count,maxiter=500,checkpoint=None):
    """Minimize the common accuracy slack t with shape/bounds unchanged."""
    d=np.asarray(data_matrix,float);y=np.asarray(target,float);s=np.asarray(shape_matrix,float)
    b=np.asarray(shape_lower,float);n=d.shape[1]
    # t is first, followed by nonnegative physical increments and free residual.
    a=np.vstack((np.column_stack((np.ones(len(y)),-d)),
                 np.column_stack((np.ones(len(y)),d)),
                 np.column_stack((np.zeros(len(b)),s))))
    rhs=np.r_[-y,y,b]
    start=np.r_[max(1.,float(abs(d@initial-y).max())),initial]
    linear=np.r_[1.,np.zeros(n)]
    x,report,lam=solve_linear_constraints(a,rhs,start,bound_count=physical_count+1,
        linear=linear,maxiter=maxiter,checkpoint=checkpoint)
    report.update(accuracy_slack=float(x[0]),within_accuracy_tube=bool(x[0]<=1.),
        minimum_shape_slack=float((s@x[1:]-b).min(initial=0.)))
    # A dual objective is a lower bound only when the dual equations hold.
    dual_residual=linear-a.T@lam if len(lam)==len(rhs) else np.full(n+1,np.inf)
    free_error=float(abs(dual_residual[physical_count+1:]).max(initial=0.))
    bounded_deficit=float(max(0.,-dual_residual[:physical_count+1].min(initial=0.)))
    dual_ok=bool(len(lam)==len(rhs) and np.min(lam,initial=0.)>=0 and free_error<=1e-10 and bounded_deficit<=1e-10)
    report.update(dual_stationarity_free=free_error,dual_bound_deficit=bounded_deficit,
        dual_objective=float(rhs@lam) if len(lam)==len(rhs) else None,
        dual_certificate_numerically_valid=dual_ok,
        # This is a floating-point certificate; no mathematical exact claim.
        infeasible_to_numerical_certificate=bool(dual_ok and rhs@lam>1.+1e-8))
    return x[1:],report,lam


def smooth_with_tube(data_matrix,target,shape_matrix,shape_lower,initial,regularizer,
                     bend_matrix,bend_fixed,*,physical_count,maxiter=500,checkpoint=None):
    d=np.asarray(data_matrix,float);y=np.asarray(target,float);s=np.asarray(shape_matrix,float)
    b=np.asarray(shape_lower,float);bb=np.asarray(bend_matrix,float);f=np.asarray(bend_fixed,float)
    a=np.vstack((d,-d,s));rhs=np.r_[y-1.,-y-1.,b]
    # J_old + J_bend; 1/2 is a common factor and does not change the minimizer.
    h=d.T@d+regularizer+bb.T@bb;c=-d.T@y+bb.T@f
    return solve_linear_constraints(a,rhs,initial,bound_count=physical_count,hessian=h,linear=c,
                                    maxiter=maxiter,checkpoint=checkpoint)
