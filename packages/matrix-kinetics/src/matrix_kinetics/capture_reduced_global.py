"""Rank-reduced capture fields with the shared MATRIX spectral policy.

No observation rows are removed. A retained orthogonal kernel mode is one
independent fitting term; lifted coefficients reuse the existing evaluator.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh,eigvalsh
from matrix_numerics.linear_algebra import adaptive_singular_spectrum


@dataclass
class ReducedGlobalBasis:
    physical_scales: np.ndarray
    kernel_map: np.ndarray
    data_matrix: np.ndarray
    regularizer: np.ndarray
    physical_floor: np.ndarray
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    report: dict

    @classmethod
    def from_factor(cls,factor,design,physical_ridge=1e-8):
        a=np.asarray(design,float).reshape(len(factor.kernel),-1)
        t=a*factor.weights[:,None];scales=np.linalg.norm(t,axis=0)
        if np.any(scales==0) or not np.isfinite(scales).all():
            raise ValueError('unobserved physical column')
        kbar=factor.kernel*factor.weights[:,None]*factor.weights[None,:]/factor.scale
        kbar=.5*(kbar+kbar.T)
        # Default precision/gap policy is shared with other MATRIX packages.
        certificate=adaptive_singular_spectrum(kbar)
        values,vectors=eigh(kbar,check_finite=True)
        cutoff=certificate.spectrum.cutoff
        if values[0]<-cutoff:raise ValueError('kernel is not positive semidefinite within native rank tolerance')
        keep=values>cutoff
        if not keep.any():raise ValueError('no resolved kernel modes')
        lam=values[keep][::-1].copy();q=vectors[:,keep][:,::-1].copy()
        # Fix eigenvector signs for reproducible serialized coordinate maps.
        pivot=np.argmax(abs(q),axis=0);sign=np.where(q[pivot,np.arange(len(lam))]<0,-1.,1.)
        q*=sign
        cmap=factor.weights[:,None]/factor.scale*(q/lam)
        actual=(factor.kernel@cmap)*factor.weights[:,None]
        data=np.column_stack((t/scales,actual));p=a.shape[1]
        reg=np.zeros((p+len(lam),p+len(lam)))
        reg[:p,:p]=physical_ridge*np.eye(p)
        reg[p:,p:]=np.diag(factor.ridge/lam)
        floor=np.zeros(p);floor[::4]=1e-12
        report=dict(original_kernel_terms=len(kbar),retained_kernel_terms=len(lam),
            removed_kernel_terms=int((~keep).sum()),physical_terms=p,
            original_variable_count=p+len(kbar),reduced_variable_count=p+len(lam),
            cutoff=float(cutoff),platform_cutoff=float(certificate.platform_cutoff),
            gap_cutoff=float(certificate.gap_cutoff),precision_safety_factor=32.,minimum_gap_ratio=1e3,
            retained_kernel_condition=float(lam[0]/lam[-1]),
            data_kernel_orthogonality_error=float(abs(actual.T@actual-np.eye(len(lam))).max()),
            analytic_vs_actual_data_error=float(abs(actual-q).max()),
            coefficient_entries_pruned=0,observations_removed=0,
            reduction_uses_target_values=False,independent_terms_not_runtime_center_count=True)
        return cls(scales,cmap,data,reg,floor,q,lam,report)

    def query_matrix(self,physical_design,kernel_cross,weights=1.):
        a=np.asarray(physical_design,float).reshape(-1,len(self.physical_scales))
        return np.column_stack((a/self.physical_scales,np.asarray(kernel_cross)@self.kernel_map))*np.asarray(weights)

    def coefficients(self,x):
        p=len(self.physical_scales)
        return self.physical_floor+np.asarray(x[:p])/self.physical_scales,self.kernel_map@x[p:]

    def initial_from_full(self,physical,coefficients,factor):
        increment=(np.asarray(physical)-self.physical_floor)*self.physical_scales
        if np.min(increment,initial=0.)<-1e-8:raise ValueError('invalid physical checkpoint')
        residual=(factor.kernel@np.asarray(coefficients))*factor.weights
        return np.r_[np.maximum(increment,0.),self.eigenvectors.T@residual]


def regularize_quadratic_matrix(hessian):
    """One precision-defined diagonal shift; no search using fit/control errors.

    Target condition <= 1/sqrt(eps) on dimensionless, data-scaled coordinates.
    This additional Tikhonov term is explicit in the returned report.
    """
    h=np.asarray(hessian,float);h=.5*(h+h.T)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not np.isfinite(h).all():
        raise ValueError('finite square quadratic matrix required')
    e=eigvalsh(h,check_finite=True);maximum=float(e[-1]);minimum=float(e[0])
    if maximum<=0:raise ValueError('nonzero positive quadratic objective required')
    floor=np.sqrt(np.finfo(float).eps)*maximum
    shift=max(0.,floor-minimum)
    regularized=h+shift*np.eye(len(h))
    return regularized,dict(diagonal_shift=shift,minimum_eigenvalue_before=minimum,
        maximum_eigenvalue_before=maximum,minimum_eigenvalue_after=minimum+shift,
        condition_after=(maximum+shift)/(minimum+shift),target_condition=1/np.sqrt(np.finfo(float).eps),
        method='dimensionless Tikhonov shift at square-root machine precision',
        selected_from_target_errors=False)


def smooth_regularized_with_tube(data_matrix,target,shape_matrix,shape_lower,initial,
                                 regularizer,bend_matrix,bend_fixed,*,physical_count,
                                 maxiter=500,checkpoint=None):
    from .capture_constrained_global import solve_linear_constraints
    d=np.asarray(data_matrix,float);y=np.asarray(target,float);s=np.asarray(shape_matrix,float)
    b=np.asarray(shape_lower,float);bb=np.asarray(bend_matrix,float);f=np.asarray(bend_fixed,float)
    a=np.vstack((d,-d,s));rhs=np.r_[y-1.,-y-1.,b]
    h=d.T@d+regularizer+bb.T@bb;c=-d.T@y+bb.T@f
    regularized,condition=regularize_quadratic_matrix(h)
    x,report,dual=solve_linear_constraints(a,rhs,initial,bound_count=physical_count,
        hessian=regularized,linear=c,maxiter=maxiter,checkpoint=checkpoint)
    report['matrix_regularization']=condition
    return x,report,dual
