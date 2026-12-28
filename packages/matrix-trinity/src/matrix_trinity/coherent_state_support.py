"""Controlled sparse supports for coherent transition amplitudes.

This is a numerical wavefunction approximation. Molecular operators, phases,
root energies and initial populations are retained. Observable convergence
must be checked independently; discarded coefficient norm is not a rate error.
"""
import numpy as np
from scipy.sparse import csc_matrix,issparse


def compact_root_columns(coefficients, omitted_norm_tolerance):
    """Drop the smallest components within a cumulative relative norm budget.

    Each retained column has its original norm. Complex phases are unchanged.
    The returned wavefunction error includes this normalization step.
    """
    tolerance=float(omitted_norm_tolerance)
    if not np.isfinite(tolerance) or not 0<=tolerance<1:
        raise ValueError('A finite omitted-norm tolerance in [0,1) is required')
    sparse_input=issparse(coefficients)
    if sparse_input:
        c=coefficients.tocsc(copy=True)
        c.sum_duplicates();c.eliminate_zeros();c.sort_indices()
    else:c=np.asarray(coefficients)
    if c.ndim!=2 or min(c.shape)<1:
        raise ValueError('Nonempty finite coefficient columns are required')
    c=c.astype(np.result_type(c.dtype,np.float64),copy=False)
    original_nonzero=0
    values=[];rows=[];pointer=[0];removed=[];errors=[]
    for j in range(c.shape[1]):
        if sparse_input:
            lo,hi=c.indptr[j:j+2];v=c.data[lo:hi];ix=c.indices[lo:hi]
        else:
            ix=np.flatnonzero(c[:,j]);v=c[ix,j]
        if not np.all(np.isfinite(v)):raise ValueError('Finite coefficient columns required')
        original_nonzero+=len(v)
        weight=abs(v)**2;total=float(weight.sum())
        if total<=0:raise ValueError('Zero-norm root column')
        order=np.argsort(weight,kind='stable')
        drop=(np.empty(0,dtype=int) if tolerance==0 else
              order[np.cumsum(weight[order])<=tolerance*tolerance*total])
        keep=np.ones(len(v),bool);keep[drop]=False
        lost=float(weight[drop].sum()/total)
        scale=1. if lost==0 else 1/np.sqrt(1-lost)
        values.extend(v[keep]*scale);rows.extend(ix[keep]);pointer.append(len(values))
        removed.append(np.sqrt(lost))
        errors.append(np.sqrt(2*lost/(1+np.sqrt(1-lost))))
    result=csc_matrix((np.asarray(values,dtype=c.dtype),np.asarray(rows),np.asarray(pointer)),shape=c.shape)
    return result,dict(omitted_norm_tolerance=tolerance,original_nonzero_coefficients=original_nonzero,
        retained_nonzero_coefficients=int(result.nnz),
        maximum_removed_relative_norm=max(removed),maximum_normalized_root_error=max(errors),
        median_root_support=float(np.median(np.diff(result.indptr))),
        maximum_root_support=int(np.diff(result.indptr).max()))


def path_kernel_bounds(reference_rates, approximate_rates, reference_visits):
    """Finite downward-path TV bounds from a reference-visit coupling sum.

    Sum of reference visits times each local kernel TV bounds the probability
    of a first differing event. A separate bound includes exponential holding
    times; neither bound is a bound on an unbounded mean cooling time.
    Rates are [model, lower, source]. Terminal outcomes are explicit.
    """
    a=np.asarray(reference_rates,dtype=float);b=np.asarray(approximate_rates,dtype=float);v=np.asarray(reference_visits,dtype=float)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1]!=a.shape[2] or v.shape!=(a.shape[0],a.shape[2]):
        raise ValueError('Matched square rate kernels and reference visits required')
    if any(not np.all(np.isfinite(x)) or np.any(x<0) for x in (a,b,v)):
        raise ValueError('Finite nonnegative rates and visits required')
    if np.any(np.tril(a)!=0) or np.any(np.tril(b)!=0):
        raise ValueError('Strictly downward kernels in ascending energy order required')
    ga=a.sum(axis=1);gb=b.sum(axis=1)
    pa=np.divide(a,ga[:,None,:],out=np.zeros_like(a),where=ga[:,None,:]>0)
    pb=np.divide(b,gb[:,None,:],out=np.zeros_like(b),where=gb[:,None,:]>0)
    tv=.5*(abs(pa-pb).sum(axis=1)+abs((ga==0).astype(float)-(gb==0).astype(float)))
    waiting=np.zeros_like(ga);both=(ga>0)&(gb>0)
    log_ratio=abs(np.log(ga[both])-np.log(gb[both]))
    fraction=np.ones_like(log_ratio);moderate=(log_ratio>0)&(log_ratio<700)
    fraction[moderate]=log_ratio[moderate]/np.expm1(log_ratio[moderate])
    fraction[log_ratio>=700]=0.
    waiting[both]=np.exp(-fraction)*(-np.expm1(-log_ratio))
    return dict(sequence_tv_upper_bound=np.minimum(1.,(v*tv).sum(axis=1)).tolist(),
        sequence_and_waiting_tv_upper_bound=np.minimum(1.,(v*np.minimum(1.,tv+waiting)).sum(axis=1)).tolist(),
        maximum_branching_tv=tv.max(axis=1).tolist())
