"""Assigned-spectrum refinement of affine contracted Hermitian blocks.

This interface accepts already contracted molecular operators. The common
spectral optimizer, Hellmann--Feynman response and overlap assignments are
shared with the other LOCK fitting paths; no molecular model is constructed.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from .spin_hyperfine import hellmann_feynman_diagonal
from .qm_subspace_fit import fit_identifiable_qm_subspaces


def fit_affine_level_blocks(blocks, observations, initial, lower, upper, scales,
                            *, parameter_names=None, max_nfev=80, coefficient_map=None,
                            coefficient_jacobian=None, predicate_values=None,
                            predicate_sigmas=None, predicate_covariance=None,
                            frequency_offsets=None, predicate_indices=None):
    """Fit common offsets in H_b(x)=H_b+sum_p x_p D_bp.

    blocks maps keys to (H, D), with D shaped (parameters, levels, levels).
    Each observation is (upper_key, upper_index, lower_key, lower_index,
    frequency, uncertainty). Level identities refer to the supplied basis
    columns; eigenvectors are associated by maximum overlap with those
    columns, never by proximity to the observed frequencies. The intended
    basis is a contracted, nearly eigenstate representation. Numerical
    sufficiency of that contraction must be checked against the source model.
    Optional predicate_indices selects the physical parameters to which the
    supplied predicate means, uncertainties and covariance apply. By default
    the predicates apply to the entire physical vector.
    """
    initial=np.asarray(initial,float);npar=len(initial);validated={}
    if (coefficient_map is None)!=(coefficient_jacobian is None):raise ValueError('Both coefficient map and Jacobian are required')
    cmap=(lambda x:x) if coefficient_map is None else coefficient_map
    cjac=(lambda x:np.eye(npar)) if coefficient_jacobian is None else coefficient_jacobian
    ncoeff=len(np.asarray(cmap(initial)))
    from matrix_numerics.least_squares import CovarianceWhitening
    penalty=None
    if predicate_values is not None or predicate_sigmas is not None or predicate_indices is not None:
        indices = np.arange(npar) if predicate_indices is None else np.asarray(predicate_indices)
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices >= npar) or np.unique(indices).size != indices.size):
            raise ValueError('Predicate indices must select distinct physical parameters')
        mean=np.asarray(predicate_values,float);std=np.asarray(predicate_sigmas,float)
        if mean.shape!=indices.shape or std.shape!=indices.shape or not np.all(np.isfinite(mean)):
            raise ValueError('Matching finite QM predicates required')
        penalty=CovarianceWhitening(std,predicate_covariance)
        penalty_jacobian = penalty.apply(np.eye(npar)[indices])
    for key,block in blocks.items():
        h,derivatives=block[:2];reference=None if len(block)==2 else np.asarray(block[2],complex)
        h=np.asarray(h,complex);ds=np.asarray(derivatives,complex)
        if (h.ndim!=2 or h.shape[0]!=h.shape[1] or not len(h)
                or ds.shape!=(ncoeff,)+h.shape
                or not all(np.all(np.isfinite(v)) for v in (h,ds))
                or not np.allclose(h,h.conj().T,atol=1e-8,rtol=1e-12)
                or not np.allclose(ds,ds.conj().swapaxes(-1,-2),atol=1e-9,rtol=1e-12)):
            raise ValueError('Finite Hermitian affine blocks required')
        if reference is not None and (reference.ndim!=2 or reference.shape[0]!=len(h) or not reference.shape[1] or not np.allclose(reference.conj().T@reference,np.eye(reference.shape[1]),atol=1e-8)):
            raise ValueError('Orthonormal reference endpoint columns required')
        validated[key]=(h,ds,reference)
    observations=tuple(observations)
    if not observations:raise ValueError('Assigned observations required')
    for uk,ui,lk,li,f,s in observations:
        if (uk not in validated or lk not in validated
                or not 0<=ui<len(validated[uk][0]) or not 0<=li<len(validated[lk][0])
                or not np.isfinite(f) or not np.isfinite(s) or s<=0):
            raise ValueError('Valid endpoint identities and positive uncertainties required')
    observed=np.array([r[4] for r in observations]);sigma=np.array([r[5] for r in observations])
    offsets=np.zeros(len(observations)) if frequency_offsets is None else np.asarray(frequency_offsets,float)
    if offsets.shape!=observed.shape or not np.all(np.isfinite(offsets)):raise ValueError('Finite matching source-frequency corrections required')
    cache={}
    def evaluate(x):
        key=np.asarray(x,float).tobytes()
        if key==cache.get('key'):return cache['predictions'],cache['jacobian']
        levels={};responses={};minimum=1.
        coefficients=np.asarray(cmap(x),float);chain=np.asarray(cjac(x),float)
        if coefficients.shape!=(ncoeff,) or chain.shape!=(ncoeff,npar) or not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(chain)):raise ValueError('Finite matching physical coefficient map required')
        for label,(h,ds,reference) in validated.items():
            count=len(h) if reference is None else reference.shape[1]
            e,v=eigh(h+np.einsum('p,pij->ij',coefficients,ds),subset_by_index=(0,count-1),check_finite=False)
            overlap=v if reference is None else reference.conj().T@v
            ri,ci=linear_sum_assignment(-abs(overlap)**2);order=ci[np.argsort(ri)]
            e=e[order];v=v[:,order]
            minimum=min(minimum,float(np.min(abs(overlap[np.arange(count),order])**2)))
            levels[label]=e
            responses[label]=hellmann_feynman_diagonal(v,ds).T@chain
        pred=np.array([levels[uk][ui]-levels[lk][li] for uk,ui,lk,li,_,_ in observations])
        jac=np.array([responses[uk][ui]-responses[lk][li] for uk,ui,lk,li,_,_ in observations])
        pred+=offsets
        cache.update(key=key,predictions=pred,jacobian=jac,minimum_parent_weight=minimum)
        return pred,jac
    def fun(x):
        data=(evaluate(x)[0]-observed)/sigma
        return data if penalty is None else np.r_[data,penalty.apply(x[indices]-mean)]
    def jac(x):
        data=evaluate(x)[1]/sigma[:,None]
        return data if penalty is None else np.vstack([data,penalty_jacobian])
    result=fit_identifiable_qm_subspaces(fun,jac,initial,lower,upper,scales,
        data_count=len(observations),minimum_singular_value=0.,max_nfev=max_nfev,
        parameter_names=parameter_names)
    predictions,jacobian=evaluate(result.x)
    return dict(result=result,predictions=predictions,jacobian=jacobian,
                residuals=predictions-observed,minimum_parent_weight=cache['minimum_parent_weight'])
