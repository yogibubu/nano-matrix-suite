"""Canonical variational passage on supplied stable transverse path fields.

Use this path formulation when a fixed electronic-saddle normal form does
not certify its whole bath. No local channel is deleted, reflected or clipped.
The caller supplies partition functions, physical path support and its model.
"""
import numpy as np
from .rates import C_CM_S,HC_OVER_KB_CM_K


def canonical_variational_path_flux(arc, electronic_cm, log_transverse_partition,
        *, temperatures_K, log_reactant_partition, log_external_partition_ratio=None,
        path_degeneracy=1.):
    """Minimum positive canonical flux on a common declared path grid.

    log_transverse_partition includes its ground energy once. External ratios
    contain rotation/translation in the caller's units; no reactant ZPE or
    dividing-surface partition is inserted implicitly. Grid refinement and
    physical tails must be checked separately from this finite computation.
    """
    s=np.asarray(arc,float);V=np.asarray(electronic_cm,float);T=np.asarray(temperatures_K,float)
    q=np.asarray(log_reactant_partition,float);z=np.asarray(log_transverse_partition,float)
    if (s.ndim!=1 or len(s)<3 or V.shape!=s.shape or np.any(np.diff(s)<=0)
            or T.ndim!=1 or not len(T) or np.any(T<=0) or q.shape!=T.shape
            or z.shape!=(len(s),len(T))
            or not all(np.all(np.isfinite(v)) for v in [s,V,T,q,z])):
        raise ValueError('ordered path and matching finite partition/temperature arrays required')
    external=np.zeros_like(z) if log_external_partition_ratio is None else np.asarray(log_external_partition_ratio,float)
    if external.shape!=z.shape or not np.all(np.isfinite(external)):
        raise ValueError('matching finite external partition ratios required')
    if isinstance(path_degeneracy,bool) or not np.isfinite(path_degeneracy) or path_degeneracy<=0:
        raise ValueError('positive finite path degeneracy required')
    beta=HC_OVER_KB_CM_K/T
    rows=np.log(path_degeneracy*C_CM_S/beta)[None,:]+z+external-beta[None,:]*V[:,None]-q[None,:]
    indices=np.argmin(rows,axis=0)
    if np.any((indices==0)|(indices==len(s)-1)):
        raise ValueError('variational dividing surface is at a path endpoint: extend the path')
    logs=rows[indices,np.arange(len(T))]
    return dict(schema='matrix.kinetics.canonical_variational_path.v1',temperatures_K=T,
        rates=np.exp(logs),log_rates=logs,dividing_surface_indices=indices,
        dividing_surface_arc=s[indices],log_surface_rates=rows,
        full_supplied_bath_retained=True,finite_path_grid=True,
        partition_origin='ground energy included once in supplied transverse log partition',
        fixed_saddle_action_inversion=False,physical_path_support_certified=False)


def fixed_saddle_or_path_route(normal_form,bath_states,action_interval,*,matrix_controls=None):
    """Select a certified formulation, without modifying the local normal form.

    A failure of matrix monotonicity routes the ENTIRE supplied bath to the
    canonical path method. Other errors (invalid inputs, budgets, etc.) remain
    errors. A path calculation needs actual path fields; this is not a rate.
    """
    from .canonical_sctst_sparse import sparse_canonical_operator
    try:
        _,_,slope=sparse_canonical_operator(normal_form,bath_states,action_interval,**(matrix_controls or {}))
        return dict(route='canonical_sctst',minimum_certified_slope_cm=slope,
                    requires_path_fields=False,channels_removed=False)
    except ValueError as error:
        if 'monotonicity not certified' not in str(error):raise
        return dict(route='canonical_variational_path',reason=str(error),
                    requires_path_fields=True,channels_removed=False,
                    local_energy_polynomial_modified=False)
