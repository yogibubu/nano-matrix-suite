"""Exact canonical replay for state-dependent rigid spectral shifts."""
import numpy as np


def shift_canonical_channel_integrals(integrals, shifts_cm, inverse_temperatures, *,
                                      endpoint_thresholds_cm, fixed_floor_cm):
    """Shift each entire channel potential and its local core by the same amount.

    If P_new(E)=P_old(E-delta), the canonical integral gains exp(-beta*delta).
    This identity requires the channel endpoint threshold to remain above the
    fixed reactant floor before and after the shift. Otherwise replay is
    rejected: the truncated integral must be recomputed. The caller must keep
    channel shape, mass, local slopes, transmission and sector convolution
    unchanged. This is exact for this declared rigid-shift model, not a claim
    that a saddle spectral correction is constant along a physical IRC.
    """
    a=np.asarray(integrals,float);delta=np.asarray(shifts_cm,float)
    beta=np.asarray(inverse_temperatures,float);end=np.asarray(endpoint_thresholds_cm,float)
    floor=float(fixed_floor_cm)
    if (a.ndim<2 or delta.shape!=(len(a),) or end.shape!=delta.shape
            or beta.ndim!=1 or not len(beta) or a.shape[-1]!=len(beta)
            or not all(np.all(np.isfinite(v))for v in (a,delta,beta,end))
            or np.any(a<0) or np.any(beta<=0) or not np.isfinite(floor)):
        raise ValueError('finite state-resolved positive canonical integrals and matching shifts/thresholds required')
    if np.any(end<floor) or np.any(end+delta<floor):
        raise ValueError('fixed floor clips a shifted channel; canonical integral must be recomputed')
    shape=(len(delta),)+(1,)*(a.ndim-2)+(len(beta),)
    with np.errstate(over='raise',invalid='raise'):
        try:result=a*np.exp(-delta[:,None]*beta).reshape(shape)
        except FloatingPointError as e:raise ValueError('spectral replay exceeds finite numerical range')from e
    return result
