"""Recenter saved central finite differences on an independent analytic origin."""
import numpy as np


def rebase_axis_second_derivatives(derivatives, original_origin, consistent_origin, steps):
    """Correct the central value while preserving every displaced sample.

    Input shape is (2, normal_directions, *property_shape): first and second
    derivatives. With samples f(+h), f(-h), replacing f(0) adds
    2*(old_origin-new_origin)/h**2 to the second derivative only. This is an
    identity for the stored stencil, with no fitted force/property term.
    """
    values=np.asarray(derivatives,float)
    old,new=np.asarray(original_origin,float),np.asarray(consistent_origin,float)
    step=np.asarray(steps,float)
    if (values.ndim<2 or values.shape[0]!=2 or old.shape!=values.shape[2:]
            or new.shape!=old.shape or step.shape!=(values.shape[1],)
            or not all(np.all(np.isfinite(x)) for x in (values,old,new,step))
            or np.any(step<=0)):
        raise ValueError('finite paired derivative arrays, matching origins and positive direction steps required')
    result=values.copy()
    correction=2*(old-new)[None,...]/step.reshape((-1,)+(1,)*old.ndim)**2
    result[1]+=correction
    return result,dict(origin_maximum_change=float(abs(old-new).max(initial=0)),
        second_derivative_maximum_change=float(abs(correction).max(initial=0)),
        first_derivatives_unchanged=True,scope='Exact central-stencil recentering; displaced samples unchanged.')


def origin_free_second_derivative(minus_two, minus_one, plus_one, plus_two, step):
    """Second derivative from +/-h and +/-2h, without an origin value.

    This symmetric stencil is exact for cubics and has error
    5*h**2*f''''/12 + O(h**4). Its purpose is an independent control of
    a potentially inconsistent reference value, not higher-order extrapolation.
    All samples must share the same Cartesian frame and physical units.
    """
    samples=tuple(np.asarray(x,float) for x in (minus_two,minus_one,plus_one,plus_two))
    if (not np.isscalar(step) or not np.isfinite(step) or step<=0
            or any(x.shape!=samples[0].shape or not np.all(np.isfinite(x)) for x in samples)):
        raise ValueError('matching finite samples and a positive physical step required')
    return ((samples[0]-samples[1])+(samples[3]-samples[2]))/(3*step**2)
