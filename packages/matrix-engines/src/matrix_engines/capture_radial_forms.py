"""Finite-domain radial forms for saved molecular capture scans.

The exp/4/6 expression and exponent-search convention are those already used
by ContactCapturePotential and fit_contact_capture_energies. These vectorized
primitives supply joint energy/slope fits without importing a force-field
runtime. They describe a declared finite radial interval, not a collision core.
"""
import numpy as np
from .exppe_gaussian import exppe_value_derivative, double_exponential_value_derivative


def exp46_features(radius_angstrom, exponent_per_angstrom, reference_angstrom):
    r = np.asarray(radius_angstrom, float)
    b, r0 = float(exponent_per_angstrom), float(reference_angstrom)
    if not np.isfinite(r).all() or np.any(r <= 0) or not np.isfinite([b,r0]).all() or min(b,r0)<=0:
        raise ValueError('finite positive radii, exponent and reference required')
    repulsion = np.exp(-b*(r-r0))
    fourth, sixth = -(r0/r)**4, -(r0/r)**6
    values = np.column_stack((repulsion, fourth, sixth))
    derivatives = np.column_stack((-b*repulsion, -4*fourth/r, -6*sixth/r))
    return values, derivatives


def radial_value_derivative(form, radius_angstrom, parameters, *, reference_angstrom=None):
    r = np.asarray(radius_angstrom, float)
    p = np.asarray(parameters, float)
    if not np.isfinite(p).all():raise ValueError('finite radial parameters required')
    if form == 'exppe' and p.shape == (3,):
        return exppe_value_derivative(r, *p)
    if form == 'double-exponential' and p.shape == (4,):
        return double_exponential_value_derivative(r, *p)
    if form == 'exp-4-6' and p.shape == (4,) and reference_angstrom is not None:
        values, derivatives = exp46_features(r, p[0], reference_angstrom)
        if np.any(p[1:] < 0):raise ValueError('nonnegative exp/4/6 amplitudes required')
        return values@p[1:], derivatives@p[1:]
    raise ValueError('known radial form and matching parameter vector required')


def gaussian_power_exp_features(radius_angstrom, exponent_per_angstrom,
                                reference_angstrom, beta_per_angstrom=.5, repulsion_scale=1.):
    """Columns [exp repulsion, -g^4, -g^6, -g^8] and radial derivatives.

    g=reference*erf(beta*r)/r is dimensionless. Attraction columns and their
    first derivatives have finite origin limits. The exponential's radial
    slope is finite there; its Cartesian gradient at coincident centers is
    undefined, so molecular evaluators must reject that geometry.
    """
    from .exppe_gaussian import gaussian_coulomb, BOHR_ANGSTROM
    r,b,ref,beta,k=np.broadcast_arrays(*map(lambda v:np.asarray(v,float),
        (radius_angstrom,exponent_per_angstrom,reference_angstrom,beta_per_angstrom,repulsion_scale)))
    if (not all(np.isfinite(v).all() for v in (r,b,ref,beta,k)) or np.any(r<0)
        or any(np.any(v<=0) for v in (b,ref,beta,k)) or np.any(k>1)):
        raise ValueError('nonnegative radii and positive finite exponent, reference and beta required')
    sigma=1/(2*beta)
    gg,d_over_r=gaussian_coulomb(r,sigma,sigma)
    g=ref*gg/BOHR_ANGSTROM;dg=ref*d_over_r*r/BOHR_ANGSTROM
    rep=np.exp(-b*(r-k*ref))
    value=np.stack((rep,-g**4,-g**6,-g**8),axis=-1)
    derivative=np.stack((-b*rep,-4*g**3*dg,-6*g**5*dg,-8*g**7*dg),axis=-1)
    if not np.isfinite(value).all() or not np.isfinite(derivative).all():
        raise FloatingPointError('nonfinite Gaussian-power radial features')
    return value,derivative
