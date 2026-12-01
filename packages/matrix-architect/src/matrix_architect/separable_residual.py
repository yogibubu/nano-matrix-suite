"""Exact local residual Jacobian for a nonnegative separable PES fit.

The caller supplies retained, scaled observations only. Coordinate perception,
property derivatives, exclusions and physical qualification remain with their
existing owners. The linear coefficients are eliminated at every evaluation.
"""
import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.optimize import nnls


def nonnegative_projected_residual(target, offset, design, offset_jacobian,
                                  design_jacobian, *, column_scales,
                                  regularization):
    """Return augmented residual, its Jacobian and physical coefficients.

    Minimize ||offset + design*c - target||^2 + ridge*||scales*c||^2
    over c >= 0. Derivatives include the response of the active coefficients,
    including the residual-dependent term when the design changes. At active
    set boundaries this is the derivative of the current smooth branch.
    Column scales and regularization are fixed across nonlinear evaluations;
    their derivatives are not part of the supplied design Jacobian.
    """
    y, e, a, de, da, scales = map(lambda x: np.asarray(x, float),
        (target, offset, design, offset_jacobian, design_jacobian, column_scales))
    if (y.ndim != 1 or e.shape != y.shape or a.ndim != 2
            or a.shape[0] != len(y) or not a.shape[1]
            or de.ndim != 2 or de.shape[0] != len(y)
            or da.shape != (*a.shape, de.shape[1])
            or scales.shape != (a.shape[1],) or np.any(scales <= 0)
            or not np.isfinite(regularization) or regularization <= 0
            or any(not np.all(np.isfinite(v)) for v in (y,e,a,de,da,scales))):
        raise ValueError('finite compatible observations and analytic Jacobians required')
    normalized = a/scales
    derivative = da/scales[None, :, None]
    root = np.sqrt(regularization)
    augmented = np.vstack((normalized, root*np.eye(a.shape[1])))
    coefficient, _ = nnls(augmented, np.r_[y-e, np.zeros(a.shape[1])],
                          maxiter=max(1000, 50*a.shape[1]))
    error = e+normalized@coefficient-y
    direct = de+np.einsum('mnp,n->mp', derivative, coefficient)
    response = np.zeros((a.shape[1], de.shape[1]))
    active = np.flatnonzero(coefficient > 0)
    if len(active):
        q, r = qr(augmented[:, active], mode='economic')
        direct_augmented = np.vstack((direct, np.zeros((a.shape[1], de.shape[1]))))
        first = solve_triangular(r, q.T@direct_augmented)
        contraction = np.einsum('mnp,m->np', derivative[:, active], error)
        second = solve_triangular(r, solve_triangular(r.T, contraction, lower=True))
        response[active] = -first-second
    residual = np.r_[error, root*coefficient]
    jacobian = np.vstack((direct+normalized@response, root*response))
    return residual, jacobian, coefficient/scales
