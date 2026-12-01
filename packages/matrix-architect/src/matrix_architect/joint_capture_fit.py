"""Joint native common-field and nonnegative local-residual fitting.

Coordinate jets, native field functions and electronic acquisition remain with
existing owners. The common field is re-evaluated at every nonlinear step;
local coefficients are eliminated using the exact active-set response. Entire
excluded configurations are absent from the objective and regularization scales.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize

from .separable_residual import nonnegative_projected_residual


@dataclass(frozen=True)
class JointCaptureFit:
    common_parameters: np.ndarray
    local_coefficients: np.ndarray
    predictions: np.ndarray
    report: dict


def fit_joint_common_local(observations, local_design, common_provider, *,
                           training_indices, initial_parameters, bounds,
                           row_weights=None, regularization=1.e-5,
                           parameter_regularizer=None, maximum_evaluations=500,
                           callback=None, method='trf', design_provider=None):
    """Fit E/G rows using a supplied differentiable common-field provider.

    ``common_provider(parameters, indices)`` returns observation values and their
    parameter Jacobian with shapes (N, O), (N, O, P). ``local_design`` is (N,O,C)
    and already includes smooth partition derivatives. Nonnegative local
    coefficients preserve the signs encoded in the native basis. A supplied
    parameter regularizer returns residual and exact Jacobian independently of
    excluded observations. Bounds constrain the nonlinear physical parameters.
    Optional ``design_provider(parameters, indices)`` supplies parameter-dependent
    native basis values and their full Jacobian; column scales are fixed at the
    initial retained design. This allows refitting common attraction strengths
    while local positive multipliers are optimized simultaneously.
    """
    y, a, initial = map(lambda v: np.asarray(v, float),
                        (observations, local_design, initial_parameters))
    train = np.asarray(training_indices)
    if (y.ndim != 2 or a.ndim != 3 or a.shape[:2] != y.shape or not a.shape[2]
            or initial.ndim != 1 or not len(initial) or not callable(common_provider)
            or train.ndim != 1 or not len(train) or train.dtype.kind not in 'iu'
            or len(set(train)) != len(train) or np.any(train < 0) or np.any(train >= len(y))
            or any(not np.all(np.isfinite(v)) for v in (y, a, initial))
            or not isinstance(maximum_evaluations, int) or maximum_evaluations < 1
            or method not in ('trf', 'lbfgsb')):
        raise ValueError('finite E/G design, retained configuration indices and parameter seed required')
    weights = np.ones_like(y) if row_weights is None else np.asarray(row_weights, float)
    if weights.shape != y.shape or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError('finite positive observation weights required')
    design = (a[train]*weights[train, :, None]).reshape(-1, a.shape[2])
    if design_provider is not None:
        initial_design, _ = design_provider(initial, train)
        design = (np.asarray(initial_design)*weights[train, :, None]).reshape(-1, a.shape[2])
    target = (y[train]*weights[train]).ravel()
    scales = np.maximum(np.linalg.norm(design, axis=0), 1.e-30)
    npar = len(initial)
    zero_design_jacobian = np.zeros((*design.shape, npar))
    calls = 0
    cache = None

    def evaluate(theta):
        nonlocal cache, calls
        if cache is not None and np.array_equal(theta, cache[0]):
            return cache[1:]
        offset, jac = map(lambda v: np.asarray(v, float), common_provider(theta, train))
        if (offset.shape != y[train].shape or jac.shape != (*offset.shape, npar)
                or not np.all(np.isfinite(offset)) or not np.all(np.isfinite(jac))):
            raise ValueError('common-field provider must return finite matching observations and Jacobian')
        current_design, current_design_jacobian = design, zero_design_jacobian
        if design_provider is not None:
            values, da = map(lambda v: np.asarray(v, float), design_provider(theta, train))
            if (values.shape != (*offset.shape, a.shape[2])
                    or da.shape != (*values.shape, npar)
                    or not np.all(np.isfinite(values)) or not np.all(np.isfinite(da))):
                raise ValueError('native design provider must return finite matching basis and Jacobian')
            current_design = (values*weights[train, :, None]).reshape(-1, a.shape[2])
            current_design_jacobian = (da*weights[train, :, None, None]).reshape(-1, a.shape[2], npar)
        residual, derivative, coefficients = nonnegative_projected_residual(
            target, (offset*weights[train]).ravel(), current_design,
            (jac*weights[train, :, None]).reshape(-1, npar), current_design_jacobian,
            column_scales=scales, regularization=regularization)
        if parameter_regularizer is not None:
            penalty, dp = map(lambda v: np.asarray(v, float), parameter_regularizer(theta))
            if (penalty.ndim != 1 or dp.shape != (len(penalty), npar)
                    or not np.all(np.isfinite(penalty)) or not np.all(np.isfinite(dp))):
                raise ValueError('finite parameter-only residual and Jacobian required')
            residual, derivative = np.r_[residual, penalty], np.vstack((derivative, dp))
        calls += 1
        if callback is not None:
            callback(calls, theta.copy(), coefficients.copy(), float(residual@residual))
        cache = (np.array(theta, copy=True), residual, derivative, coefficients)
        return cache[1:]

    # Check the actual projected E/G residual, including active coefficients.
    direction = np.random.default_rng(479).normal(size=npar)
    direction /= np.linalg.norm(direction)
    analytic = evaluate(initial)[1]@direction
    checks = []
    consecutive = 0
    for step in 10.**-np.arange(6, 12):
        numeric = (evaluate(initial+step*direction)[0]-evaluate(initial-step*direction)[0])/(2*step)
        relative = float(np.linalg.norm(analytic-numeric)/max(np.linalg.norm(numeric), 1.e-12))
        checks.append(dict(step=float(step), relative_error=relative))
        consecutive = consecutive+1 if relative <= 1.e-4 else 0
        if consecutive >= 2:
            break
    if consecutive < 2:
        raise ValueError('joint common/local residual Jacobian failed its independent check')
    relative = max(c['relative_error'] for c in checks[-2:])
    if method == 'trf':
        solution = least_squares(lambda p: evaluate(p)[0], initial,
            jac=lambda p: evaluate(p)[1], bounds=bounds, method='trf',
            max_nfev=maximum_evaluations, ftol=1.e-10, xtol=1.e-10, gtol=1.e-8,
            x_scale='jac')
    else:
        low = np.broadcast_to(np.asarray(bounds[0], float), initial.shape)
        high = np.broadcast_to(np.asarray(bounds[1], float), initial.shape)
        # Equilibrate stiff charge-response and local-field columns without
        # magnifying nearly null directions. The objective and bounds stay
        # unchanged in physical parameter units.
        parameter_scales = 1/np.maximum(np.linalg.norm(evaluate(initial)[1], axis=0), 1.)
        def objective(u):
            r, j, _ = evaluate(u*parameter_scales)
            return float(r@r)/2, (j.T@r)*parameter_scales
        solution = minimize(objective, initial/parameter_scales, jac=True, method='L-BFGS-B',
            bounds=list(zip(low/parameter_scales, high/parameter_scales)), options=dict(maxfun=maximum_evaluations,
            maxiter=maximum_evaluations, ftol=1.e-13, gtol=1.e-8, maxls=30))
        solution.x = solution.x*parameter_scales
    residual, derivative, coefficients = evaluate(solution.x)
    gradient = derivative.T@residual
    low = np.broadcast_to(np.asarray(bounds[0], float), initial.shape)
    high = np.broadcast_to(np.asarray(bounds[1], float), initial.shape)
    at_lower = solution.x <= low+1.e-7*np.where(np.isfinite(low), np.maximum(1., abs(low)), 0.)
    at_upper = solution.x >= high-1.e-7*np.where(np.isfinite(high), np.maximum(1., abs(high)), 0.)
    projected_gradient = gradient.copy()
    projected_gradient[(at_lower & (gradient > 0)) | (at_upper & (gradient < 0))] = 0.
    offset, _ = common_provider(solution.x, np.arange(len(y)))
    final_design = a if design_provider is None else np.asarray(design_provider(solution.x, np.arange(len(y)))[0])
    prediction = np.asarray(offset)+final_design@coefficients
    data_objective = float(np.sum(((prediction[train]-y[train])*weights[train])**2))
    linear_objective = float(regularization*np.sum((scales*coefficients)**2))
    parameter_objective = (0. if parameter_regularizer is None else
                           float(np.sum(np.asarray(parameter_regularizer(solution.x)[0])**2)))
    return JointCaptureFit(solution.x.copy(), coefficients.copy(), prediction, dict(
        optimizer_converged=bool(solution.success), optimizer_message=str(solution.message),
        optimizer_evaluations=int(solution.nfev), objective=float(residual@residual),
        data_objective=data_objective,
        linear_regularization_objective=linear_objective,
        parameter_regularization_objective=parameter_objective,
        optimizer_method=method,
        projected_gradient_max=float(np.max(abs(projected_gradient))),
        active_parameter_bounds=int(np.count_nonzero(at_lower | at_upper)),
        gradient_max=float(np.max(abs(gradient))),
        projected_jacobian_relative_error=relative, common_parameters=npar,
        parameter_jacobian_checks=checks,
        local_candidate_coefficients=len(coefficients),
        local_active_coefficients=int(np.count_nonzero(coefficients)),
        retained_configurations=len(train), excluded_targets_used_for_fit=False,
        common_field_frozen=False, physical_field_qualified=False))
