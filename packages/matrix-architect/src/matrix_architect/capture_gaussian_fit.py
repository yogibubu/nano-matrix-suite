"""Constrained Gaussian-charge/residual fitting on existing E/G records.

Pair kernels are supplied by the ZAFF electrostatic owner. Linear charge
constraints encode fragment charges and ORACLE equivalences. Excluded
configurations never enter optimization, normalization, or regularization.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import null_space, cho_factor, cho_solve, qr, solve_triangular
from scipy.optimize import lsq_linear, minimize, nnls, LinearConstraint


def gaussian_interaction_blocks(xyz_angstrom, atomic_numbers, fragments,
                                gradient_directions, *, width_scale=1.):
    """Unit-charge E/G kernels of total electrostatics minus isolated fragments.

    This subtraction leaves every cross pair, without topology exclusions.
    The parent total fields retain every intrafragment pair as well.
    """
    from matrix_zaff.nonbonded import gaussian_electrostatic_pair_components
    xyz = np.asarray(xyz_angstrom, float)
    frames = np.asarray(gradient_directions, float)
    indices = tuple(tuple(map(int, f)) for f in fragments)
    flat = [a for f in indices for a in f]
    if (xyz.ndim != 3 or xyz.shape[-1] != 3 or not np.all(np.isfinite(xyz))
            or sorted(flat) != list(range(xyz.shape[1])) or any(not f for f in indices)
            or frames.ndim != 3 or frames.shape[0] != len(xyz)
            or frames.shape[2] != xyz.shape[1]*3 or not np.all(np.isfinite(frames))):
        raise ValueError('finite geometries, tangent frames and a complete fragment partition required')
    owners = {a: k for k, f in enumerate(indices) for a in f}
    pairs = tuple((a, b) for a in range(xyz.shape[1]) for b in range(a+1, xyz.shape[1])
                  if owners[a] != owners[b])
    blocks = np.zeros((len(xyz), 1+frames.shape[1], len(pairs)))
    for k, x in enumerate(xyz):
        kernels = gaussian_electrostatic_pair_components(
            x/.529177210903, atomic_numbers, width_scale=width_scale)
        for j, pair in enumerate(pairs):
            e, g, _ = kernels[pair]
            blocks[k, 0, j] = e
            blocks[k, 1:, j] = frames[k] @ g
    return pairs, blocks


def fit_gaussian_charge_residual(pair_blocks, pairs, residual_blocks, targets, *,
        initial_charges, charge_constraint_matrix, charge_constraint_values,
        validation_indices, residual_lower_bounds=None, residual_upper_bounds=None,
        regularization=1.e-4, charge_prior_weight=1.e-3,
        observation_scales=None, max_iterations=300, maximum_abs_charge_e=2.):
    """Variable projection: nonlinear charges and bounded linear residual.

    The charge prior is explicit, not an assertion that optimized charges are
    CM5. Gaussian widths stay fixed. A fit passing E/G checks still requires
    physical-domain checks before use for production fluxes.
    """
    kernel, design, y = map(lambda a: np.asarray(a, float),
                            (pair_blocks, residual_blocks, targets))
    q0 = np.asarray(initial_charges, float)
    constraints = np.asarray(charge_constraint_matrix, float)
    values = np.asarray(charge_constraint_values, float)
    held = np.asarray(validation_indices)
    if (kernel.ndim != 3 or design.ndim != 3 or y.shape != kernel.shape[:2]
            or design.shape[:2] != y.shape or kernel.shape[2] != len(pairs)
            or q0.ndim != 1 or constraints.ndim != 2 or constraints.shape[1] != len(q0)
            or values.shape != (len(constraints),) or held.ndim != 1 or not len(held)
            or held.dtype.kind not in 'iu' or len(set(held)) != len(held)
            or np.any(held < 0) or np.any(held >= len(y))
            or min(regularization, charge_prior_weight) <= 0
            or not np.isfinite(maximum_abs_charge_e) or maximum_abs_charge_e <= 0
            or any(not np.all(np.isfinite(v)) for v in (kernel, design, y, q0, constraints, values))):
        raise ValueError('finite compatible blocks, charges, constraints and excluded indices required')
    pairs = np.asarray(pairs, int)
    if pairs.shape != (kernel.shape[2], 2) or np.any(pairs < 0) or np.any(pairs >= len(q0)):
        raise ValueError('valid atom pairs required')
    train = np.array([i for i in range(len(y)) if i not in held])
    if not len(train):
        raise ValueError('training configurations required')
    correction = np.linalg.lstsq(constraints, values-constraints@q0, rcond=None)[0]
    reference = q0+correction
    if not np.allclose(constraints@reference, values, atol=1.e-11, rtol=0):
        raise ValueError('inconsistent charge constraints')
    free = null_space(constraints)
    scales = np.ones(y.shape[1]) if observation_scales is None else np.asarray(observation_scales, float)
    if scales.shape != (y.shape[1],) or np.any(scales <= 0) or not np.all(np.isfinite(scales)):
        raise ValueError('positive observation scales required')
    a = (design[train]*scales[None, :, None]).reshape(-1, design.shape[2])
    norm = np.maximum(np.linalg.norm(a, axis=0), 1.e-30)
    a /= norm
    k = (kernel[train]*scales[None, :, None]).reshape(-1, kernel.shape[2])
    target = (y[train]*scales).ravel()
    nc = design.shape[2]
    lower = np.full(nc, -np.inf) if residual_lower_bounds is None else np.asarray(residual_lower_bounds, float)*norm
    upper = np.full(nc, np.inf) if residual_upper_bounds is None else np.asarray(residual_upper_bounds, float)*norm
    if lower.shape != (nc,) or upper.shape != (nc,) or np.any(lower >= upper):
        raise ValueError('compatible ordered coefficient bounds required')
    augmented = np.vstack((a, np.sqrt(regularization)*np.eye(nc)))
    unconstrained = np.all(np.isneginf(lower)) and np.all(np.isposinf(upper))
    dual_factor = cho_factor(a@a.T+regularization*np.eye(len(a))) if unconstrained else None
    nonnegative = np.isfinite(lower)
    separable = (not unconstrained and np.all(lower[nonnegative] == 0.)
                 and np.all(np.isneginf(lower[~nonnegative]))
                 and np.all(np.isposinf(upper)) and np.any(~nonnegative))
    if separable:
        # Eliminate the free residual once, rather than refactor hundreds
        # of columns at every nonlinear charge iteration.
        uq, ur = qr(augmented[:, ~nonnegative], mode='economic')
        positive = augmented[:, nonnegative]
        projected_positive = positive-uq@(uq.T@positive)
    prior = float(charge_prior_weight)

    def solve(z, details=False):
        charges = reference+free@z
        product = charges[pairs[:, 0]]*charges[pairs[:, 1]]
        rhs = target-k@product
        if unconstrained:
            coefficient = a.T@cho_solve(dual_factor, rhs)
        elif separable:
            rhs_augmented = np.r_[rhs, np.zeros(nc)]
            projected_rhs = rhs_augmented-uq@(uq.T@rhs_augmented)
            pos, _ = nnls(projected_positive, projected_rhs, maxiter=2000)
            coefficient = np.zeros(nc)
            coefficient[nonnegative] = pos
            coefficient[~nonnegative] = solve_triangular(
                ur, uq.T@(rhs_augmented-positive@pos))
        else:
            fit = lsq_linear(augmented, np.r_[rhs, np.zeros(nc)], bounds=(lower, upper),
                             method='bvls', tol=1.e-11, max_iter=2000)
            if not fit.success:
                raise RuntimeError('bounded residual solve failed')
            coefficient = fit.x
        error = a@coefficient-rhs
        value = .5*(error@error+regularization*(coefficient@coefficient)+prior*(z@z))
        dq = (charges[pairs[:, 1], None]*free[pairs[:, 0]]
              + charges[pairs[:, 0], None]*free[pairs[:, 1]])
        gradient = (k@dq).T@error+prior*z
        return (charges, coefficient/norm) if details else (value, gradient)

    if free.shape[1]:
        objective_scale = max(float(target@target), 1.)
        def scaled(z):
            value, gradient = solve(z)
            return value/objective_scale, gradient/objective_scale
        limits = LinearConstraint(free, -maximum_abs_charge_e-reference,
                                  maximum_abs_charge_e-reference)
        result = minimize(scaled, np.zeros(free.shape[1]), jac=True, method='SLSQP',
                          constraints=(limits,),
                          options=dict(maxiter=max_iterations, ftol=1.e-13))
        z, success, iterations = result.x, bool(result.success), int(result.nit)
    else:
        z, success, iterations = np.zeros(0), True, 0
    charges, coefficients = solve(z, True)
    if np.max(abs(charges)) > maximum_abs_charge_e+1.e-8:
        raise ValueError('charge constraints are incompatible with the declared charge bounds')
    prediction = kernel@(charges[pairs[:, 0]]*charges[pairs[:, 1]])+design@coefficients
    error = prediction-y
    def stats(ix):
        return dict(energy_max_hartree=float(abs(error[ix, 0]).max()),
                    tangent_gradient_max_hartree_per_bohr=float(abs(error[ix, 1:]).max()),
                    energy_rms_hartree=float(np.sqrt(np.mean(error[ix, 0]**2))))
    report = dict(training=stats(train), validation=stats(held),
                  optimizer_converged=success, iterations=iterations,
                  charge_constraint_residual=float(np.max(abs(constraints@charges-values))),
                  regularization=float(regularization), charge_prior_weight=prior,
                  maximum_abs_charge_e=float(maximum_abs_charge_e),
                  excluded_targets_used_for_selection=False, qualified=False,
                  qualification_reason='physical-domain qualification is separate from E/G fitting')
    return charges, coefficients, report
