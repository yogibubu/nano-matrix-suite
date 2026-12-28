"""Constrained fitting of globally positive radial forces, independent of chemistry."""
from dataclasses import asdict
from math import isfinite

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import least_squares
from scipy.special import roots_jacobi

from matrix_zaff.radial_positive import PositiveForceInversePowerPotential


def fit_positive_force_report(report, parent, jet, splits):
    """Fit training data; select a support; open holdout once, never retune.

    The exact De constraint is a sphere in orthonormal polynomial coefficients.
    k2/k3/k4 are imposed algebraically, and positivity holds for every r>0.
    The retained weighted Jacobian is checked on the sphere's tangent space.
    """
    from .radial_fit import radial_fit_metrics

    if len(jet) != 5 or jet[0] != 0 or jet[1] != 0 or jet[2] <= 0 or parent.asymptote <= 0:
        report['reasons'].append('positive_force_requires_stationary_zero_reference_and_complete_quartic_jet')
        return report
    settings = report['settings']; maximum = settings['maximum_terms']
    report['selection_policy'] = 'first passing identifiable tested support; no global sparsity claim'
    epsilon = float(settings.get('positive_force_epsilon', 1e-6))
    if not isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError('positive_force_epsilon must lie strictly between zero and one')
    requested = settings.get('required_tail_power')
    decays = (1, 2, 4, 8) if requested is None else (int(requested),)
    if requested is not None and (requested != int(requested) or requested < 1):
        report['reasons'].append('positive_force_requires_integer_tail_power')
        return report
    r = parent.reference; depth = parent.asymptote; a = jet[2]*r*r
    j3 = jet[3]*r**3+6*a; j4 = jet[4]*r**4+12*jet[3]*r**3+36*a
    tolerances = [settings[k+'_tolerance'] for k in ('energy', 'gradient')]
    for degree in range(3, maximum//2):
        for decay in decays:
            attempt = dict(parameterization='positive_factored_force', term_count=2*degree+2,
                           polynomial_degree=degree, decay=decay, accepted=False)
            report['candidates'].append(attempt)
            nodes, weights = roots_jacobi(max(64, degree+2), decay-1, 1)
            lg, lw = np.polynomial.legendre.leggauss(max(32, (decay+2*degree+2)//2))
            y = (nodes+1)/2; weights /= 2**(decay+1)
            b = (j3/(2*a)+decay-1)/(2*(1-epsilon))
            c = (j4/(6*a)-(1-epsilon)*b*b+2*(decay-1)*(1-epsilon)*b
                 -(decay-1)*(decay-2)/2)/(2*(1-epsilon))
            design = np.column_stack([y**n for n in range(3, degree+1)])
            q, triangular = np.linalg.qr(np.sqrt(weights)[:, None]*design, mode='reduced')
            fixed = 1+b*y+c*y*y; offset = q.T@(np.sqrt(weights)*fixed)
            residual = np.sqrt(weights)*fixed-q@offset
            radius_squared = (depth/a-epsilon*sum(weights))/(1-epsilon)-residual@residual
            if radius_squared <= 0:
                attempt['reason'] = 'insufficient_support_for_fixed_depth'
                continue
            radius = np.sqrt(radius_squared)
            inverse = solve_triangular(triangular, np.eye(len(offset)))
            rows = splits['training']; rr = np.array([v['distance'] for v in rows]); yy = 1-r/rr; x = 1-yy
            t = (lg[None, :]+1)*yy[:, None]/2
            power_integral = np.stack([t**n for n in range(3, degree+1)], axis=-1)
            power_points = np.column_stack([yy**n for n in range(3, degree+1)])
            # Missing properties are excluded, rather than fabricated as zeros.
            masks = [np.array([key in row for row in rows]) for key in ('energy', 'gradient')]
            targets = [np.array([row.get(key, 0.) for row in rows]) for key in ('energy', 'gradient')]

            def coefficients(v):
                return np.r_[1., b, c, inverse@(v/np.linalg.norm(v)*radius-offset)]

            def objective(v, jacobian=False):
                coef = coefficients(v)
                ss = np.polynomial.polynomial.polyval(t, coef)
                sp = np.polynomial.polynomial.polyval(yy, coef)
                if not jacobian:
                    energy = a*yy/2*np.sum(lw[None, :]*t*(1-t)**(decay-1)
                                          *(epsilon+(1-epsilon)*ss*ss), axis=1)
                    gradient = a*yy*x**(decay+1)/r*(epsilon+(1-epsilon)*sp*sp)
                    return np.concatenate([(v-target)[mask]/tol for v, target, mask, tol in
                                           zip((energy, gradient), targets, masks, tolerances)])
                unit = v/np.linalg.norm(v)
                derivative = inverse@(radius/np.linalg.norm(v)*(np.eye(len(v))-np.outer(unit, unit)))
                de = a*yy[:, None]/2*np.sum(lw[None, :, None]*t[:, :, None]
                    *(1-t[:, :, None])**(decay-1)*2*(1-epsilon)*ss[:, :, None]
                    *(power_integral@derivative), axis=1)
                dg = (a*yy*x**(decay+1)/r*2*(1-epsilon)*sp)[:, None]*(power_points@derivative)
                return np.vstack([v[mask]/tol for v, mask, tol in zip((de, dg), masks, tolerances)])

            guess = offset/np.linalg.norm(offset)*radius
            fit = least_squares(objective, guess, jac=lambda v: objective(v, True), max_nfev=1000,
                                ftol=1e-11, xtol=1e-11, gtol=1e-11)
            tangent = null_space((fit.x/np.linalg.norm(fit.x))[None, :])
            jac = objective(fit.x, True)@tangent
            scales = np.linalg.norm(jac, axis=0)
            singular = np.linalg.svd(jac/np.maximum(scales, 1e-300), compute_uv=False)
            condition = (1.0 if tangent.shape[1] == 0 else
                         float(singular[0]/singular[-1]) if len(singular) and singular[-1] > 0 else float('inf'))
            attempt['diagnostics'] = dict(effective_condition_number=condition,
                metric='column-scaled weighted training Jacobian in the exact-depth tangent space',
                iterations=fit.nfev, optimized_dimensions=tangent.shape[1])
            if condition > settings['maximum_condition_number'] or not np.isfinite(condition):
                attempt['reason'] = 'unidentifiable_or_ill_conditioned'
                continue
            try:
                model = PositiveForceInversePowerPotential(r, depth, a, decay, epsilon, tuple(coefficients(fit.x)))
            except ValueError as error:
                attempt['reason'] = str(error)
                continue
            attempt['relative_jet_error'] = max(abs(model.derivative(r, j)-v)/max(abs(v), depth/r**j, 1e-12)
                                                for j, v in enumerate(jet))
            attempt['shape'] = model.shape_audit(requested)
            for name in ('training', 'selection'):
                attempt[name] = radial_fit_metrics(model, splits[name])
            passes = lambda metrics: all(v['maximum'] is None or v['maximum'] <= tolerance
                                         for v, tolerance in zip(metrics.values(), tolerances))
            if (attempt['relative_jet_error'] > 1e-8 or not attempt['shape']['accepted']
                    or not passes(attempt['training']) or not passes(attempt['selection'])):
                attempt['reason'] = 'jet_shape_or_point_tolerances_failed'
                continue
            attempt['accepted'] = report['accepted'] = True
            report['selected_candidate'] = len(report['candidates'])-1
            report['field'] = asdict(model.as_signed_inverse_power())
            report['positive_force_evaluation'] = asdict(model)
            report['reasons'] = []
            if splits['holdout']:
                report['holdout'] = radial_fit_metrics(model, splits['holdout'])
                if not passes(report['holdout']):
                    report['accepted'] = False
                    report['reasons'].append('frozen_model_failed_holdout; no automatic retuning')
            return report
    report['reasons'].append('no_positive_force_support_met_constraints_and_selection')
    return report
