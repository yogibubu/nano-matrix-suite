"""Finite-budget analytic electronic continuation beyond an IRC endpoint."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from .analytic_fit_policy import POLICY_ID, POLICY_SHA256, validate_sample_plan

HARTREE_CM = 219474.6313632


def _design(x, scale, degree, power, limit):
    t = x / scale
    parent = np.zeros_like(t)
    envelope = t**2
    if power:
        t = x / (x + scale)
        complement = scale / (x + scale)
        damping = complement**power
        parent = limit * t**2 * sum(i * complement**(i - 1) for i in range(1, power + 1))
        envelope = t**2 * damping
    return parent, envelope[..., None] * chebvander(2 * t - 1, degree)


def _least_squares(design, values):
    column_norm = np.linalg.norm(design, axis=0)
    if np.any(column_norm == 0):
        raise ValueError("rank-deficient analytic IRC fit")
    coefficients, _, rank, _ = np.linalg.lstsq(design / column_norm, values, rcond=1e-8)
    if rank != design.shape[1]:
        raise ValueError("rank-deficient analytic IRC fit")
    return coefficients / column_norm


@dataclass(frozen=True)
class IRCExterior:
    """Stationary minimum and optional independently specified physical tail."""

    sample_extent: float
    coefficients: tuple[float, ...]
    limit_hartree: float
    inverse_power: int
    max_training_error_cm: float
    max_held_out_error_cm: float
    sample_budget: int
    held_out: tuple[int, ...]

    def evaluate(self, distance):
        """Generate the potential increment in hartree without electronic calls."""
        x = np.asarray(distance, dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < 0):
            raise ValueError("IRC exterior distances must be finite and nonnegative")
        if not self.inverse_power and np.any(x > self.sample_extent):
            raise ValueError("finite IRC exterior used beyond the electronic sample range")
        parent, basis = _design(x, self.sample_extent, len(self.coefficients) - 1,
                                self.inverse_power, self.limit_hartree)
        values = parent + basis @ self.coefficients
        return float(np.asarray(values).item()) if x.ndim == 0 else values

    def with_wall(self, *, boundary, height_hartree, power=4):
        """Return a C1 even-power continuation of the finite fit to the grid edge."""
        if (self.inverse_power or not np.isfinite(boundary) or boundary <= self.sample_extent
                or not np.isfinite(height_hartree) or height_hartree <= 0):
            raise ValueError("a confining wall needs a finite fit, positive height and room beyond the last sample")
        if type(power) is not int or not 2 <= power <= 12 or power % 2:
            raise ValueError("confining wall power must be even and between 2 and 12")
        start = self.sample_extent
        value = self.evaluate(start)
        order = np.arange(len(self.coefficients))
        slope = (2 * (1 + order**2) @ self.coefficients) / start
        if not np.isfinite(slope) or slope < 0:
            raise ValueError("a confining wall needs a nonnegative fitted endpoint slope")

        def potential(distance):
            x = np.asarray(distance, dtype=float)
            if np.any(x > boundary):
                raise ValueError("confining wall used beyond the declared grid boundary")
            dx = np.maximum(0.0, x - start)
            exterior = value + slope * dx + height_hartree * (dx / (boundary - start))**power
            result = np.where(x > start, exterior, self.evaluate(np.minimum(x, start)))
            return float(result) if x.ndim == 0 else result

        return potential

    def metadata(self):
        return dict(protocol_id=POLICY_ID, policy_sha256=POLICY_SHA256,
                    family="irc_stationary_exterior", sample_extent=self.sample_extent,
                    coefficients_hartree=self.coefficients, inverse_power=self.inverse_power,
                    limit_hartree=self.limit_hartree if self.inverse_power else None,
                    max_training_error_cm=self.max_training_error_cm,
                    max_held_out_error_cm=self.max_held_out_error_cm,
                    sample_budget=self.sample_budget, held_out=self.held_out,
                    grid_source="validated_analytic_function_only")


def fit_irc_exterior(distances, energies_hartree, *, degree, held_out, sample_budget,
                     tolerance_cm=2.0, limit_hartree=0.0, inverse_power=0):
    """Fit samples with zero endpoint energy/slope and an independent holdout.

    The held-out indices are zero-based and identify interior sample distances.
    A positive inverse power prescribes the approach to a physical limit
    supplied relative to the stationary endpoint. With power zero the
    model is valid only on the sampled interval.
    """
    x = np.asarray(distances, dtype=float)
    y = np.asarray(energies_hartree, dtype=float)
    hold = np.asarray(held_out)
    if x.ndim != 1 or y.shape != x.shape or x.size < 3:
        raise ValueError("IRC exterior distances and energies must be paired one-dimensional samples")
    validate_sample_plan(sample_count=x.size, sample_budget=sample_budget)
    if (not np.all(np.isfinite([x, y])) or x[0] != 0 or abs(y[0]) > 1e-12
            or np.any(np.diff(x) <= 0)):
        raise ValueError("IRC exterior samples must start at zero and be ordered and finite")
    if (type(degree) is not int or not 0 <= degree <= 8
            or type(inverse_power) is not int or not 0 <= inverse_power <= 12
            or not np.isfinite(tolerance_cm) or tolerance_cm <= 0
            or not np.isfinite(limit_hartree) or (inverse_power and limit_hartree <= 0)):
        raise ValueError("invalid analytic IRC exterior fit options")
    if (hold.ndim != 1 or hold.dtype.kind not in "iu" or not len(hold)
            or np.any(hold <= 0) or np.any(hold >= len(x) - 1)
            or len(hold) != len(np.unique(hold)) or len(x) - len(hold) - 2 < degree):
        raise ValueError("invalid interior held-out samples or insufficient training samples")
    train = np.ones(len(x), dtype=bool)
    train[0] = False
    train[hold] = False
    parent, basis = _design(x, x[-1], degree, inverse_power, limit_hartree)
    coefficients = _least_squares(basis[train], (y - parent)[train])
    curvature = (chebvander(-1.0, degree).ravel() @ coefficients
                 + limit_hartree * inverse_power * (inverse_power + 1) / 2)
    if not np.isfinite(curvature) or curvature <= 0:
        raise ValueError("analytic IRC exterior requires positive curvature at the stationary endpoint")
    errors = abs(parent + basis @ coefficients - y) * HARTREE_CM
    training_error = float(np.max(errors[train]))
    held_error = float(np.max(errors[hold]))
    if max(training_error, held_error) > tolerance_cm:
        raise ValueError(f"analytic IRC exterior fit exceeds the tolerance ({held_error:g} cm⁻¹ held out)")
    return IRCExterior(float(x[-1]), tuple(coefficients), float(limit_hartree),
                       inverse_power, training_error, held_error, sample_budget, tuple(map(int, hold)))


def _check_sector(repeats, endpoints, permutation, species, masses):
    if type(repeats) is not int or not 1 <= repeats <= 128:
        raise ValueError("the number of DVR sectors must be an integer from 1 to 128")
    if repeats == 1:
        return
    xyz, order, labels, weights = (np.asarray(endpoints, dtype=float), np.asarray(permutation),
                                   np.asarray(species), np.asarray(masses, dtype=float))
    n = len(weights) if weights.ndim == 1 else 0
    identity = np.arange(n)
    if (n < 2 or xyz.shape != (2, n, 3) or labels.shape != (n,) or order.shape != (n,)
            or order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), identity)
            or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
        raise ValueError("invalid geometries, masses or atom permutation for DVR sector")
    if np.any(labels[order] != labels) or np.any(abs(weights[order] - weights) > 1e-10):
        raise ValueError("the DVR sector operation must preserve atom identities and masses")
    composed = identity
    for _ in range(repeats):
        composed = composed[order]
    if not np.array_equal(composed, identity):
        raise ValueError("the atom permutation does not close after all DVR sectors")
    left, right = xyz[0], xyz[1, order]
    left = left - np.average(left, weights=weights, axis=0)
    right = right - np.average(right, weights=weights, axis=0)
    u, _, vt = np.linalg.svd((right * weights[:, None]).T @ left)
    u[:, -1] *= np.linalg.det(u @ vt)
    residual = np.linalg.norm(np.sqrt(weights[:, None]) * (right @ u @ vt - left))
    if residual > 0.529177210903e-3:
        raise ValueError("the DVR sector endpoint geometries do not match under the declared operation")


def fit_periodic_irc(distances, energies_hartree, *, order, held_out, sample_budget,
                     tolerance_cm=2.0, sector_repeats=1, sector_endpoints=None,
                     sector_permutation=None, sector_species=None, sector_masses=None):
    """Fit a full cycle or one symmetry sector, with geometries in angstrom.

    The caller declares the symmetry and supplies the zero-based permutation,
    chemical species and masses. The returned full period is used by the
    kinetic operator while the potential repeats every sector.
    """
    from .analytic_surface import AnalyticSurface

    x = np.asarray(distances, dtype=float)
    y = np.asarray(energies_hartree, dtype=float)
    hold = np.asarray(held_out)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 4
            or not np.all(np.isfinite([x, y])) or x[0] != 0
            or np.any(np.diff(x) <= 0) or abs(y[-1] - y[0]) > 1e-7):
        raise ValueError("periodic path needs ordered samples with equal first and last energies")
    _check_sector(sector_repeats, sector_endpoints, sector_permutation, sector_species, sector_masses)
    validate_sample_plan(sample_count=len(x) - 1, sample_budget=sample_budget)
    if (hold.ndim != 1 or hold.dtype.kind not in "iu" or not len(hold)
            or np.any(hold <= 0) or np.any(hold >= len(x) - 1)
            or len(hold) != len(np.unique(hold))
            or type(order) is not int or not 1 <= order <= 32
            or len(x) - 1 - len(hold) < 2 * order + 1
            or not np.isfinite(tolerance_cm) or tolerance_cm <= 0):
        raise ValueError("periodic fit needs distinct interior validation indices and positive tolerance")
    train = np.ones(len(x), dtype=bool)
    train[hold] = False
    train[-1] = False
    terms = tuple((i,) for i in range(2 * order + 1))
    half = np.array([x[-1] / 2])
    model = AnalyticSurface(np.zeros(len(terms)), terms, half, half, "fourier", x[-1])
    coefficients = _least_squares(model.design(x[train]), y[train])
    model = replace(model, coefficients=coefficients)
    errors = abs(model.evaluate(x) - y) * HARTREE_CM
    held_error = float(np.max(errors[hold]))
    training_error = float(np.max(errors[train]))
    if max(held_error, training_error) > tolerance_cm:
        raise ValueError(f"periodic IRC exterior fit exceeds the tolerance ({held_error:g} cm⁻¹ held out)")

    def potential(distance):
        x_eval = np.asarray(distance, dtype=float)
        if not np.all(np.isfinite(x_eval)):
            raise ValueError("nonfinite distances along periodic path")
        values = model.evaluate(np.mod(x_eval.ravel(), model.period)).reshape(x_eval.shape)
        return float(values) if x_eval.ndim == 0 else values

    return potential, dict(protocol_id=POLICY_ID, policy_sha256=POLICY_SHA256,
                           period=sector_repeats * model.period, sector_period=model.period,
                           sector_repeats=sector_repeats, order=order, sample_budget=sample_budget,
                           max_held_out_error_cm=held_error, max_training_error_cm=training_error,
                           grid_source="validated_fourier_function_only")


def fit_dvr_delta(distances, low_energies, high_energies, *, order, held_out, sample_budget,
                  tolerance_cm=2., period=None, asymptotic_limits=None, inverse_power=0,
                  center=None, scale=None, baseline=None):
    """Fit a finite-budget high-minus-low energy correction in hartree.

    Cyclic inputs include their closing phase. For an open path, finite fits
    stay within the sampled span. An asymptotic fit uses a fixed center and
    scale and two high-minus-low dissociation limits. If supplied, baseline
    is the already fitted low-level potential on the same coordinate.
    A callable high_energies(s) can compute the target energy on each
    of the declared sample geometries. It is called only after the fit
    plan has been validated; a periodic closing phase reuses the first value.
    """
    x, low = (np.asarray(value, dtype=float) for value in (distances, low_energies))
    evaluate = high_energies if callable(high_energies) else None
    high = low if evaluate is not None else np.asarray(high_energies, dtype=float)
    if (x.ndim != 1 or len(x) < 3 or low.shape != x.shape or high.shape != x.shape
            or not np.all(np.isfinite([x, low, high])) or np.any(np.diff(x) <= 0)):
        raise ValueError("delta correction needs ordered paired finite energies")
    if type(order) is not int or not 0 <= order <= 8 or not np.isfinite(tolerance_cm) or tolerance_cm <= 0:
        raise ValueError("invalid DVR delta energy fit order or tolerance")
    if type(inverse_power) is not int or not 0 <= inverse_power <= 12:
        raise ValueError("invalid DVR delta inverse power")

    def acquire(samples):
        energies = np.asarray([evaluate(float(s)) for s in samples], dtype=float)
        if energies.shape != samples.shape or not np.all(np.isfinite(energies)):
            raise ValueError("target electronic callback must return one finite energy per point")
        return energies

    if period is not None:
        if (inverse_power or asymptotic_limits is not None
                or not np.isfinite(period) or period <= 0 or abs(x[-1] - period) > 1e-6
                or abs(high[-1]-high[0]) > 1e-7 or abs(low[-1]-low[0]) > 1e-7):
            raise ValueError("periodic delta correction needs one closed energy sector")
        correction, report = fit_periodic_irc(x, high-low, order=order, held_out=held_out,
                                              sample_budget=sample_budget, tolerance_cm=tolerance_cm)
        if evaluate is not None:
            measured = acquire(x[:-1])
            correction, report = fit_periodic_irc(x, np.r_[measured, measured[0]]-low, order=order,
                                                  held_out=held_out, sample_budget=sample_budget,
                                                  tolerance_cm=tolerance_cm)
    else:
        validate_sample_plan(sample_count=len(x), sample_budget=sample_budget)
        hold = np.asarray(held_out)
        if (hold.ndim != 1 or hold.dtype.kind not in "iu" or not len(hold)
                or np.any(hold <= 0) or np.any(hold >= len(x)-1)
                or len(np.unique(hold)) != len(hold) or len(x)-len(hold) < order+1):
            raise ValueError("invalid interior delta holdout or insufficient training samples")
        limits = np.asarray(asymptotic_limits, dtype=float)
        if inverse_power:
            if (limits.shape != (2,) or not np.all(np.isfinite(limits)) or center is None
                    or scale is None or not np.all(np.isfinite([center, scale])) or scale <= 0):
                raise ValueError("asymptotic delta correction needs two limits, a center and a positive scale")
        else:
            if asymptotic_limits is not None:
                raise ValueError("dissociation limits require a positive inverse power")
            center, scale = (x[-1]+x[0])/2, (x[-1]-x[0])/2

        def design(q):
            t = (q-center)/scale
            origin = np.zeros_like(t)
            envelope = np.ones_like(t)
            if inverse_power:
                magnitude = np.maximum(1., abs(t))
                t = (t / magnitude) / ((1. / magnitude)**inverse_power
                                       + (abs(t) / magnitude)**inverse_power)**(1. / inverse_power)
                origin = ((1-t)*limits[0]+(1+t)*limits[1])/2
                envelope = 1-t*t
            return origin, envelope[..., None] * chebvander(t, order)

        train = np.ones(len(x), dtype=bool)
        train[hold] = False
        origin, basis = design(x)
        if evaluate is not None:
            _least_squares(basis[train], np.zeros(np.count_nonzero(train)))
            high = acquire(x)
        delta = high-low
        coeff = _least_squares(basis[train], (delta-origin)[train])
        errors = abs(origin+basis @ coeff-delta)*HARTREE_CM
        training_error, held_error = float(np.max(errors[train])), float(np.max(errors[hold]))
        if max(training_error, held_error) > tolerance_cm:
            raise ValueError("DVR delta fit failed its energy tolerance")

        def correction(q):
            q = np.asarray(q, dtype=float)
            if not np.all(np.isfinite(q)) or (not inverse_power and np.any((q < x[0]) | (q > x[-1]))):
                raise ValueError("DVR delta correction evaluated outside its valid range")
            origin, basis = design(q)
            return origin + basis @ coeff

        report = dict(protocol_id=POLICY_ID, policy_sha256=POLICY_SHA256, sample_budget=sample_budget,
                      max_training_error_cm=training_error, max_held_out_error_cm=held_error)
    report.update(electronic_samples=len(x)-(period is not None), inverse_power=inverse_power)
    if baseline is None:
        return correction, report
    return lambda q: baseline(q) + correction(q), report


def solve_irc_with_wall_extension(distances, energies_hartree, *, boundary, height_hartree,
                                  power, degree, held_out, sample_budget, extra_distance,
                                  probability_limit, solve, evaluate_reserved, tolerance_cm=2.0,
                                  side_resolved=False):
    """Run a bounded wall test with one reserved electronic distance per side.

    The solver receives the two exterior potentials and returns its result
    and the largest integrated wall probability among the requested states.
    The electronic callback receives the single predeclared distance and
    returns the left and right increments relative to their minima.
    With side_resolved=True, solve(walls, extents) returns two separate
    maximum probabilities. evaluate_reserved(distance, sides) receives a
    tuple of zero-based side indices and returns only those increments.
    With a pair of reserved distances, the first callback argument is
    the tuple of distances for the selected sides, in the same order.
    """
    x = np.asarray(distances, dtype=float)
    values = np.asarray(energies_hartree, dtype=float)
    reserved = np.asarray(extra_distance, dtype=float)
    separate = reserved.ndim != 0
    if not separate:
        reserved = np.repeat(reserved, 2)
    if (x.ndim != 1 or x.size < 3 or values.shape != (x.size, 2) or reserved.shape != (2,)
            or (separate and not side_resolved) or not np.all(np.isfinite(reserved))
            or not np.all(np.isfinite([boundary, probability_limit]))
            or np.any(reserved <= x[-1]) or np.any(reserved >= boundary) or not 0 < probability_limit < 1):
        raise ValueError("wall extension needs one predeclared distance and a probability in (0, 1)")
    validate_sample_plan(sample_count=len(x) + 1, sample_budget=sample_budget)

    def evaluate_dvr(arcs, energies):
        walls = tuple(
            fit_irc_exterior(arc, column, degree=degree, held_out=held_out,
                             sample_budget=sample_budget, tolerance_cm=tolerance_cm)
            .with_wall(boundary=boundary, height_hartree=height_hartree, power=power)
            for arc, column in zip(arcs, energies)
        )
        result, probability = solve(walls, tuple(arc[-1] for arc in arcs)) if side_resolved else solve(walls)
        probability = np.asarray(probability, dtype=float)
        shape = (2,) if side_resolved else ()
        if (probability.shape != shape or not np.all(np.isfinite(probability))
                or np.any(probability < 0) or np.any(probability > 1)):
            raise ValueError("DVR solver returned an invalid wall probability")
        return result, probability

    arcs = [x, x]
    energies = list(values.T)
    result, probability = evaluate_dvr(arcs, energies)
    exceeds = probability > probability_limit
    sides = tuple(map(int, np.flatnonzero(exceeds))) if side_resolved else ((0, 1) if exceeds else ())
    if sides:
        requested = tuple(float(reserved[side]) for side in sides) if separate else float(reserved[0])
        extra_values = evaluate_reserved(requested, sides) if side_resolved else evaluate_reserved(requested)
        extra_values = np.asarray(extra_values, dtype=float)
        if extra_values.shape != (len(sides),) or not np.all(np.isfinite(extra_values)):
            raise ValueError("expected a finite energy increment for each selected side")
        for side, value in zip(sides, extra_values):
            arcs[side] = np.r_[arcs[side], reserved[side]]
            energies[side] = np.r_[energies[side], value]
        result, probability = evaluate_dvr(arcs, energies)
    if np.any(probability > probability_limit):
        raise ValueError("the wall still affects a requested state after the reserved extra distance")
    return result, dict(extension_policy="irc-wall-reserved-distance.v1",
                        analytic_fit_protocol_id=POLICY_ID, analytic_fit_policy_sha256=POLICY_SHA256,
                        sample_budget=sample_budget, reserved_distance=tuple(reserved.tolist()) if separate else float(reserved[0]),
                        additional_electronic_points=len(sides), extended_sides=sides,
                        max_wall_probability=float(np.max(probability)))
