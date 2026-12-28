"""Global numerical shape checks for finite signed inverse-power fields.

Root isolation uses the Chebyshev property of real powers on the positive
axis: after factoring the lowest power, differentiation removes one term.
Critical roots split the axis into monotone intervals.  Computation is in log
distance, with endpoint dominance bounds, rather than a finite scan grid.
Coefficient algebra and sign evaluation use 70-digit arithmetic; log-root
brackets use float64.  This is a numerical certificate, not interval arithmetic.
"""

from __future__ import annotations

from math import comb, exp, isfinite

import mpmath
from scipy.optimize import brentq

from .radial import AnchoredSignedInversePowerPotential, SignedInversePowerPotential


def _positive_log_roots(powers, coefficients, *, context, tolerance=None):
    mp = context
    tolerance = mp.mpf('1e-28') if tolerance is None else tolerance
    terms = {}
    for power, coefficient in zip(powers, coefficients):
        terms.setdefault(mp.mpf(power), []).append(mp.mpf(coefficient))
    terms = sorted((p, mp.fsum(values)) for p, values in terms.items() if mp.fsum(values) != 0)
    if len(terms) < 2:
        return [], False
    p = [item[0] - terms[0][0] for item in terms]
    scale = max(abs(item[1]) for item in terms)
    a = [item[1]/scale for item in terms]
    if any(b-c <= mp.mpf('1e-12') for c,b in zip(p[:-1],p[1:])):
        raise ValueError("nearly coincident radial exponents prevent reliable root isolation")

    def value(t):
        logs = [mp.log(abs(c))+power*mp.mpf(t) for power,c in zip(p,a)]
        offset = max(logs)
        return float(mp.fsum(mp.sign(c)*mp.exp(v-offset) for c,v in zip(a,logs)))

    left = float(min(0, mp.log(abs(a[0])/(2*mp.fsum(abs(v) for v in a[1:]))) / p[1]))
    right = float(max(0, mp.log(2*mp.fsum(abs(v) for v in a[:-1])/abs(a[-1])) / (p[-1]-p[-2])))
    critical, _ = _positive_log_roots(p[1:], [c*power for c,power in zip(a[1:],p[1:])],
                                    context=mp,tolerance=tolerance)
    # A flat critical point of a lower recursive derivative is not itself
    # an unresolved zero of the function being isolated at this level.
    ambiguous = False
    critical = [t for t in critical if left < t < right]
    bounds = [left, *critical, right]
    roots = []
    for point in critical:
        if abs(value(point)) < tolerance:
            # A numerically unresolved tangent root must never certify a field.
            roots.append(point)
            ambiguous = True
    for low, high in zip(bounds[:-1], bounds[1:]):
        if value(low)*value(high) < 0:
            root = brentq(value, low, high, xtol=1e-12, rtol=1e-12)
            if not any(abs(root-old) < 1e-8 for old in roots):
                roots.append(root)
    return sorted(roots), ambiguous


def audit_signed_radial_shape(
    potential: SignedInversePowerPotential | AnchoredSignedInversePowerPotential,
    *, required_tail_power: float | None = None
) -> dict:
    """Require one minimum, a repulsive core and an attractive tail.

    Signed sums use global numerical root isolation; positive-force fields
    use their exact force-sign identity and checked dissociation integral.

    The asymptote and its zero derivatives follow analytically from positive
    powers.  The optional leading tail exponent is checked explicitly.  No
    claim about dissociation fragment charges follows from a radial audit.
    """
    from .radial_positive import PositiveForceInversePowerPotential
    if isinstance(potential, PositiveForceInversePowerPotential):
        return potential.shape_audit(required_tail_power)
    mp = mpmath.mp.clone()
    mp.dps = 70
    merged = {}
    base = potential.parent if isinstance(potential,AnchoredSignedInversePowerPotential) else potential
    for power, coefficient in zip(base.powers, base.coefficients):
        merged.setdefault(mp.mpf(power), []).append(mp.mpf(coefficient))
    if isinstance(potential,AnchoredSignedInversePowerPotential):
        for n,amplitude in enumerate(potential.amplitudes):
            for j in range(n+1):
                merged.setdefault(mp.mpf(potential.decay)+j,[]).append(
                    mp.mpf(amplitude)*(-1)**j*comb(n,j))
    terms = sorted((p,mp.fsum(c)) for p,c in merged.items() if mp.fsum(c) != 0)
    result = {"schema": "matrix.zaff.signed_radial_shape.v1",
              "method": "recursive_real_power_root_isolation_in_log_distance",
              "scope": "global_positive_radius_numerical_check",
              "arithmetic": "70-digit coefficient construction/evaluation; float64 log-root brackets; unresolved tangent roots fail closed",
              "asymptote": potential.asymptote, "stationary_points": [],
              "accepted": False, "reasons": []}
    if not terms:
        result["reasons"].append("constant_field")
        return result
    tail_power, tail_coefficient = terms[0]
    core_power, core_coefficient = terms[-1]
    result.update(tail_power=float(tail_power), tail_coefficient=float(tail_coefficient),
                  core_power=float(core_power), core_coefficient=float(core_coefficient))
    if core_coefficient <= 0:
        result["reasons"].append("nonrepulsive_core")
    if tail_coefficient >= 0:
        result["reasons"].append("nonattractive_tail")
    if required_tail_power is not None:
        if not isfinite(required_tail_power) or required_tail_power <= 0:
            raise ValueError("required tail power must be finite and positive")
        if abs(tail_power-required_tail_power) > 1e-10*max(1.0, required_tail_power):
            result["reasons"].append("incorrect_leading_tail_power")
    try:
        logs, ambiguous = _positive_log_roots(
            [p for p, _ in terms], [p*c for p, c in terms],context=mp)
        for root in logs:
            distance = potential.reference*exp(-root)
            curvature = potential.derivative(distance, 2)
            if not isfinite(distance) or not isfinite(curvature):
                raise ValueError("nonfinite_stationary_point")
            result["stationary_points"].append({"distance": distance,
                "energy": potential.energy(distance), "curvature": curvature,
                "kind": "minimum" if curvature > 0 else "maximum_or_flat"})
        if ambiguous:
            result["reasons"].append("unresolved_tangent_root")
        if len(logs) != 1 or not all(p["curvature"] > 0 for p in result["stationary_points"]):
            result["reasons"].append("not_a_single_physical_well")
    except (ValueError, OverflowError, FloatingPointError) as error:
        result["reasons"].append("root_isolation_failed: " + str(error))
    result["accepted"] = not result["reasons"]
    return result
