"""C4 inverse-distance interpolation of radial energies, slopes and curvatures.

The local K3/K4 at the existing reference are exact constraints. Each bounded
interval is degree six for E/G data or degree seven for E/G/H data in x=1-Re/R. No value outside acquired bounds exists.
"""

from math import factorial
import numpy as np


def interpolate_c4(
    radii, energies, gradients, hessians=None, *, reference_radius, second=None, third, fourth
):
    r = np.asarray(radii, float)
    expected = r.shape
    if (
        r.ndim != 1
        or len(r) < 3
        or np.any(r <= 0)
        or any(np.asarray(value).shape != expected for value in (energies, gradients))
        or (hessians is not None and np.asarray(hessians).shape != expected)
    ):
        raise ValueError("Positive radial nodes and matching one-dimensional E/G arrays required")
    order = np.argsort(r)
    r = r[order]
    e = np.asarray(energies, float)[order]
    g = np.asarray(gradients, float)[order]
    h = None if hessians is None else np.asarray(hessians, float)[order]
    re = float(reference_radius)
    if (
        len(r) < 3
        or np.any(np.diff(r) <= 0)
        or not all(np.all(np.isfinite(z)) for z in (r, e, g, *(() if h is None else (h,))))
    ):
        raise ValueError("Distinct finite acquired radii and complete E/G/H records required")
    ri = int(np.argmin(abs(r - re)))
    if abs(r[ri] - re) > 1e-10 or ri in (0, len(r) - 1):
        raise ValueError("The reference must be an interior acquired point")
    x = 1 - re / r
    spacing = np.diff(x)
    e = e - e[ri]
    xp = re / r**2
    xpp = -2 * re / r**3
    d1 = g / xp
    if h is None and second is None:
        raise ValueError("The existing reference K2 is required with E/G points")
    h0 = float(second) if h is None else h[ri]
    if not np.isfinite([h0, third, fourth]).all() or h0 <= 0:
        raise ValueError("A finite reference stretching jet with positive K2 is required")
    arrays = (e, d1) if h is None else (e, d1, (h - d1 * xpp) / xp**2)
    intervals = len(r) - 1
    degree = 6 if h is None else 7
    width = degree + 1
    variables = width * intervals
    rows = []
    values = []

    def row(segment, t, derivative):
        v = np.zeros(variables)
        for k in range(derivative, width):
            v[width * segment + k] = (
                factorial(k)
                / factorial(k - derivative)
                * t ** (k - derivative)
                / spacing[segment] ** derivative
            )
        return v

    for segment in range(intervals):
        for endpoint, t in ((segment, 0.0), (segment + 1, 1.0)):
            for derivative, array in enumerate(arrays):
                rows.append(row(segment, t, derivative))
                values.append(array[endpoint])
    for knot in range(1, len(r) - 1):
        for derivative in (2, 3, 4) if h is None else (3, 4):
            rows.append(row(knot - 1, 1.0, derivative) - row(knot, 0.0, derivative))
            values.append(0.0)
    c2 = g[ri] * re + h0 * re**2 / 2
    c3 = g[ri] * re + h0 * re**2 + third * re**3 / 6
    c4 = g[ri] * re + 1.5 * h0 * re**2 + 0.5 * third * re**3 + fourth * re**4 / 24
    constraints = (
        ((2, 2 * c2), (3, 6 * c3), (4, 24 * c4)) if h is None else ((3, 6 * c3), (4, 24 * c4))
    )
    for derivative, value in constraints:
        rows.append(row(ri - 1, 1.0, derivative))
        values.append(value)
    A = np.array(rows)
    b = np.array(values)
    if A.shape != (variables, variables):
        raise ValueError("The C4 radial constraints do not define a square interpolation")
    scale = np.linalg.norm(A, axis=1)
    coeff = np.linalg.solve(A / scale[:, None], b / scale).reshape(intervals, width)
    model = dict(
        schema="xh.c4_inverse_distance_interpolation.v1",
        reference_radius=re,
        radii=r.tolist(),
        x_knots=x.tolist(),
        coefficients_hartree=coeff.tolist(),
        physical_reference_jet=[float(g[ri]), float(h0), float(third), float(fourth)],
        constraint_residual=float(max(abs(A @ coeff.ravel() - b))),
        condition_number=float(np.linalg.cond(A / scale[:, None])),
        degree_per_interval=degree,
        continuity_order=4,
        extrapolation_allowed=False,
    )

    stationary = []
    for segment, piece in enumerate(coeff):
        roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(piece))
        for root in roots:
            if abs(root.imag) < 1e-7 and -1e-9 <= root.real <= 1 + 1e-9:
                t = float(np.clip(root.real, 0, 1))
                location = re / (1 - (x[segment] + spacing[segment] * t))
                if not any(abs(location - other) < 1e-7 * re for other in stationary):
                    stationary.append(float(location))
    ends = evaluate(model, r[[0, -1]], 1)
    if len(stationary) != 1 or not ends[0] < 0 < ends[1]:
        raise ValueError(
            "Radial single-well qualification failed: extra stationary points or incorrect slopes"
        )
    model["stationary_radii"] = sorted(stationary)
    model["single_well_qualified"] = True
    return model


def evaluate(model, radii, derivative=0):
    r = np.asarray(radii, float)
    nodes = np.array(model["radii"])
    re = model["reference_radius"]
    if np.any(r < nodes[0] - 1e-12) or np.any(r > nodes[-1] + 1e-12):
        raise ValueError("Outside acquired radial interval")
    r = np.clip(r, nodes[0], nodes[-1])
    x = 1 - re / r
    knots = np.array(model["x_knots"])
    which = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    step = np.diff(knots)[which]
    t = (x - knots[which]) / step
    coefs = np.asarray(model["coefficients_hartree"])[which]
    if derivative == 0:
        return np.sum(coefs * t[..., None] ** np.arange(coefs.shape[-1]), axis=-1)
    dx = (
        np.sum(
            coefs[..., 1:]
            * np.arange(1, coefs.shape[-1])
            * t[..., None] ** np.arange(coefs.shape[-1] - 1),
            axis=-1,
        )
        / step
    )
    if derivative == 1:
        return dx * re / r**2
    if derivative == 2:
        dxx = (
            np.sum(
                coefs[..., 2:]
                * np.arange(2, coefs.shape[-1])
                * np.arange(1, coefs.shape[-1] - 1)
                * t[..., None] ** np.arange(coefs.shape[-1] - 2),
                axis=-1,
            )
            / step**2
        )
        return dxx * (re / r**2) ** 2 + dx * (-2 * re / r**3)
    raise ValueError("Only E/G/H evaluation is provided")
