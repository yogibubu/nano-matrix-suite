"""Least-change Cartesian realization of target molecular observables."""

import math

import numpy as np
from scipy.optimize import least_squares

from .primitive_coordinates import dihedral


def _angle_degrees(coords: np.ndarray, i: int, j: int, k: int) -> float:
    a, b = coords[i] - coords[j], coords[k] - coords[j]
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))



def realize_internal_coordinates(
    source: np.ndarray, bonds: np.ndarray, lengths: np.ndarray,
    angles: np.ndarray, degrees: np.ndarray,
    *, torsions: np.ndarray | None = None, torsion_radians: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Least-change Cartesian realization of the jointly predicted primitives.

    All bonded lengths and valence angles are fitted simultaneously.  The
    displacement penalty resolves redundant-coordinate freedom and retains
    the XTB conformer, including its handedness, near the starting geometry.
    """
    x0 = np.asarray(source, dtype=float)
    bonds = np.asarray(bonds, dtype=int).reshape(-1, 2)
    angles = np.asarray(angles, dtype=int).reshape(-1, 3)
    lengths = np.asarray(lengths, dtype=float)
    degrees = np.asarray(degrees, dtype=float)
    torsions = np.empty((0, 4), dtype=int) if torsions is None else np.asarray(torsions, dtype=int).reshape(-1, 4)
    torsion_radians = (np.empty(0, dtype=float) if torsion_radians is None
                       else np.asarray(torsion_radians, dtype=float))
    if x0.ndim != 2 or x0.shape[1] != 3 or not np.isfinite(x0).all():
        raise ValueError("source coordinates must be a finite N x 3 array")
    if len(lengths) != len(bonds) or len(degrees) != len(angles):
        raise ValueError("internal-coordinate target count differs from topology")
    if len(torsions) != len(torsion_radians):
        raise ValueError("torsion target count differs from topology")
    if not np.isfinite(lengths).all() or not np.isfinite(degrees).all() or not np.isfinite(torsion_radians).all():
        raise ValueError("nonfinite internal-coordinate prediction")
    source_degrees = np.array([_angle_degrees(x0, *ijk) for ijk in angles])
    linear = source_degrees >= 179.9
    effective_degrees = degrees.copy()
    effective_degrees[linear] = 180.0
    if np.any(lengths <= 0) or np.any((effective_degrees[~linear] <= 0) |
                                   (effective_degrees[~linear] >= 180)):
        raise ValueError("nonphysical internal-coordinate prediction")

    def residual(flat: np.ndarray) -> np.ndarray:
        x = flat.reshape(x0.shape)
        d = np.linalg.norm(x[bonds[:, 0]] - x[bonds[:, 1]], axis=1)
        if len(angles):
            u = x[angles[:, 0]] - x[angles[:, 1]]
            v = x[angles[:, 2]] - x[angles[:, 1]]
            unit_u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
            unit_v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            cos = np.sum(unit_u * unit_v, axis=1)
            a = np.rad2deg(np.arccos(np.clip(cos[~linear], -1.0, 1.0)))
            angular = (a - effective_degrees[~linear]) / 0.20
            # The vector sum is zero at 180 degrees and remains differentiable
            # there, unlike arccos(cos(theta)).
            collinear = ((unit_u[linear] + unit_v[linear]) * (180.0 / np.pi / 0.20)).ravel()
        else:
            angular = np.empty(0)
            collinear = np.empty(0)
        torsion_error = np.array([
            (dihedral(*quartet, x) - target + np.pi) % (2.0 * np.pi) - np.pi
            for quartet, target in zip(torsions, torsion_radians)
        ]) / 0.035
        return np.concatenate(((d - lengths) / 0.002, angular, collinear, torsion_error,
                               ((x - x0) / 0.10).ravel()))

    fit = least_squares(residual, x0.ravel(), max_nfev=250, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    x = fit.x.reshape(x0.shape)
    realized_lengths = np.linalg.norm(x[bonds[:, 0]] - x[bonds[:, 1]], axis=1)
    realized_angles = np.array([_angle_degrees(x, *ijk) for ijk in angles])
    realized_torsions = np.array([dihedral(*quartet, x) for quartet in torsions])
    torsion_deviation = (realized_torsions - torsion_radians + np.pi) % (2.0 * np.pi) - np.pi
    diagnostics = {
        "solver_success": bool(fit.success), "solver_message": str(fit.message),
        "max_bond_target_deviation_A": float(np.max(np.abs(realized_lengths - lengths), initial=0)),
        "max_angle_target_deviation_deg": float(np.max(np.abs(realized_angles - effective_degrees), initial=0)),
        "torsion_target_count": len(torsions),
        "max_torsion_target_deviation_deg": float(np.rad2deg(np.max(np.abs(torsion_deviation), initial=0))),
        "linear_angle_override_count": int(np.count_nonzero(linear)),
        "max_atomic_displacement_A": float(np.max(np.linalg.norm(x - x0, axis=1), initial=0)),
    }
    if not fit.success or not np.isfinite(x).all():
        raise RuntimeError("Cartesian realization failed: " + str(fit.message))
    return x, diagnostics
