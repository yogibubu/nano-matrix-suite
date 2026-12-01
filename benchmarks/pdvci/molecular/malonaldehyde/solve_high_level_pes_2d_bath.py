"""Test measured off-valley harmonic bath ZPE on the published PES.

The inactive Hessian becomes unstable outside a coordinate-dependent strip.
Two boundary treatments bracket the sensitivity of the low doublet: a
constant endpoint continuation and a high potential wall. Neither is a
full-dimensional calculation or a continuation of an unstable frequency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

from explicit_transverse_2d import HARTREE_TO_CM, solve_2d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--bath-decomposition", type=Path,
                        help="Optional bath data computed from the same surface")
    parser.add_argument("--bath-property", type=str,
                        help="ZPE field in bath data; default planar_zpe_cm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qmax", type=float, default=1.0)
    parser.add_argument("--halfwidth", type=float, default=0.8)
    args = parser.parse_args()
    data = json.loads(args.surface.read_text())
    q = np.asarray(data["q"], dtype=float)
    u = np.asarray(data["u"], dtype=float)
    shape = len(q), len(u)
    records = data["records"]
    if len(records) != np.prod(shape):
        raise ValueError("incomplete acquired surface")
    if args.qmax > q[-1] or args.halfwidth > u[-1]:
        raise ValueError("requested domain exceeds the acquired surface")
    selected = q <= args.qmax + 1e-12
    energy = np.asarray([r["energy_hartree"] for r in records]).reshape(shape)[selected]
    bath_data = (json.loads(args.bath_decomposition.read_text())
                 if args.bath_decomposition else data)
    if bath_data["q"] != data["q"] or bath_data["u"] != data["u"]:
        raise ValueError("bath decomposition uses a different grid")
    bath_records = bath_data["records"]
    if len(bath_records) != len(records):
        raise ValueError("bath decomposition is incomplete")
    property_name = (args.bath_property or "planar_zpe_cm") if args.bath_decomposition else "inactive_zpe_cm"
    measured = np.asarray([
        np.nan if r[property_name] is None else r[property_name]
        for r in bath_records
    ]).reshape(shape)[selected]
    q = q[selected]
    valley = np.argmin(abs(u))
    if not np.all(np.isfinite(measured[:, valley])):
        raise ValueError("unstable inactive Hessian on the valley")
    lower, upper = np.empty(len(q)), np.empty(len(q))
    completed = measured.copy()
    for i in range(len(q)):
        stable = np.flatnonzero(np.isfinite(measured[i]))
        if not np.array_equal(stable, np.arange(stable[0], stable[-1] + 1)):
            raise ValueError("stable strip is disconnected")
        lower[i], upper[i] = u[stable[0]], u[stable[-1]]
        completed[i, :stable[0]] = measured[i, stable[0]]
        completed[i, stable[-1] + 1:] = measured[i, stable[-1]]
    zpe_interpolator = RegularGridInterpolator((q, u), completed, bounds_error=True)
    qfull = np.r_[-q[:0:-1], q]
    efull = np.concatenate((energy[:0:-1], energy), axis=0)
    electronic = RectBivariateSpline(qfull, u, efull)

    def potential(qpoints: np.ndarray, upoints: np.ndarray) -> np.ndarray:
        x, y = np.meshgrid(qpoints, upoints, indexing="ij")
        return (electronic.ev(x.ravel(), y.ravel()).reshape(x.shape)
                - np.min(energy)) * HARTREE_TO_CM

    def excluded(qpoints: np.ndarray, upoints: np.ndarray) -> np.ndarray:
        low = np.interp(qpoints, q, lower)
        high = np.interp(qpoints, q, upper)
        return ((upoints[None, :] < low[:, None])
                | (upoints[None, :] > high[:, None]))

    def zpe(qpoints: np.ndarray, upoints: np.ndarray, wall: bool) -> np.ndarray:
        x, y = np.meshgrid(qpoints, upoints, indexing="ij")
        values = zpe_interpolator(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
        if wall:
            values = values + 100_000.0 * excluded(qpoints, upoints)
        return values

    zeros = np.zeros(len(q))
    ones = np.ones_like(zeros)
    output = {
        "surface": str(args.surface),
        "bath_decomposition": str(args.bath_decomposition) if args.bath_decomposition else None,
        "bath_property": property_name,
        "description": "Measured off-valley harmonic ZPE in its stable strip; rectilinear active kinetic energy",
        "stable_strip_lower": lower.tolist(),
        "stable_strip_upper": upper.tolist(),
        "models": [],
    }
    for nq, nu in ((180, 48), (240, 64), (300, 80)):
        treatments = (("measured_surface", False),) if np.all(np.isfinite(measured)) else (
            ("endpoint_continuation", False), ("unstable_region_wall", True))
        for name, wall in treatments:
            result = solve_2d(
                q, zeros, zeros, ones, zeros,
                qmax=args.qmax, transverse_halfwidth=args.halfwidth,
                nq=nq, nt=nu, include_path_metric=False,
                electronic_surface=potential,
                bath_zpe_surface=lambda x, y, w=wall: zpe(x, y, w),
                diagnostic_region=excluded,
            )
            result["model"] = name
            output["models"].append(result)
            print(nq, nu, name, result["splitting_cm"],
                  result["ground_probability_diagnostics"]["excluded_bath_region"],
                  flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
