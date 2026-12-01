"""Reduced malonaldehyde tunneling diagnostics on one fitted high-level PES.

The rectilinear result follows the Qim + one TS normal mode construction in
Wang and Bowman. The induced-metric branch freezes the other modes to their
optimized surface and is only a limiting diagnostic. Neither branch is a
full-dimensional vibrational calculation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

from explicit_transverse_2d import HARTREE_TO_CM, solve_2d

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "high_level_reference"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--qmax", type=float, default=1.0)
    parser.add_argument("--halfwidth", type=float, default=0.8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    data = json.loads(args.surface.read_text())
    q = np.asarray(data["q"], dtype=float)
    u = np.asarray(data["u"], dtype=float)
    records = data["records"]
    active = int(data["active_ts_mode"])
    if not 0 < args.qmax <= q[-1] or args.halfwidth > u[-1]:
        raise ValueError("requested domain exceeds acquired surface")
    if not np.any(np.isclose(u, 0.0, atol=1e-12)):
        raise ValueError("surface must include the transverse valley coordinate")
    if len(records) != len(q) * len(u):
        raise ValueError("incomplete surface")
    shape = (len(q), len(u))
    energy = np.asarray([r["energy_hartree"] for r in records]).reshape(shape)
    bath = np.asarray([r["bath_coordinates"] for r in records]).reshape(*shape, 20)
    zpe = np.asarray([r["inactive_zpe_cm"] for r in records], dtype=object).reshape(shape)
    valley = int(np.argmin(abs(u)))
    selected = np.flatnonzero(q <= args.qmax + 1e-9)
    if any(value is None for value in zpe[selected, valley]):
        raise ValueError("valley bath Hessian is unstable inside the requested domain")
    qsel = q[selected]
    center = bath[:, valley, active - 2]
    valley_zpe = np.asarray(zpe[selected, valley], dtype=float)
    zeros = np.zeros_like(qsel)
    ones = np.ones_like(qsel)

    # Reflection of the acquired energies enforces the exact equivalent-well symmetry.
    qfull = np.r_[-q[:0:-1], q]
    efull = np.concatenate((energy[:0:-1], energy), axis=0)
    surface = RectBivariateSpline(qfull, u, efull)
    bath_surfaces = [RectBivariateSpline(q, u, bath[:, :, k]) for k in range(20)]

    def potential(qpoints: np.ndarray, upoints: np.ndarray) -> np.ndarray:
        x, y = np.meshgrid(qpoints, upoints, indexing="ij")
        return (surface.ev(x.ravel(), y.ravel()).reshape(x.shape) - energy.min()) * HARTREE_TO_CM

    def induced_metric(qmid: np.ndarray, umid: np.ndarray) -> np.ndarray:
        metric = np.empty((len(qmid), len(umid), 2, 2))
        for i, value in enumerate(qmid):
            x = abs(value)
            dq = np.asarray([f(x, umid, dx=1, dy=0)[0] for f in bath_surfaces])
            du = np.asarray([f(x, umid, dx=0, dy=1)[0] for f in bath_surfaces])
            metric[i, :, 0, 0] = 1.0 + np.sum(dq * dq, axis=0)
            metric[i, :, 1, 1] = np.sum(du * du, axis=0)
            metric[i, :, 0, 1] = metric[i, :, 1, 0] = np.sign(value) * np.sum(dq * du, axis=0)
        return metric

    calculations = []
    for nq, nt in ((180, 48), (240, 64), (300, 80)):
        for name, use_zpe, metric in (
            ("rectilinear_electronic", False, None),
            ("rectilinear_with_valley_zpe", True, None),
            ("frozen_bath_induced_metric", False, induced_metric),
            ("frozen_bath_metric_with_valley_zpe", True, induced_metric),
        ):
            result = solve_2d(
                qsel, zeros, center[selected], ones,
                valley_zpe if use_zpe else zeros,
                qmax=args.qmax, transverse_halfwidth=args.halfwidth,
                nq=nq, nt=nt, include_path_metric=False,
                electronic_surface=potential, metric_surface=metric,
            )
            result["model"] = name
            calculations.append(result)
            print(nq, nt, name, result["splitting_cm"], flush=True)

    output = {
        "source": str(args.surface),
        "active_ts_mode": active,
        "surface_q_step": float(q[1] - q[0]),
        "surface_u_step": float(u[1] - u[0]),
        "unstable_off_valley_points": sum(r["inactive_negative_modes"] > 0 for r in records),
        "total_acquired_points": len(records),
        "description": "Two-mode reduced diagnostics; bath ZPE is sampled only on the valley",
        "calculations": calculations,
    }
    destination = args.output or RESULTS / f"transverse_mode{active}_dvr.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
