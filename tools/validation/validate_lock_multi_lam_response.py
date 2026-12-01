#!/usr/bin/env python3
"""Qualify analytic multi-LAM surface response against central differences."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from matrix_rovib import LAMRotationSurface, fit_lam_assigned_spectrum, solve_lam_rotation
from matrix_rovib.lam_fit import _apply_lam_variables, _lam_variable, _surface_parameter_direction
from matrix_rovib.model_selection import LOCK_STANDARD_OPERATOR_REGISTRY


def _problem():
    size = 5
    q = np.arange(size, dtype=float) * (2.0 * np.pi / size)
    shape = (size, size)
    potential = 50.0 * (2.0 - np.cos(q[:, None]) - np.cos(q[None, :]))
    F = np.zeros(shape + (2, 2))
    F[..., 0, 0], F[..., 1, 1] = 700.0, 850.0
    F[..., 0, 1] = F[..., 1, 0] = 20.0
    rho = np.zeros(shape + (3, 2))
    rho[..., 0, 0], rho[..., 1, 1] = 0.03, 0.04
    rotation = np.broadcast_to(
        np.diag([10_000.0, 6_000.0, 4_000.0]), shape + (3, 3)
    ).copy()
    spin_key = "electron:anisotropic_spin_rotation_tensor_MHz"
    base = LAMRotationSurface(
        coordinates=(q, q),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=rotation,
        periodic=(True, True),
        labels=("top-1", "top-2"),
        spin_tensor_surfaces_MHz={spin_key: np.ones(shape + (6,))},
    )
    variables = [
        {"name": "V11", "path": "potential.fourier.cos,cos.1,1", "multiplier": 20.0},
        {"name": "F1", "path": "F.fourier.cos,constant.1,0.0.0", "multiplier": 20.0},
        {"name": "rho1", "path": "rho.fourier.cos,constant.1,0.0.0", "multiplier": 0.005},
        {"name": "R1", "path": "R.fourier.cos,constant.1,0.0.0", "multiplier": 50.0},
    ]
    for variable in variables:
        variable.update(initial=0.8, scale=0.1, lower=0.0, upper=2.0)
    parsed = tuple(_lam_variable(item, base, index) for index, item in enumerate(variables))
    truth_surface = _apply_lam_variables(base, parsed, np.ones(len(parsed)))
    truth = solve_lam_rotation(
        truth_surface, j_values=(0, 1, 2), lam_state_count=12, diagonalizer_backend="numpy"
    )
    pairs = (
        (0, 0, 0, 1), (0, 0, 0, 2), (0, 0, 1, 0), (0, 0, 1, 1),
        (0, 1, 1, 2), (1, 0, 2, 0), (1, 1, 2, 2), (1, 3, 2, 5),
        (2, 0, 2, 4), (2, 1, 2, 7),
    )
    observations = []
    for index, (Jl, il, Ju, iu) in enumerate(pairs):
        frequency = float(truth.blocks[Ju].energies_MHz[iu] - truth.blocks[Jl].energies_MHz[il])
        if frequency < 0.0:
            Jl, il, Ju, iu, frequency = Ju, iu, Jl, il, -frequency
        observations.append(
            {
                "label": f"multi-{index}",
                "frequency_MHz": frequency,
                "uncertainty_MHz": 0.05,
                "lower": {"J": Jl, "reference_index": il},
                "upper": {"J": Ju, "reference_index": iu},
            }
        )
    return base, variables, observations, spin_key


def _run(base, variables, observations, scheme):
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 12,
        "variables": variables,
        "observations": observations,
        "options": {
            "tracking": "overlap",
            "diagonalizer_backend": "numpy",
            "assembly_backend": "python",
            "jacobian_scheme": scheme,
            "basis_response_states": 13,
            "max_nfev": 30,
        },
    }
    started = time.perf_counter()
    result = fit_lam_assigned_spectrum(base, request)
    return result, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base, variables, observations, spin_key = _problem()
    analytic, analytic_seconds = _run(base, variables, observations, "analytic")
    central, central_seconds = _run(base, variables, observations, "central")
    av = np.asarray([item["value"] for item in analytic.payload["variables"]])
    cv = np.asarray([item["value"] for item in central.payload["variables"]])
    spin = _lam_variable(
        {"name": "spin", "path": f"spin.{spin_key}.scale", "initial": 1.25}, base, 0
    )
    scaled = _apply_lam_variables(base, (spin,), np.asarray([1.25]))
    shape = base.grid_shape
    high_order_base = replace(
        base,
        lam_quartic_kinetic_MHz=np.ones(shape + (2,)),
        p2_rotational_metric_MHz=np.ones(shape + (2, 3, 3)),
        p_rotational_cubic_MHz=np.ones(shape + (2, 3)),
        pi2_rotation_MHz=(1.0, 2.0, 3.0),
    )
    high_order_paths = (
        "lam_p4.0.scale", "p2R.1.0.2.scale", "p2R.0.isotropic.scale",
        "pJ3.1.2.scale", "pi2.K.scale", "pi2.minus.MHz",
    )
    high_order_variables = tuple(
        _lam_variable({"name": f"h{index}", "path": path, "initial": 1.0}, high_order_base, index)
        for index, path in enumerate(high_order_paths)
    )
    high_order_values = np.asarray((1.2, 1.3, 1.4, 1.5, 1.6, 0.7))
    high_order_surface = _apply_lam_variables(
        high_order_base, high_order_variables, high_order_values
    )
    high_order_directions = [
        _surface_parameter_direction(
            high_order_base, high_order_variables, np.ones(len(high_order_variables)), index
        )
        for index in range(len(high_order_variables))
    ]
    high_order_registered = bool(
        np.allclose(high_order_surface.lam_quartic_kinetic_MHz[..., 0], 1.2)
        and np.allclose(high_order_surface.p2_rotational_metric_MHz[..., 1, 0, 2], 1.3)
        and np.allclose(np.diagonal(high_order_surface.p2_rotational_metric_MHz[..., 0, :, :], axis1=-2, axis2=-1), 1.4)
        and np.allclose(high_order_surface.p_rotational_cubic_MHz[..., 1, 2], 1.5)
        and np.allclose(high_order_surface.pi2_rotation_MHz, (1.0, 3.2, 3.7))
        and all(any(value is not None and np.any(value) for key, value in direction.items() if key != "spin_tensor_surfaces_MHz") for direction in high_order_directions)
    )
    registry_patterns = {
        family.name: family.parameter_patterns for family in LOCK_STANDARD_OPERATOR_REGISTRY
    }
    hierarchy_connected = bool(
        "lam_p4.*" in registry_patterns["lam-quartic"]
        and {"p2R.*", "pJ3.*", "pi2.*"}.issubset(
            registry_patterns["torsion-rotation-high"]
        )
    )
    passed = bool(
        analytic.payload["success"]
        and central.payload["success"]
        and np.max(np.abs(av - 1.0)) < 3.0e-7
        and np.max(np.abs(av - cv)) < 3.0e-7
        and analytic.payload["metrics"]["rank"] == 4
        and np.allclose(scaled.spin_tensor_surfaces_MHz[spin_key], 1.25)
        and high_order_registered
        and hierarchy_connected
    )
    report = {
        "schema": "matrix.lock.multi_lam_response_qualification.v1",
        "model": {
            "coordinates": 2,
            "grid_shape": list(base.grid_shape),
            "variables": [item["path"] for item in variables],
            "spin_surface_path": f"spin.{spin_key}.scale",
        },
        "analytic": {
            "seconds": analytic_seconds,
            "values": av.tolist(),
            "rms_residual_MHz": analytic.payload["metrics"]["rms_residual_MHz"],
            "hamiltonian_evaluations": analytic.payload["metrics"]["hamiltonian_evaluations"],
            "jacobian": analytic.payload["optimizer"]["jacobian"],
        },
        "central": {
            "seconds": central_seconds,
            "values": cv.tolist(),
            "rms_residual_MHz": central.payload["metrics"]["rms_residual_MHz"],
            "hamiltonian_evaluations": central.payload["metrics"]["hamiltonian_evaluations"],
            "jacobian": central.payload["optimizer"]["jacobian"],
        },
        "maximum_parameter_error": float(np.max(np.abs(av - 1.0))),
        "maximum_analytic_central_difference": float(np.max(np.abs(av - cv))),
        "spin_tensor_scale_recovered": float(
            np.asarray(scaled.spin_tensor_surfaces_MHz[spin_key]).reshape(-1)[0]
        ),
        "higher_order_fit_registry": {
            "paths": list(high_order_paths),
            "application_and_response_passed": high_order_registered,
            "model_hierarchy_connected": hierarchy_connected,
        },
        "acceptance": {"passed": passed},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"multi-LAM response: max parameter error={report['maximum_parameter_error']:.3e}, "
        f"analytic-central={report['maximum_analytic_central_difference']:.3e}, passed={passed}"
    )
    return 1 if args.check and not passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
