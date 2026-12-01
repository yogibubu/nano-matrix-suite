#!/usr/bin/env python3
"""Reproducible scientific/scaling audit for ZAFF-CPCM."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (
    CPCMConfinement,
    CPCMReactionField,
    ChargeResponseSite,
    EllipsoidalVdwConfinement,
    GaussianChargeResponseOperator,
    VariationalCavityConfig,
    VariationalChargeModel,
    VariationalEllipsoidFunctional,
    KJ_PER_MOL_TO_HARTREE,
    TIP3P_FB_UVDW_TYPE,
    tip3p_fb_source_uvdw_kj_per_mol,
    tip3p_fb_uvdw_confinement,
)
from matrix_sentinel import evaluate_zaff_cavity_population


def _timed(function, repeats: int = 3):
    samples = []
    value = None
    for _ in range(repeats):
        start = time.perf_counter()
        value = function()
        samples.append(time.perf_counter() - start)
    return value, min(samples)


def _functional(site_count: int = 2):
    field = EllipsoidalVdwConfinement(
        np.zeros(3),
        np.array([6.0, 5.5, 5.0]),
        np.eye(3),
        {"X": (8.0e-4, 0.5, 0.9)},
        {"X": ((2.0e-4, 1.0, 0.8),)},
        2.0,
    )
    charges = np.resize(np.array([0.4, -0.4]), site_count)
    charges -= np.mean(charges)
    model = VariationalChargeModel.fixed(charges, np.full(site_count, 0.8))
    return (
        VariationalEllipsoidFunctional(
            model,
            ("X",) * site_count,
            field,
            VariationalCavityConfig(surface_order=50),
        ),
        field,
    )


def run() -> dict[str, object]:
    sphere = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=np.zeros(3),
            semiaxes_bohr=np.full(3, 6.0),
            rotation=np.eye(3),
            dielectric=math.inf,
            maximum_degree=8,
        )
    )
    charge = 0.7
    sphere_result = sphere.evaluate(np.zeros((1, 3)), np.array([charge]))
    born = -(charge**2) / (2.0 * 6.0)

    functional, field = _functional()
    xyz = np.array([[-1.0, 0.1, 0.0], [1.0, -0.1, 0.1]])
    geometry_results = {}
    for name, axes in {
        "sphere": (5.5, 5.5, 5.5),
        "prolate": (5.2, 5.2, 5.8),
        "oblate": (5.2, 5.8, 5.8),
        "triaxial": (5.2, 5.5, 5.8),
    }.items():
        shape = functional.pack_shape(np.zeros(3), np.diag(axes))
        evaluation = functional.evaluate(xyz, shape)
        geometry_results[name] = {
            "energy_hartree": evaluation.energy_hartree,
            "shape_gradient_norm": float(
                np.linalg.norm(evaluation.shape_gradient_hartree)
            ),
            "classified_as": evaluation.geometry_class,
        }

    shape = functional.shape_from_confinement(field)
    direction_x = np.array([[0.03, -0.02, 0.01], [-0.01, 0.02, -0.03]])
    direction_s = np.linspace(-0.01, 0.01, 9)
    step = 2.0e-5
    analytic_x, analytic_s = functional.hessian_vector_product(
        xyz, shape, direction_x, direction_s
    )
    plus = functional.evaluate(
        xyz + step * direction_x, shape + step * direction_s
    )
    minus = functional.evaluate(
        xyz - step * direction_x, shape - step * direction_s
    )
    numerical = np.concatenate(
        (
            (
                plus.coordinate_gradient_hartree_per_bohr
                - minus.coordinate_gradient_hartree_per_bohr
            )
            / (2.0 * step),
            (plus.shape_gradient_hartree - minus.shape_gradient_hartree)
            / (2.0 * step),
        )
    )
    analytic = np.concatenate((analytic_x, analytic_s))

    population = np.stack(
        [xyz + 0.005 * index for index in range(32)], axis=0
    )
    serial, serial_seconds = _timed(
        lambda: evaluate_zaff_cavity_population(
            functional, population, shape, relax_cavity=False, workers=1
        )
    )
    worker_count = min(4, max(1, os.cpu_count() or 1))
    parallel, parallel_seconds = _timed(
        lambda: evaluate_zaff_cavity_population(
            functional,
            population,
            shape,
            relax_cavity=False,
            workers=worker_count,
        )
    )

    fmm_report: dict[str, object]
    try:
        import fmm3dpy  # noqa: F401
    except ImportError:
        fmm_report = {"available": False}
    else:
        rng = np.random.default_rng(20260724)
        count = 384
        points = rng.normal(size=(count, 3)) * 15.0
        sites = tuple(
            ChargeResponseSite(0.0, 0.8, ((index, 1.0),), f"q{index}")
            for index in range(count)
        )
        vector = rng.normal(size=count)
        vector -= np.mean(vector)
        direct, direct_compile = _timed(
            lambda: GaussianChargeResponseOperator.compile(
                points, sites, backend="direct"
            ),
            repeats=1,
        )
        fmm, fmm_compile = _timed(
            lambda: GaussianChargeResponseOperator.compile(
                points, sites, backend="fmm", fmm_precision=1.0e-10
            ),
            repeats=1,
        )
        direct_value, direct_apply = _timed(
            lambda: direct.matrix_vector(vector)
        )
        fmm_value, fmm_apply = _timed(lambda: fmm.matrix_vector(vector))
        fmm_report = {
            "available": True,
            "sites": count,
            "direct_compile_seconds": direct_compile,
            "fmm_compile_seconds": fmm_compile,
            "direct_apply_seconds": direct_apply,
            "fmm_apply_seconds": fmm_apply,
            "relative_matrix_vector_error": float(
                np.linalg.norm(fmm_value - direct_value)
                / np.linalg.norm(direct_value)
            ),
            "penetration_pairs": len(fmm.penetration_pairs),
        }

    distances_angstrom = np.linspace(1.0e-6, 9.0, 361)
    water_field = tip3p_fb_uvdw_confinement(
        np.zeros(3), np.full(3, 25.0), np.eye(3)
    )
    water_coordinates = np.zeros((len(distances_angstrom), 1, 3))
    water_coordinates[:, 0, 0] = (
        25.0 - distances_angstrom * 1.8897261254578281
    )
    water_fit = water_field.batch_energies(
        water_coordinates, (TIP3P_FB_UVDW_TYPE,)
    )
    water_source = (
        tip3p_fb_source_uvdw_kj_per_mol(distances_angstrom)
        * KJ_PER_MOL_TO_HARTREE
    )
    water_error = (water_fit - water_source) / KJ_PER_MOL_TO_HARTREE

    return {
        "schema": "matrix.zaff_cpcm.benchmark.v1",
        "platform": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "centered_sphere": {
            "computed_hartree": sphere_result.energy_hartree,
            "born_hartree": born,
            "absolute_error_hartree": abs(sphere_result.energy_hartree - born),
        },
        "affine_limits": geometry_results,
        "analytic_hvp": {
            "relative_error": float(
                np.linalg.norm(analytic - numerical)
                / max(np.linalg.norm(numerical), 1.0e-16)
            )
        },
        "sentinel_population": {
            "size": len(population),
            "serial_seconds": serial_seconds,
            "parallel_seconds": parallel_seconds,
            "workers": worker_count,
            "speedup": serial_seconds / parallel_seconds,
            "maximum_energy_difference_hartree": float(
                np.max(
                    np.abs(
                        serial.energies_hartree - parallel.energies_hartree
                    )
                )
            ),
        },
        "fmm_charge_response": fmm_report,
        "tip3p_fb_uvdw_translation": {
            "grid_points": len(distances_angstrom),
            "interval_angstrom": [0.0, 9.0],
            "rmse_kj_per_mol": float(
                np.sqrt(np.mean(water_error**2))
            ),
            "maximum_absolute_error_kj_per_mol": float(
                np.max(np.abs(water_error))
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
