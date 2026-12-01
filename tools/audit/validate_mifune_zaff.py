#!/usr/bin/env python3
"""Run deterministic, architecture-neutral MIFUNE/ZAFF release gates."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_mifune import (  # noqa: E402
    AnalyticEvaluation,
    BAOABLangevin,
    CartesianState,
    VelocityVerlet,
    analyze_energy_conservation,
    audit_analytic_gradient,
    run_dynamics,
)
from matrix_zaff import native_zaff_build_info  # noqa: E402
from matrix_zaff.native_kernels import switched_lj_energy_gradient  # noqa: E402


class HarmonicEvaluator:
    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(
            0.5 * float(np.sum(coordinates**2)),
            coordinates,
        )


def _nve_gate() -> dict[str, object]:
    initial = CartesianState(
        coordinates_bohr=np.asarray(((1.0, 0.2, -0.1),)),
        velocities_bohr_per_atomic_time=np.asarray(((0.0, 0.4, 0.2),)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
    )
    propagator = VelocityVerlet(0.01)
    forward = run_dynamics(
        initial, propagator, HarmonicEvaluator(), steps=10_000
    )
    conservation = analyze_energy_conservation(forward.diagnostics)
    reversed_state = CartesianState(
        forward.final_state.coordinates_bohr,
        -forward.final_state.velocities_bohr_per_atomic_time,
        forward.final_state.masses_electron,
        forward.final_state.mobile_atoms,
        energy_hartree=forward.final_state.energy_hartree,
        gradient_hartree_per_bohr=(
            forward.final_state.gradient_hartree_per_bohr
        ),
    )
    returned = run_dynamics(
        reversed_state, propagator, HarmonicEvaluator(), steps=10_000
    ).final_state
    coordinate_error = float(
        np.max(np.abs(returned.coordinates_bohr - initial.coordinates_bohr))
    )
    velocity_error = float(
        np.max(
            np.abs(
                returned.velocities_bohr_per_atomic_time
                + initial.velocities_bohr_per_atomic_time
            )
        )
    )
    passed = (
        abs(conservation.endpoint_drift_hartree) < 2.0e-7
        and conservation.maximum_deviation_hartree < 1.0e-5
        and coordinate_error < 2.0e-11
        and velocity_error < 2.0e-11
    )
    return {
        "passed": passed,
        "energy_conservation": asdict(conservation),
        "reversal_coordinate_error_bohr": coordinate_error,
        "reversal_velocity_error_bohr_per_atomic_time": velocity_error,
    }


def _restart_gate() -> dict[str, object]:
    initial = CartesianState(
        coordinates_bohr=np.asarray(((0.4, -0.2, 0.1),)),
        velocities_bohr_per_atomic_time=np.zeros((1, 3)),
        masses_electron=np.ones(1),
        mobile_atoms=np.ones(1, dtype=bool),
        rng_stream=4,
    )
    propagator = BAOABLangevin(
        time_step_atomic=0.1,
        temperature_kelvin=1.0,
        friction_per_atomic_time=1.0,
        initial_seed=981,
    )
    complete = run_dynamics(
        initial, propagator, HarmonicEvaluator(), steps=40
    ).final_state
    split = run_dynamics(
        initial, propagator, HarmonicEvaluator(), steps=17
    ).final_state
    restarted = run_dynamics(
        CartesianState.from_state_dict(split.state_dict()),
        propagator,
        HarmonicEvaluator(),
        steps=23,
    ).final_state
    coordinates_equal = np.array_equal(
        restarted.coordinates_bohr, complete.coordinates_bohr
    )
    velocities_equal = np.array_equal(
        restarted.velocities_bohr_per_atomic_time,
        complete.velocities_bohr_per_atomic_time,
    )
    rng_equal = restarted.rng_state == complete.rng_state
    return {
        "passed": bool(coordinates_equal and velocities_equal and rng_equal),
        "coordinates_bitwise_equal": bool(coordinates_equal),
        "velocities_bitwise_equal": bool(velocities_equal),
        "rng_state_equal": bool(rng_equal),
    }


def _zaff_lj_gate() -> dict[str, object]:
    build = native_zaff_build_info()
    if not build["available"]:
        return {"passed": False, "reason": "native ZAFF extension unavailable"}
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (5.8, 0.0, 0.0), (0.0, 9.5, 0.0))
    )
    pairs = np.asarray(((0, 1), (0, 2), (1, 2)), dtype=np.intp)
    sigma, epsilon, switch, cutoff = 5.95, 0.00029, 9.0, 12.0
    energy, analytic, pair_count = switched_lj_energy_gradient(
        coordinates, pairs, sigma, epsilon, switch, cutoff
    )
    numerical = np.empty_like(coordinates)
    step = 1.0e-6
    for index in np.ndindex(coordinates.shape):
        plus = coordinates.copy()
        minus = coordinates.copy()
        plus[index] += step
        minus[index] -= step
        plus_energy = switched_lj_energy_gradient(
            plus, pairs, sigma, epsilon, switch, cutoff
        )[0]
        minus_energy = switched_lj_energy_gradient(
            minus, pairs, sigma, epsilon, switch, cutoff
        )[0]
        numerical[index] = (plus_energy - minus_energy) / (2.0 * step)
    maximum_error = float(np.max(np.abs(analytic - numerical)))
    return {
        "passed": maximum_error < 2.0e-11,
        "energy_hartree": energy,
        "pair_count": pair_count,
        "maximum_gradient_error_hartree_per_bohr": maximum_error,
        "backend": build,
    }


def validation_document() -> dict[str, object]:
    gradient = audit_analytic_gradient(
        HarmonicEvaluator(),
        np.asarray(((0.7, -0.4, 0.2), (0.1, 0.3, -0.8))),
    )
    gates = {
        "analytic_gradient": {
            "passed": gradient.passes(absolute_tolerance=2.0e-10),
            **asdict(gradient),
        },
        "nve_reversibility": _nve_gate(),
        "bitwise_restart": _restart_gate(),
        "zaff_native_switched_lj": _zaff_lj_gate(),
    }
    return {
        "schema": "matrix.mifune_zaff.validation.v1",
        "passed": all(bool(gate["passed"]) for gate in gates.values()),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "gates": gates,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = validation_document()
    rendered = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
