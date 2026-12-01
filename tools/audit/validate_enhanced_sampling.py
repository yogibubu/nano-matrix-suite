#!/usr/bin/env python3
"""Short architecture-neutral validation of MIFUNE enhanced sampling."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time

import numpy as np

from matrix_mifune import (
    KB_HARTREE_PER_KELVIN,
    AnalyticEvaluation,
    BAOABLangevin,
    CartesianState,
    CollectiveVariableBiasedEvaluator,
    UmbrellaRestraint,
    WellTemperedMetadynamics,
    maxwell_boltzmann_velocities,
    run_dynamics,
)


ANGSTROM_PER_BOHR = 0.529177210903
TEMPERATURE_KELVIN = 300.0
MASS_ELECTRON = 1836.0
CV = ({"name": "separation", "kind": "distance", "atoms": [1, 2]},)


class ZeroEvaluator:
    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(0.0, np.zeros_like(coordinates))


class DoubleWellEvaluator:
    """Topology-free radial double well used only as an analytic benchmark."""

    quartic_hartree_per_angstrom4 = 0.188
    quadratic_hartree_per_angstrom2 = 0.060
    midpoint_angstrom = 1.5

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        displacement = coordinates[1] - coordinates[0]
        radius_bohr = float(np.linalg.norm(displacement))
        radius_angstrom = radius_bohr * ANGSTROM_PER_BOHR
        shifted = radius_angstrom - self.midpoint_angstrom
        energy = (
            self.quartic_hartree_per_angstrom4 * shifted**4
            - self.quadratic_hartree_per_angstrom2 * shifted**2
        )
        derivative_angstrom = (
            4.0 * self.quartic_hartree_per_angstrom4 * shifted**3
            - 2.0 * self.quadratic_hartree_per_angstrom2 * shifted
        )
        gradient = np.zeros_like(coordinates)
        direction = displacement / radius_bohr
        gradient[1] = derivative_angstrom * ANGSTROM_PER_BOHR * direction
        gradient[0] = -gradient[1]
        return AnalyticEvaluation(float(energy), gradient)


def _state(distance_angstrom: float, *, seed: int) -> CartesianState:
    masses = np.asarray((MASS_ELECTRON, MASS_ELECTRON))
    mobile = np.asarray((False, True))
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (distance_angstrom / ANGSTROM_PER_BOHR, 0.0, 0.0))
    )
    velocities, rng_state = maxwell_boltzmann_velocities(
        masses,
        TEMPERATURE_KELVIN,
        seed=seed,
        mobile_atoms=mobile,
        remove_center_of_mass=False,
    )
    return CartesianState(
        coordinates,
        velocities,
        masses,
        mobile,
        rng_state=rng_state,
    )


def _propagator(seed: int) -> BAOABLangevin:
    return BAOABLangevin(
        5.0,
        temperature_kelvin=TEMPERATURE_KELVIN,
        friction_per_atomic_time=0.001,
        initial_seed=seed,
    )


def _gradient_validation() -> dict[str, float]:
    meta = WellTemperedMetadynamics(
        ("separation",),
        (0.18,),
        initial_height_hartree=0.0005,
        deposition_stride=10,
        temperature_kelvin=TEMPERATURE_KELVIN,
        bias_factor=8.0,
    )
    meta.deposit((1.25,), step=10)
    evaluator = CollectiveVariableBiasedEvaluator(
        DoubleWellEvaluator(),
        CV,
        umbrellas=(UmbrellaRestraint("separation", 1.55, 0.02),),
        metadynamics=(meta,),
    )
    coordinates = np.asarray(((0.1, -0.2, 0.3), (2.8, 0.4, -0.1)))
    analytic = evaluator.energy_gradient(coordinates).gradient_hartree_per_bohr
    numerical = np.zeros_like(coordinates)
    increment = 1.0e-6
    for atom in range(2):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += increment
            minus[atom, axis] -= increment
            numerical[atom, axis] = (
                evaluator.energy_gradient(plus).energy_hartree
                - evaluator.energy_gradient(minus).energy_hartree
            ) / (2.0 * increment)
    absolute = np.abs(analytic - numerical)
    return {
        "maximum_absolute_error_hartree_per_bohr": float(np.max(absolute)),
        "rms_error_hartree_per_bohr": float(np.sqrt(np.mean(absolute**2))),
    }


def _umbrella_validation() -> dict[str, float | int]:
    force = 0.02
    center = 1.5
    evaluator = CollectiveVariableBiasedEvaluator(
        ZeroEvaluator(),
        CV,
        umbrellas=(UmbrellaRestraint("separation", center, force),),
    )
    burn = run_dynamics(
        _state(center, seed=7),
        _propagator(7),
        evaluator,
        steps=10_000,
        sample_every=10_000,
    )
    trajectory = run_dynamics(
        burn.final_state,
        _propagator(7),
        evaluator,
        steps=50_000,
        sample_every=10,
    )
    sampled = np.asarray(
        [
            record["collective_variables"]["separation"]
            for record in trajectory.sampled_bias_records
        ]
    )
    grid = np.linspace(1.0e-4, 4.0, 100_000)
    beta = 1.0 / (KB_HARTREE_PER_KELVIN * TEMPERATURE_KELVIN)
    probability = grid**2 * np.exp(-beta * 0.5 * force * (grid - center) ** 2)
    exact_mean = float(
        np.trapezoid(grid * probability, grid) / np.trapezoid(probability, grid)
    )
    return {
        "samples": len(sampled),
        "sample_mean_angstrom": float(np.mean(sampled)),
        "exact_radial_mean_angstrom": exact_mean,
        "absolute_mean_error_angstrom": abs(float(np.mean(sampled)) - exact_mean),
        "sample_standard_deviation_angstrom": float(np.std(sampled)),
    }


def _double_well(*, metadynamics: bool) -> tuple[np.ndarray, int, object]:
    bias = (
        WellTemperedMetadynamics(
            ("separation",),
            (0.08,),
            initial_height_hartree=0.0005,
            deposition_stride=100,
            temperature_kelvin=TEMPERATURE_KELVIN,
            bias_factor=8.0,
        )
        if metadynamics
        else None
    )
    evaluator = CollectiveVariableBiasedEvaluator(
        DoubleWellEvaluator(),
        CV,
        metadynamics=() if bias is None else (bias,),
    )
    trajectory = run_dynamics(
        _state(1.1, seed=11),
        _propagator(11),
        evaluator,
        steps=50_000,
        sample_every=10,
    )
    sampled = np.asarray(
        [
            record["collective_variables"]["separation"]
            for record in trajectory.sampled_bias_records
        ]
    )
    basin = np.sign(sampled - DoubleWellEvaluator.midpoint_angstrom)
    transitions = int(np.count_nonzero(basin[1:] != basin[:-1]))
    return sampled, transitions, bias


def _metadynamics_validation() -> dict[str, float | int]:
    unbiased, unbiased_transitions, _none = _double_well(metadynamics=False)
    biased, biased_transitions, bias = _double_well(metadynamics=True)
    assert isinstance(bias, WellTemperedMetadynamics)
    steps = np.asarray([hill.step for hill in bias.hills], dtype=int)
    return {
        "unbiased_basin_transitions": unbiased_transitions,
        "metadynamics_basin_transitions": biased_transitions,
        "unbiased_span_angstrom": float(np.ptp(unbiased)),
        "metadynamics_span_angstrom": float(np.ptp(biased)),
        "hill_count": len(bias.hills),
        "hill_steps_strictly_increasing": int(np.all(np.diff(steps) > 0)),
        "last_hill_step": int(steps[-1]),
    }


def _restart_validation() -> dict[str, float | int]:
    def build() -> tuple[CollectiveVariableBiasedEvaluator, WellTemperedMetadynamics]:
        bias = WellTemperedMetadynamics(
            ("separation",),
            (0.08,),
            initial_height_hartree=0.0005,
            deposition_stride=10,
            temperature_kelvin=TEMPERATURE_KELVIN,
            bias_factor=8.0,
        )
        return (
            CollectiveVariableBiasedEvaluator(
                DoubleWellEvaluator(),
                CV,
                metadynamics=(bias,),
            ),
            bias,
        )

    direct_evaluator, direct_bias = build()
    direct = run_dynamics(
        _state(1.1, seed=29),
        _propagator(29),
        direct_evaluator,
        steps=200,
        sample_every=200,
    )
    split_evaluator, _split_bias = build()
    first = run_dynamics(
        _state(1.1, seed=29),
        _propagator(29),
        split_evaluator,
        steps=80,
        sample_every=80,
    )
    serialized_state = json.loads(json.dumps(first.final_state.state_dict()))
    serialized_bias = json.loads(json.dumps(split_evaluator.state_dict()))
    resumed_evaluator, resumed_bias = build()
    resumed_evaluator.load_state_dict(serialized_bias)
    resumed = run_dynamics(
        CartesianState.from_state_dict(serialized_state),
        _propagator(29),
        resumed_evaluator,
        steps=120,
        sample_every=120,
    )
    coordinate_error = float(
        np.max(
            np.abs(
                direct.final_state.coordinates_bohr
                - resumed.final_state.coordinates_bohr
            )
        )
    )
    velocity_error = float(
        np.max(
            np.abs(
                direct.final_state.velocities_bohr_per_atomic_time
                - resumed.final_state.velocities_bohr_per_atomic_time
            )
        )
    )
    return {
        "coordinate_maximum_error_bohr": coordinate_error,
        "velocity_maximum_error_bohr_per_atomic_time": velocity_error,
        "direct_hill_count": len(direct_bias.hills),
        "resumed_hill_count": len(resumed_bias.hills),
        "bitwise_identical": int(
            coordinate_error == 0.0
            and velocity_error == 0.0
            and direct_bias.state_dict() == resumed_bias.state_dict()
        ),
    }


def validate() -> dict[str, object]:
    started = time.perf_counter()
    try:
        import numba

        numba_version = numba.__version__
    except ImportError:
        numba_version = None
    sections: dict[str, object] = {
        "schema": "matrix.enhanced_sampling_validation.v1",
        "platform": {
            "node": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba_version,
        },
    }
    timings: dict[str, float] = {}
    for name, function in (
        ("gradient", _gradient_validation),
        ("umbrella", _umbrella_validation),
        ("metadynamics", _metadynamics_validation),
        ("restart", _restart_validation),
    ):
        section_started = time.perf_counter()
        sections[name] = function()
        timings[name] = time.perf_counter() - section_started
    sections["timings_seconds"] = {
        **timings,
        "total": time.perf_counter() - started,
    }
    gradient = sections["gradient"]
    umbrella = sections["umbrella"]
    metadynamics = sections["metadynamics"]
    restart = sections["restart"]
    assert isinstance(gradient, dict)
    assert isinstance(umbrella, dict)
    assert isinstance(metadynamics, dict)
    assert isinstance(restart, dict)
    sections["passed"] = bool(
        gradient["maximum_absolute_error_hartree_per_bohr"] < 1.0e-8
        and umbrella["absolute_mean_error_angstrom"] < 0.03
        and metadynamics["metadynamics_basin_transitions"]
        > metadynamics["unbiased_basin_transitions"]
        and metadynamics["hill_steps_strictly_increasing"] == 1
        and restart["bitwise_identical"] == 1
    )
    return sections


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
