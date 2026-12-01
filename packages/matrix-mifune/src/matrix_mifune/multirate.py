"""Reversible multiple-time-step schedules for hierarchical MD models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .cartesian import (
    FEMTOSECOND_TO_ATOMIC_TIME,
    AnalyticEvaluation,
    CartesianEllipsoidalReflectingBoundary,
    CartesianState,
    DistanceConstraint,
    DynamicsDiagnostics,
    EnergyGradientEvaluator,
    _diagnostics,
    _evaluate,
    _inverse_masses,
    _project_positions,
    _rattle_drift,
    _project_velocities,
)

@dataclass(frozen=True)
class MultipleTimeStepSchedule:
    """Nested r-RESPA clocks from fastest to slowest force component.

    Time steps must be integer multiples of the preceding level.  This is a
    scheduling contract; evaluators retain explicit ownership of force
    components so no contribution can be integrated on two clocks.
    """

    labels: tuple[str, ...]
    time_steps_femtosecond: tuple[float, ...]

    def __post_init__(self) -> None:
        labels = tuple(str(value) for value in self.labels)
        steps = tuple(float(value) for value in self.time_steps_femtosecond)
        if (
            len(labels) < 1
            or len(labels) != len(steps)
            or len(set(labels)) != len(labels)
            or any(not value for value in labels)
            or any(not math.isfinite(value) or value <= 0.0 for value in steps)
            or any(right <= left for left, right in zip(steps, steps[1:]))
        ):
            raise ValueError("multiple-time-step levels are invalid")
        for faster, slower in zip(steps, steps[1:]):
            ratio = slower / faster
            if not math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1.0e-12):
                raise ValueError("nested r-RESPA time-step ratios must be integers")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "time_steps_femtosecond", steps)

    @property
    def nesting_ratios(self) -> tuple[int, ...]:
        return tuple(
            int(round(slower / faster))
            for faster, slower in zip(
                self.time_steps_femtosecond,
                self.time_steps_femtosecond[1:],
            )
        )

    def evaluations_per_outer_step(self) -> dict[str, int]:
        """Return force evaluations per slowest reversible outer step."""

        outer = self.time_steps_femtosecond[-1]
        return {
            label: int(round(outer / step))
            for label, step in zip(
                self.labels, self.time_steps_femtosecond, strict=True
            )
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.multiple_time_step_schedule.v1",
            "integrator": "reversible_r_respa",
            "labels": list(self.labels),
            "time_steps_femtosecond": list(self.time_steps_femtosecond),
            "nesting_ratios": list(self.nesting_ratios),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> MultipleTimeStepSchedule:
        if (
            state.get("schema")
            != "matrix.mifune.multiple_time_step_schedule.v1"
            or state.get("integrator") != "reversible_r_respa"
        ):
            raise ValueError("unsupported multiple-time-step schedule")
        return cls(
            labels=tuple(str(value) for value in state["labels"]),
            time_steps_femtosecond=tuple(
                float(value) for value in state["time_steps_femtosecond"]
            ),
        )


@dataclass(frozen=True)
class ReversibleRESPA:
    """Recursive, symmetric r-RESPA propagation of disjoint force components.

    Each label owns exactly one energy-gradient evaluator.  Levels are ordered
    from fastest to slowest.  Every component kick is followed by a RATTLE
    velocity projection, while every innermost drift is followed by SHAKE and
    RATTLE projections.  The final state stores the exact sum of all component
    energies and gradients at one common geometry.
    """

    schedule: MultipleTimeStepSchedule
    components: Mapping[str, EnergyGradientEvaluator]
    constraints: tuple[DistanceConstraint, ...] = ()
    constraint_tolerance_bohr: float = 1.0e-10
    constraint_velocity_tolerance: float = 1.0e-12
    constraint_maximum_iterations: int = 100
    reflecting_boundary: CartesianEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        components = dict(self.components)
        if (
            set(components) != set(self.schedule.labels)
            or len(components) != len(self.schedule.labels)
            or any(
                not isinstance(components[label], EnergyGradientEvaluator)
                for label in self.schedule.labels
            )
        ):
            raise ValueError(
                "r-RESPA components must exactly match the schedule labels"
            )
        if (
            not np.isfinite(self.constraint_tolerance_bohr)
            or self.constraint_tolerance_bohr <= 0.0
            or not np.isfinite(self.constraint_velocity_tolerance)
            or self.constraint_velocity_tolerance <= 0.0
            or int(self.constraint_maximum_iterations) < 1
        ):
            raise ValueError("r-RESPA constraint controls are invalid")
        object.__setattr__(self, "components", MappingProxyType(components))
        object.__setattr__(self, "constraints", tuple(self.constraints))

    @property
    def outer_time_step_atomic(self) -> float:
        return (
            self.schedule.time_steps_femtosecond[-1]
            * FEMTOSECOND_TO_ATOMIC_TIME
        )

    def step(
        self,
        state: CartesianState,
    ) -> tuple[CartesianState, DynamicsDiagnostics]:
        """Advance one outer step with a palindromic recursive propagator."""

        inverse = _inverse_masses(state)
        mobile = state.mobile_atoms
        coordinates = state.coordinates_bohr.copy()
        velocities = state.velocities_bohr_per_atomic_time.copy()
        final_evaluations: dict[str, AnalyticEvaluation] = {}
        evaluation_cache: dict[str, tuple[int, AnalyticEvaluation]] = {}
        coordinate_generation = 0
        maximum_constraint_error = 0.0
        atomic_steps = tuple(
            value * FEMTOSECOND_TO_ATOMIC_TIME
            for value in self.schedule.time_steps_femtosecond
        )

        def project_velocity() -> None:
            nonlocal velocities
            velocities = _project_velocities(
                velocities,
                coordinates,
                inverse,
                self.constraints,
                tolerance=self.constraint_velocity_tolerance,
                maximum_iterations=self.constraint_maximum_iterations,
            )
            velocities[~mobile] = 0.0

        def kick(level: int, duration_atomic: float) -> None:
            label = self.schedule.labels[level]
            cached = evaluation_cache.get(label)
            if cached is None or cached[0] != coordinate_generation:
                evaluation = _evaluate(self.components[label], coordinates)
                evaluation_cache[label] = (coordinate_generation, evaluation)
            else:
                evaluation = cached[1]
            final_evaluations[label] = evaluation
            velocities[mobile] -= (
                duration_atomic
                * evaluation.gradient_hartree_per_bohr[mobile]
                * inverse[:, None][mobile]
            )
            project_velocity()

        def drift(duration_atomic: float) -> None:
            nonlocal coordinates, velocities, maximum_constraint_error
            nonlocal coordinate_generation
            if self.reflecting_boundary is None:
                coordinates, velocities, error = _rattle_drift(
                    coordinates, velocities, inverse, self.constraints,
                    duration_atomic,
                    tolerance_bohr=self.constraint_tolerance_bohr,
                    maximum_iterations=self.constraint_maximum_iterations,
                )
            else:
                coordinates, velocities = self.reflecting_boundary.drift(
                    coordinates,
                    velocities,
                    mobile,
                    duration_atomic,
                )
                if self.constraints:
                    # A reflecting collision is not a free drift. Preserve its
                    # velocity impulse while applying only the constraint impulse.
                    projected, error = _project_positions(
                        coordinates, inverse, self.constraints,
                        tolerance_bohr=self.constraint_tolerance_bohr,
                        maximum_iterations=self.constraint_maximum_iterations,
                    )
                    velocities += (projected - coordinates) / duration_atomic
                    coordinates = projected
                else:
                    error = 0.0
            maximum_constraint_error = max(maximum_constraint_error, error)
            coordinate_generation += 1
            project_velocity()

        def advance(level: int, duration_atomic: float) -> None:
            kick(level, 0.5 * duration_atomic)
            if level == 0:
                drift(duration_atomic)
            else:
                substeps = self.schedule.nesting_ratios[level - 1]
                inner_duration = atomic_steps[level - 1]
                if not math.isclose(
                    substeps * inner_duration,
                    duration_atomic,
                    rel_tol=0.0,
                    abs_tol=2.0e-13 * max(1.0, duration_atomic),
                ):
                    raise RuntimeError("r-RESPA clock recursion is inconsistent")
                for _ in range(substeps):
                    advance(level - 1, inner_duration)
            kick(level, 0.5 * duration_atomic)

        advance(len(self.schedule.labels) - 1, self.outer_time_step_atomic)
        energy = float(
            sum(
                final_evaluations[label].energy_hartree
                for label in self.schedule.labels
            )
        )
        gradient = np.sum(
            [
                final_evaluations[label].gradient_hartree_per_bohr
                for label in self.schedule.labels
            ],
            axis=0,
        )
        updated = CartesianState(
            coordinates_bohr=coordinates,
            velocities_bohr_per_atomic_time=velocities,
            masses_electron=state.masses_electron,
            mobile_atoms=state.mobile_atoms,
            energy_hartree=energy,
            gradient_hartree_per_bohr=gradient,
            step=state.step + 1,
            time_atomic=state.time_atomic + self.outer_time_step_atomic,
            rng_state=state.rng_state,
            rng_stream=state.rng_stream,
            removed_degrees_of_freedom=state.removed_degrees_of_freedom,
        )
        return updated, _diagnostics(
            updated,
            self.constraints,
            maximum_constraint_error,
        )


__all__ = ["MultipleTimeStepSchedule", "ReversibleRESPA"]
