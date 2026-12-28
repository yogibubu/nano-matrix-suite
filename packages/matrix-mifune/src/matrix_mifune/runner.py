"""Audited trajectory and replica runners for MATRIX/MIFUNE."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Generic, Protocol, Sequence, TypeVar

import numpy as np

from .capabilities import DynamicsRequirements, enforce_requirements
from .cartesian import DynamicsDiagnostics, EnergyGradientEvaluator
from .representation_adapter import validate_sampling_representation


StateT = TypeVar("StateT")


class Propagator(Protocol[StateT]):
    def step(
        self,
        state: StateT,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[StateT, DynamicsDiagnostics]:
        """Advance one complete symmetric propagation step."""


@dataclass(frozen=True)
class DynamicsTrajectory(Generic[StateT]):
    """Sparse in-memory trajectory plus complete scalar diagnostics."""

    final_state: StateT
    sampled_coordinates_bohr: tuple[np.ndarray, ...]
    diagnostics: tuple[DynamicsDiagnostics, ...]
    sampled_bias_records: tuple[dict[str, object], ...] = ()
    metadata: dict[str, str] = None
    events: tuple[object, ...] = ()
    event_frames_bohr: tuple[np.ndarray, ...] = ()


def _coordinates(state: object) -> np.ndarray:
    if hasattr(state, "atomic_coordinates_bohr"):
        return np.asarray(state.atomic_coordinates_bohr(), dtype=float)
    return np.asarray(state.coordinates_bohr, dtype=float)


def run_dynamics(
    initial_state: StateT,
    propagator: Propagator[StateT],
    evaluator: EnergyGradientEvaluator,
    *,
    steps: int,
    sample_every: int = 1,
    audit_every: int = 0,
    audit: Callable[[StateT, DynamicsDiagnostics], None] | None = None,
    requirements: DynamicsRequirements | None = None,
    representation_request=None,
    event_detector=None,
    stop_condition: Callable[[StateT, DynamicsDiagnostics], bool] | None = None,
) -> DynamicsTrajectory[StateT]:
    """Run one trajectory while preserving evaluator and long-range backend state."""

    if int(steps) < 0 or int(sample_every) < 1 or int(audit_every) < 0:
        raise ValueError("dynamics steps, sample interval or audit interval are invalid")
    if audit_every and audit is None:
        raise ValueError("a positive audit interval requires an audit callback")
    if stop_condition is not None and not callable(stop_condition):
        raise ValueError("the dynamics stop condition must be callable")
    enforce_requirements(evaluator, requirements or DynamicsRequirements())
    if representation_request is not None:
        validate_sampling_representation(representation_request)
    metadata = {
        "representation_mode": "CARTESIAN"
        if representation_request is None
        else representation_request.mode,
        "representation_purpose": "DIRECT_CARTESIAN"
        if representation_request is None
        else representation_request.purpose,
    }
    state = initial_state
    frames: list[np.ndarray] = []
    diagnostics: list[DynamicsDiagnostics] = []
    bias_records: list[dict[str, object]] = []
    events: list[object] = []
    event_frames: list[np.ndarray] = []
    for local_step in range(1, int(steps) + 1):
        state, record = propagator.step(state, evaluator)
        diagnostics.append(record)
        step_hook = getattr(evaluator, "on_step_complete", None)
        if step_hook is not None:
            state = step_hook(state)
        if event_detector is not None:
            bond_order_matrix = getattr(evaluator, "bond_order_matrix", None)
            if bond_order_matrix is None:
                raise TypeError("event detection requires evaluator.bond_order_matrix")
            event = event_detector.observe(
                int(getattr(state, "step", local_step)),
                bond_order_matrix(_coordinates(state)),
            )
            if event is not None:
                events.append(event)
                event_frames.append(_coordinates(state).copy())
        if local_step % sample_every == 0:
            frames.append(_coordinates(state).copy())
            physical = getattr(evaluator, "last_physical_energy_hartree", None)
            bias = getattr(evaluator, "last_bias_energy_hartree", None)
            variables = getattr(evaluator, "last_collective_variables", None)
            total_potential = float(record.potential_energy_hartree)
            bias_value = 0.0 if bias is None else float(bias)
            bias_records.append(
                {
                    "step": int(getattr(state, "step", local_step)),
                    "physical_energy_hartree": (
                        total_potential - bias_value
                        if physical is None
                        else float(physical)
                    ),
                    "bias_energy_hartree": bias_value,
                    "collective_variables": (
                        {}
                        if not isinstance(variables, dict)
                        else {
                            str(name): float(value)
                            for name, value in variables.items()
                        }
                    ),
                }
            )
        if audit_every and local_step % audit_every == 0:
            assert audit is not None
            audit(state, record)
        if stop_condition is not None and stop_condition(state, record):
            metadata["termination_reason"] = "stop_condition"
            break
    return DynamicsTrajectory(
        state,
        tuple(frames),
        tuple(diagnostics),
        tuple(bias_records),
        metadata,
        tuple(events),
        tuple(event_frames),
    )


def run_replica_dynamics(
    initial_states: Sequence[StateT],
    propagators: Sequence[Propagator[StateT]],
    evaluators: Sequence[EnergyGradientEvaluator],
    *,
    steps: int,
    sample_every: int = 1,
    workers: int | None = None,
    requirements: DynamicsRequirements | None = None,
    representation_request=None,
) -> tuple[DynamicsTrajectory[StateT], ...]:
    """Run independent restart-stable replicas concurrently.

    Evaluators are supplied per replica so persistent FMM/pair-list state is
    never shared unsafely between threads.
    """

    if not (
        len(initial_states) == len(propagators) == len(evaluators)
        and len(initial_states) > 0
    ):
        raise ValueError("replica states, propagators and evaluators must match")
    required = requirements or DynamicsRequirements()
    if representation_request is not None:
        validate_sampling_representation(representation_request)
    for evaluator in evaluators:
        enforce_requirements(evaluator, required)

    def run(index: int) -> DynamicsTrajectory[StateT]:
        return run_dynamics(
            initial_states[index],
            propagators[index],
            evaluators[index],
            steps=steps,
            sample_every=sample_every,
            requirements=required,
            representation_request=representation_request,
        )

    maximum_workers = len(initial_states) if workers is None else int(workers)
    if maximum_workers < 1:
        raise ValueError("replica worker count must be positive")
    if maximum_workers == 1:
        return tuple(run(index) for index in range(len(initial_states)))
    with ThreadPoolExecutor(max_workers=maximum_workers) as executor:
        return tuple(executor.map(run, range(len(initial_states))))
