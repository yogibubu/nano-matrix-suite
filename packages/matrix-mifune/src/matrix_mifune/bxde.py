"""Boxed molecular dynamics in energy space (BXDE)."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any
import numpy as np
from .cartesian import CartesianState, DynamicsDiagnostics, EnergyGradientEvaluator
from .runner import DynamicsTrajectory, Propagator, run_dynamics

@dataclass(frozen=True)
class BXDEBox:
    lower_hartree: float
    upper_hartree: float
    def __post_init__(self) -> None:
        if not np.isfinite(self.lower_hartree) or not np.isfinite(self.upper_hartree) or self.upper_hartree <= self.lower_hartree:
            raise ValueError("BXDE box limits are invalid")

@dataclass
class BXDEController:
    box: BXDEBox
    width_hartree: float
    promote_after_upper_hits: int = 1
    box_index: int = 0
    upper_hits: int = 0
    lower_reflections: int = 0
    upper_reflections: int = 0
    def __post_init__(self) -> None:
        if self.width_hartree <= 0 or self.promote_after_upper_hits < 1:
            raise ValueError("BXDE width and promotion count must be positive")
    def inspect(self, state: CartesianState, diagnostics: DynamicsDiagnostics) -> CartesianState:
        energy = float(diagnostics.potential_energy_hartree)
        velocities = np.asarray(state.velocities_bohr_per_atomic_time, dtype=float)
        if energy >= self.box.upper_hartree:
            self.upper_reflections += 1; self.upper_hits += 1
            velocities = -velocities
            if self.upper_hits >= self.promote_after_upper_hits:
                lower = self.box.upper_hartree
                self.box = BXDEBox(lower, lower + self.width_hartree)
                self.box_index += 1; self.upper_hits = 0
            return replace(state, velocities_bohr_per_atomic_time=velocities)
        if energy <= self.box.lower_hartree:
            self.lower_reflections += 1
            return replace(state, velocities_bohr_per_atomic_time=-velocities)
        return state
    def state_dict(self) -> dict[str, Any]:
        return {"schema": "matrix.mifune.bxde_state.v1", "box_index": self.box_index, "lower_hartree": self.box.lower_hartree, "upper_hartree": self.box.upper_hartree, "width_hartree": self.width_hartree, "promote_after_upper_hits": self.promote_after_upper_hits, "upper_hits": self.upper_hits, "lower_reflections": self.lower_reflections, "upper_reflections": self.upper_reflections}

class BXDEPropagator(Propagator[CartesianState]):
    def __init__(self, propagator: Propagator[CartesianState], controller: BXDEController):
        self.propagator, self.controller = propagator, controller
    def step(self, state: CartesianState, evaluator: EnergyGradientEvaluator):
        next_state, diagnostics = self.propagator.step(state, evaluator)
        return self.controller.inspect(next_state, diagnostics), diagnostics

def run_bxde(initial_state: CartesianState, propagator: Propagator[CartesianState], evaluator: EnergyGradientEvaluator, controller: BXDEController, *, steps: int, sample_every: int = 1) -> DynamicsTrajectory[CartesianState]:
    return run_dynamics(initial_state, BXDEPropagator(propagator, controller), evaluator, steps=steps, sample_every=sample_every)

__all__ = ["BXDEBox", "BXDEController", "BXDEPropagator", "run_bxde"]
