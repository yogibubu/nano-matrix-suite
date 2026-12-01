"""Geometric Cartesian NVE and Langevin integrators in atomic units."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


AMU_TO_ELECTRON_MASS = 1822.888486209
FEMTOSECOND_TO_ATOMIC_TIME = 41.34137333518211
KB_HARTREE_PER_KELVIN = 3.1668115634556e-6


@dataclass(frozen=True)
class AnalyticEvaluation:
    """One analytic energy-plus-gradient evaluation in atomic units."""

    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray

    def __post_init__(self) -> None:
        gradient = np.asarray(self.gradient_hartree_per_bohr, dtype=float)
        if gradient.ndim != 2 or gradient.shape[1] != 3:
            raise ValueError("an analytic gradient must have shape (atoms, 3)")
        if not np.isfinite(self.energy_hartree) or np.any(~np.isfinite(gradient)):
            raise ValueError("energy and analytic gradient must be finite")
        object.__setattr__(self, "gradient_hartree_per_bohr", gradient.copy())


@runtime_checkable
class EnergyGradientEvaluator(Protocol):
    """Strict MD evaluator: no finite-difference or Hessian fallback is allowed."""

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        """Return energy and its analytic Cartesian gradient."""


@dataclass(frozen=True)
class DistanceConstraint:
    """A declared mechanical distance constraint, independent of bond topology."""

    left: int
    right: int
    distance_bohr: float

    def __post_init__(self) -> None:
        if (
            int(self.left) < 0
            or int(self.right) < 0
            or int(self.left) == int(self.right)
            or not np.isfinite(self.distance_bohr)
            or float(self.distance_bohr) <= 0.0
        ):
            raise ValueError("distance constraints need distinct atoms and a positive distance")


@dataclass(frozen=True)
class CartesianState:
    """Restart-complete Cartesian MD state in atomic units."""

    coordinates_bohr: np.ndarray
    velocities_bohr_per_atomic_time: np.ndarray
    masses_electron: np.ndarray
    mobile_atoms: np.ndarray
    energy_hartree: float | None = None
    gradient_hartree_per_bohr: np.ndarray | None = None
    step: int = 0
    time_atomic: float = 0.0
    rng_state: dict[str, object] | None = None
    rng_stream: int = 0
    removed_degrees_of_freedom: int = 0

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates_bohr, dtype=float)
        velocities = np.asarray(self.velocities_bohr_per_atomic_time, dtype=float)
        masses = np.asarray(self.masses_electron, dtype=float)
        mobile = np.asarray(self.mobile_atoms, dtype=bool)
        atom_count = len(coordinates)
        if (
            coordinates.shape != (atom_count, 3)
            or velocities.shape != coordinates.shape
            or masses.shape != (atom_count,)
            or mobile.shape != (atom_count,)
            or atom_count == 0
            or np.any(~np.isfinite(coordinates))
            or np.any(~np.isfinite(velocities))
            or np.any(~np.isfinite(masses))
            or np.any(masses <= 0.0)
            or int(self.step) < 0
            or int(self.removed_degrees_of_freedom) < 0
            or int(self.removed_degrees_of_freedom) > 3 * int(np.count_nonzero(mobile))
            or not np.isfinite(self.time_atomic)
            or float(self.time_atomic) < 0.0
        ):
            raise ValueError("Cartesian MD state arrays, masses, step or time are invalid")
        gradient = self.gradient_hartree_per_bohr
        if gradient is not None:
            gradient = np.asarray(gradient, dtype=float)
            if gradient.shape != coordinates.shape or np.any(~np.isfinite(gradient)):
                raise ValueError("stored MD gradient has the wrong shape or is non-finite")
            gradient = gradient.copy()
        if self.energy_hartree is not None and not np.isfinite(self.energy_hartree):
            raise ValueError("stored MD energy must be finite")
        velocities = velocities.copy()
        velocities[~mobile] = 0.0
        object.__setattr__(self, "coordinates_bohr", coordinates.copy())
        object.__setattr__(self, "velocities_bohr_per_atomic_time", velocities)
        object.__setattr__(self, "masses_electron", masses.copy())
        object.__setattr__(self, "mobile_atoms", mobile.copy())
        object.__setattr__(self, "gradient_hartree_per_bohr", gradient)
        object.__setattr__(self, "rng_state", deepcopy(self.rng_state))

    @classmethod
    def from_angstrom_amu(
        cls,
        coordinates_angstrom: np.ndarray,
        velocities_angstrom_per_femtosecond: np.ndarray,
        masses_amu: np.ndarray,
        *,
        mobile_atoms: np.ndarray | None = None,
        seed: int = 0,
        rng_stream: int = 0,
    ) -> CartesianState:
        """Construct a state while making all unit conversion explicit."""

        coordinates = np.asarray(coordinates_angstrom, dtype=float) / 0.529177210903
        velocities = (
            np.asarray(velocities_angstrom_per_femtosecond, dtype=float)
            / 0.529177210903
            / FEMTOSECOND_TO_ATOMIC_TIME
        )
        masses = np.asarray(masses_amu, dtype=float) * AMU_TO_ELECTRON_MASS
        mobile = (
            np.ones(len(coordinates), dtype=bool)
            if mobile_atoms is None
            else np.asarray(mobile_atoms, dtype=bool)
        )
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(rng_stream)]))
        return cls(
            coordinates,
            velocities,
            masses,
            mobile,
            rng_state=deepcopy(rng.bit_generator.state),
            rng_stream=int(rng_stream),
        )

    def state_dict(self) -> dict[str, object]:
        """Return a JSON-serializable, bit-restartable state."""

        return {
            "schema": "matrix.mifune.cartesian_state.v1",
            "coordinates_bohr": self.coordinates_bohr.tolist(),
            "velocities_bohr_per_atomic_time": (
                self.velocities_bohr_per_atomic_time.tolist()
            ),
            "masses_electron": self.masses_electron.tolist(),
            "mobile_atoms": self.mobile_atoms.tolist(),
            "energy_hartree": self.energy_hartree,
            "gradient_hartree_per_bohr": (
                None
                if self.gradient_hartree_per_bohr is None
                else self.gradient_hartree_per_bohr.tolist()
            ),
            "step": int(self.step),
            "time_atomic": float(self.time_atomic),
            "rng_state": deepcopy(self.rng_state),
            "rng_stream": int(self.rng_stream),
            "removed_degrees_of_freedom": int(self.removed_degrees_of_freedom),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> CartesianState:
        if state.get("schema") != "matrix.mifune.cartesian_state.v1":
            raise ValueError("unsupported Cartesian dynamics state schema")
        return cls(
            coordinates_bohr=np.asarray(state["coordinates_bohr"], dtype=float),
            velocities_bohr_per_atomic_time=np.asarray(
                state["velocities_bohr_per_atomic_time"], dtype=float
            ),
            masses_electron=np.asarray(state["masses_electron"], dtype=float),
            mobile_atoms=np.asarray(state["mobile_atoms"], dtype=bool),
            energy_hartree=(
                None
                if state.get("energy_hartree") is None
                else float(state["energy_hartree"])
            ),
            gradient_hartree_per_bohr=(
                None
                if state.get("gradient_hartree_per_bohr") is None
                else np.asarray(state["gradient_hartree_per_bohr"], dtype=float)
            ),
            step=int(state.get("step", 0)),
            time_atomic=float(state.get("time_atomic", 0.0)),
            rng_state=deepcopy(state.get("rng_state")),
            rng_stream=int(state.get("rng_stream", 0)),
            removed_degrees_of_freedom=int(
                state.get("removed_degrees_of_freedom", 0)
            ),
        )


@dataclass(frozen=True)
class DynamicsDiagnostics:
    """Per-step invariant and constraint diagnostics."""

    step: int
    time_atomic: float
    potential_energy_hartree: float
    kinetic_energy_hartree: float
    total_energy_hartree: float
    instantaneous_temperature_kelvin: float
    maximum_constraint_error_bohr: float
    degrees_of_freedom: int
    translational_kinetic_energy_hartree: float
    rotational_kinetic_energy_hartree: float


def maxwell_boltzmann_velocities(
    masses_electron: np.ndarray,
    temperature_kelvin: float,
    *,
    seed: int,
    mobile_atoms: np.ndarray | None = None,
    remove_center_of_mass: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Sample Maxwell velocities and return the exact post-sampling RNG state."""

    masses = np.asarray(masses_electron, dtype=float)
    mobile = (
        np.ones(len(masses), dtype=bool)
        if mobile_atoms is None
        else np.asarray(mobile_atoms, dtype=bool)
    )
    if (
        masses.ndim != 1
        or mobile.shape != masses.shape
        or np.any(masses <= 0.0)
        or not np.isfinite(temperature_kelvin)
        or temperature_kelvin < 0.0
    ):
        raise ValueError("masses, mobile mask or temperature are invalid")
    rng = np.random.default_rng(int(seed))
    sigma = np.sqrt(KB_HARTREE_PER_KELVIN * temperature_kelvin / masses)
    velocities = rng.normal(size=(len(masses), 3)) * sigma[:, None]
    velocities[~mobile] = 0.0
    if remove_center_of_mass and np.count_nonzero(mobile) > 1:
        selected_masses = masses[mobile]
        center_velocity = np.sum(
            selected_masses[:, None] * velocities[mobile], axis=0
        ) / np.sum(selected_masses)
        velocities[mobile] -= center_velocity
    return velocities, deepcopy(rng.bit_generator.state)


def _evaluate(
    evaluator: EnergyGradientEvaluator,
    coordinates: np.ndarray,
) -> AnalyticEvaluation:
    result = evaluator.energy_gradient(np.asarray(coordinates, dtype=float))
    if not isinstance(result, AnalyticEvaluation):
        result = AnalyticEvaluation(
            float(result.energy_hartree),
            np.asarray(result.gradient_hartree_per_bohr, dtype=float),
        )
    if result.gradient_hartree_per_bohr.shape != coordinates.shape:
        raise ValueError("evaluator gradient does not match the MD coordinates")
    return result


def _inverse_masses(state: CartesianState) -> np.ndarray:
    inverse = np.zeros(len(state.masses_electron), dtype=float)
    inverse[state.mobile_atoms] = 1.0 / state.masses_electron[state.mobile_atoms]
    return inverse


def _constraint_rank(
    coordinates: np.ndarray,
    inverse_masses: np.ndarray,
    constraints: Sequence[DistanceConstraint],
) -> int:
    """Return the numerical rank of the mass-weighted constraint Jacobian."""

    if not constraints:
        return 0
    atom_count = len(coordinates)
    rows = np.zeros((len(constraints), 3 * atom_count))
    inverse_sqrt_mass = np.sqrt(inverse_masses)
    for row, constraint in zip(rows, constraints, strict=True):
        left = int(constraint.left)
        right = int(constraint.right)
        if left >= atom_count or right >= atom_count:
            raise IndexError("constraint atom index exceeds the state")
        vector = coordinates[left] - coordinates[right]
        row[3 * left : 3 * left + 3] = inverse_sqrt_mass[left] * vector
        row[3 * right : 3 * right + 3] = -inverse_sqrt_mass[right] * vector
    return int(np.linalg.matrix_rank(rows))


def _project_positions(
    coordinates: np.ndarray,
    inverse_masses: np.ndarray,
    constraints: Sequence[DistanceConstraint],
    *,
    tolerance_bohr: float,
    maximum_iterations: int,
) -> tuple[np.ndarray, float]:
    corrected = np.asarray(coordinates, dtype=float).copy()
    if not constraints:
        return corrected, 0.0
    maximum_error = np.inf
    for _iteration in range(maximum_iterations):
        maximum_error = 0.0
        for constraint in constraints:
            left = int(constraint.left)
            right = int(constraint.right)
            if left >= len(corrected) or right >= len(corrected):
                raise IndexError("constraint atom index exceeds the state")
            vector = corrected[left] - corrected[right]
            squared = float(np.dot(vector, vector))
            target_squared = float(constraint.distance_bohr) ** 2
            error = squared - target_squared
            distance_error = abs(np.sqrt(max(squared, 0.0)) - constraint.distance_bohr)
            maximum_error = max(maximum_error, distance_error)
            if distance_error <= tolerance_bohr:
                continue
            inverse_sum = inverse_masses[left] + inverse_masses[right]
            if inverse_sum <= 0.0 or squared <= np.finfo(float).tiny:
                raise RuntimeError("an unsatisfied constraint has no mobile mass")
            multiplier = -error / (2.0 * inverse_sum * squared)
            correction = multiplier * vector
            corrected[left] += inverse_masses[left] * correction
            corrected[right] -= inverse_masses[right] * correction
        if maximum_error <= tolerance_bohr:
            return corrected, maximum_error
    raise RuntimeError(
        "SHAKE failed to converge: "
        f"{maximum_error:.6g} bohr > {tolerance_bohr:.6g} bohr"
    )


def _rattle_drift(
    coordinates: np.ndarray,
    velocities: np.ndarray,
    inverse_masses: np.ndarray,
    constraints: Sequence[DistanceConstraint],
    duration_atomic: float,
    *,
    tolerance_bohr: float,
    maximum_iterations: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Constrained drift using old bond directions and matching velocity impulses.

    SHAKE's position impulse acts along the bond at the start of the drift.
    Its momentum impulse must also be applied to the velocities; a geometric
    projection onto the new bond length alone dissipates rotational energy.
    The caller applies the final RATTLE tangent-velocity projection.
    """

    reference = np.asarray(coordinates, dtype=float)
    predicted = reference + duration_atomic * np.asarray(velocities, dtype=float)
    corrected = predicted.copy()
    if not constraints:
        return corrected, np.asarray(velocities, dtype=float).copy(), 0.0
    maximum_error = np.inf
    for _iteration in range(maximum_iterations):
        maximum_error = 0.0
        for constraint in constraints:
            left, right = int(constraint.left), int(constraint.right)
            if left >= len(corrected) or right >= len(corrected):
                raise IndexError("constraint atom index exceeds the state")
            old_bond = reference[left] - reference[right]
            new_bond = corrected[left] - corrected[right]
            squared = float(np.dot(new_bond, new_bond))
            distance_error = abs(np.sqrt(max(squared, 0.0)) - constraint.distance_bohr)
            maximum_error = max(maximum_error, distance_error)
            if distance_error <= tolerance_bohr:
                continue
            denominator = 2.0 * (inverse_masses[left] + inverse_masses[right]) * float(
                np.dot(old_bond, new_bond)
            )
            if denominator <= np.finfo(float).tiny:
                raise RuntimeError("SHAKE old and new bond directions are incompatible")
            correction = (constraint.distance_bohr**2 - squared) / denominator * old_bond
            corrected[left] += inverse_masses[left] * correction
            corrected[right] -= inverse_masses[right] * correction
        if maximum_error <= tolerance_bohr:
            updated_velocities = np.asarray(velocities, dtype=float) + (
                corrected - predicted
            ) / duration_atomic
            return corrected, updated_velocities, maximum_error
    raise RuntimeError(
        "SHAKE failed to converge: "
        f"{maximum_error:.6g} bohr > {tolerance_bohr:.6g} bohr"
    )


def _project_velocities(
    velocities: np.ndarray,
    coordinates: np.ndarray,
    inverse_masses: np.ndarray,
    constraints: Sequence[DistanceConstraint],
    *,
    tolerance: float,
    maximum_iterations: int,
) -> np.ndarray:
    corrected = np.asarray(velocities, dtype=float).copy()
    for _iteration in range(maximum_iterations):
        maximum_residual = 0.0
        for constraint in constraints:
            left = int(constraint.left)
            right = int(constraint.right)
            vector = coordinates[left] - coordinates[right]
            relative_velocity = corrected[left] - corrected[right]
            squared = float(np.dot(vector, vector))
            residual = float(np.dot(vector, relative_velocity))
            maximum_residual = max(maximum_residual, abs(residual))
            if abs(residual) <= tolerance:
                continue
            inverse_sum = inverse_masses[left] + inverse_masses[right]
            if inverse_sum <= 0.0 or squared <= np.finfo(float).tiny:
                raise RuntimeError("RATTLE cannot project an immobile constraint")
            multiplier = -residual / (inverse_sum * squared)
            correction = multiplier * vector
            corrected[left] += inverse_masses[left] * correction
            corrected[right] -= inverse_masses[right] * correction
        if maximum_residual <= tolerance:
            return corrected
    raise RuntimeError(
        "RATTLE failed to converge: "
        f"{maximum_residual:.6g} > {tolerance:.6g}"
    )


def _diagnostics(
    state: CartesianState,
    constraints: Sequence[DistanceConstraint],
    maximum_constraint_error: float,
) -> DynamicsDiagnostics:
    kinetic = 0.5 * float(
        np.sum(
            state.masses_electron[:, None]
            * state.velocities_bohr_per_atomic_time**2
        )
    )
    degrees = (
        3 * int(np.count_nonzero(state.mobile_atoms))
        - _constraint_rank(
            state.coordinates_bohr,
            _inverse_masses(state),
            constraints,
        )
        - int(state.removed_degrees_of_freedom)
    )
    temperature = (
        0.0
        if degrees <= 0
        else 2.0 * kinetic / (degrees * KB_HARTREE_PER_KELVIN)
    )
    assert state.energy_hartree is not None
    return DynamicsDiagnostics(
        step=state.step,
        time_atomic=state.time_atomic,
        potential_energy_hartree=state.energy_hartree,
        kinetic_energy_hartree=kinetic,
        total_energy_hartree=state.energy_hartree + kinetic,
        instantaneous_temperature_kelvin=temperature,
        maximum_constraint_error_bohr=maximum_constraint_error,
        degrees_of_freedom=max(degrees, 0),
        translational_kinetic_energy_hartree=kinetic,
        rotational_kinetic_energy_hartree=0.0,
    )


def _csvr_rescale(
    state: CartesianState,
    constraints: Sequence[DistanceConstraint],
    *,
    temperature_kelvin: float,
    interval_atomic: float,
    relaxation_time_atomic: float,
    initial_seed: int,
) -> CartesianState:
    """Apply one exact canonical stochastic velocity-rescaling step."""

    inverse = _inverse_masses(state)
    degrees = (
        3 * int(np.count_nonzero(state.mobile_atoms))
        - _constraint_rank(state.coordinates_bohr, inverse, constraints)
        - int(state.removed_degrees_of_freedom)
    )
    if degrees <= 0:
        return state
    velocities = state.velocities_bohr_per_atomic_time.copy()
    kinetic = 0.5 * float(
        np.sum(state.masses_electron[:, None] * velocities**2)
    )
    target_kinetic = (
        0.5 * degrees * KB_HARTREE_PER_KELVIN * float(temperature_kelvin)
    )
    damping = float(np.exp(-float(interval_atomic) / float(relaxation_time_atomic)))
    rng = np.random.default_rng(
        np.random.SeedSequence([int(initial_seed), int(state.rng_stream)])
    )
    if state.rng_state is not None:
        rng.bit_generator.state = deepcopy(state.rng_state)
    if target_kinetic == 0.0:
        scale = np.sqrt(damping)
    else:
        if kinetic <= np.finfo(float).tiny:
            raise RuntimeError(
                "CSVR cannot create a velocity direction from zero kinetic energy; "
                "initialize Maxwell--Boltzmann velocities first"
            )
        normal = float(rng.normal())
        chi_square = float(rng.chisquare(degrees - 1)) if degrees > 1 else 0.0
        ratio = target_kinetic / (degrees * kinetic)
        alpha_squared = (
            damping
            + (1.0 - damping) * ratio * (normal**2 + chi_square)
            + 2.0
            * normal
            * np.sqrt(damping * (1.0 - damping) * ratio)
        )
        alpha_squared = max(float(alpha_squared), 0.0)
        threshold = np.sqrt(
            damping / ((1.0 - damping) * ratio)
        )
        scale = np.copysign(np.sqrt(alpha_squared), normal + threshold)
    velocities[state.mobile_atoms] *= scale
    velocities[~state.mobile_atoms] = 0.0
    return replace(
        state,
        velocities_bohr_per_atomic_time=velocities,
        rng_state=deepcopy(rng.bit_generator.state),
    )


@dataclass
class CartesianEllipsoidalReflectingBoundary:
    """Event-driven specular ellipsoid for flexible Cartesian atoms."""

    center_bohr: np.ndarray
    semiaxes_bohr: np.ndarray
    rotation: np.ndarray
    safety_clearance_bohr: float = 1.0e-6
    restitution: float = 1.0
    maximum_collisions_per_drift: int = 8
    collision_count: int = 0

    def __post_init__(self) -> None:
        self.center_bohr = np.asarray(self.center_bohr, dtype=float).reshape(3)
        self.semiaxes_bohr = np.asarray(self.semiaxes_bohr, dtype=float).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=float).reshape(3, 3)
        if (
            np.any(~np.isfinite(self.center_bohr))
            or np.any(~np.isfinite(self.semiaxes_bohr))
            or np.any(self.semiaxes_bohr <= self.safety_clearance_bohr)
            or not np.allclose(
                self.rotation.T @ self.rotation,
                np.eye(3),
                atol=2.0e-12,
                rtol=0.0,
            )
            or np.linalg.det(self.rotation) <= 0.0
            or not np.isfinite(self.safety_clearance_bohr)
            or self.safety_clearance_bohr <= 0.0
            or not np.isfinite(self.restitution)
            or not 0.0 <= self.restitution <= 1.0
            or int(self.maximum_collisions_per_drift) < 1
        ):
            raise ValueError("Cartesian reflecting ellipsoid parameters are invalid")

    @property
    def guarded_semiaxes_bohr(self) -> np.ndarray:
        return self.semiaxes_bohr - float(self.safety_clearance_bohr)

    def scaled_radii(self, coordinates_bohr: np.ndarray) -> np.ndarray:
        local = (
            np.asarray(coordinates_bohr, dtype=float) - self.center_bohr
        ) @ self.rotation
        return np.linalg.norm(local / self.guarded_semiaxes_bohr, axis=1)

    def drift(
        self,
        coordinates_bohr: np.ndarray,
        velocities_bohr_per_atomic_time: np.ndarray,
        mobile_atoms: np.ndarray,
        duration_atomic: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        coordinates = np.asarray(coordinates_bohr, dtype=float).copy()
        velocities = np.asarray(
            velocities_bohr_per_atomic_time, dtype=float
        ).copy()
        axes = self.guarded_semiaxes_bohr
        duration = float(duration_atomic)
        if np.any(self.scaled_radii(coordinates) >= 1.0):
            raise ValueError("Cartesian atom starts outside the reflecting boundary")
        for index in np.flatnonzero(np.asarray(mobile_atoms, dtype=bool)):
            point = coordinates[index]
            velocity = velocities[index]
            remaining = duration
            for collision in range(self.maximum_collisions_per_drift + 1):
                candidate = point + remaining * velocity
                local_candidate = (candidate - self.center_bohr) @ self.rotation
                if np.linalg.norm(local_candidate / axes) < 1.0:
                    point = candidate
                    remaining = 0.0
                    break
                if collision >= self.maximum_collisions_per_drift:
                    raise RuntimeError(
                        "too many Cartesian wall collisions in one drift"
                    )
                local_point = (point - self.center_bohr) @ self.rotation
                scaled_point = local_point / axes
                scaled_velocity = (velocity @ self.rotation) / axes
                quadratic = float(np.dot(scaled_velocity, scaled_velocity))
                linear = 2.0 * float(np.dot(scaled_point, scaled_velocity))
                constant = float(np.dot(scaled_point, scaled_point) - 1.0)
                discriminant = linear * linear - 4.0 * quadratic * constant
                if quadratic <= 0.0 or discriminant < 0.0:
                    raise RuntimeError(
                        "Cartesian wall crossing has no finite impact time"
                    )
                roots = (
                    (-linear - np.sqrt(discriminant)) / (2.0 * quadratic),
                    (-linear + np.sqrt(discriminant)) / (2.0 * quadratic),
                )
                impact_time = min(
                    value for value in roots if value > np.finfo(float).eps
                )
                if impact_time > remaining * (1.0 + 1.0e-12):
                    raise RuntimeError("Cartesian wall impact lies beyond the drift")
                impact = point + impact_time * velocity
                local_impact = (impact - self.center_bohr) @ self.rotation
                normal = (local_impact / axes**2) @ self.rotation.T
                normal /= np.linalg.norm(normal)
                outward = float(np.dot(velocity, normal))
                if outward <= 0.0:
                    raise RuntimeError(
                        "Cartesian wall crossing has no outward velocity"
                    )
                velocity -= (1.0 + self.restitution) * outward * normal
                point = impact - 1.0e-12 * normal
                remaining = max(0.0, remaining - impact_time)
                self.collision_count += 1
            if remaining > np.finfo(float).eps * max(1.0, duration):
                raise RuntimeError("Cartesian reflecting drift did not finish")
            coordinates[index] = point
            velocities[index] = velocity
        return coordinates, velocities

    def constrained_drift(
        self,
        coordinates_bohr: np.ndarray,
        velocities_bohr_per_atomic_time: np.ndarray,
        inverse_masses: np.ndarray,
        constraints: Sequence[DistanceConstraint],
        duration_atomic: float,
        *,
        tolerance_bohr: float,
        velocity_tolerance: float,
        maximum_iterations: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Reflect a constrained molecule with one tangent-space contact impulse.

        Reflecting sites independently and projecting their positions afterward
        changes a rigid molecule's kinetic energy and can move it outside the
        wall. Locate the first constrained contact instead, reflect the contact
        velocity in the constraint tangent space, then finish the RATTLE drift.
        """

        coordinates = np.asarray(coordinates_bohr, dtype=float).copy()
        velocities = np.asarray(velocities_bohr_per_atomic_time, dtype=float).copy()
        if np.any(self.scaled_radii(coordinates) >= 1.0):
            raise ValueError("constrained molecule starts outside the reflecting boundary")
        duration = float(duration_atomic)
        remaining = duration
        constraint_error = 0.0
        for collision in range(self.maximum_collisions_per_drift + 1):
            # The constrained path need not be a straight line. Subdivide only
            # steps whose free endpoint threatens the boundary; ordinary steps
            # take the collision-free RATTLE path in VelocityVerlet.step.
            lower = 0.0
            impact = None
            for upper in np.linspace(remaining / 8.0, remaining, 8):
                trial = _rattle_drift(
                    coordinates, velocities, inverse_masses, constraints,
                    float(upper), tolerance_bohr=tolerance_bohr,
                    maximum_iterations=maximum_iterations,
                )
                if np.any(self.scaled_radii(trial[0]) >= 1.0):
                    impact = float(upper)
                    break
                lower = float(upper)
            if impact is None:
                return trial
            if collision >= self.maximum_collisions_per_drift:
                raise RuntimeError("too many constrained wall collisions in one drift")
            for _ in range(60):
                middle = 0.5 * (lower + impact)
                trial = _rattle_drift(
                    coordinates, velocities, inverse_masses, constraints,
                    middle, tolerance_bohr=tolerance_bohr,
                    maximum_iterations=maximum_iterations,
                )
                if np.any(self.scaled_radii(trial[0]) >= 1.0):
                    impact = middle
                else:
                    lower = middle
            contact_time = max(0.0, lower - 1.0e-6 * remaining)
            if contact_time == 0.0:
                contact_coordinates = coordinates.copy()
                contact_velocities = velocities.copy()
                constraint_error = 0.0
            else:
                contact_coordinates, contact_velocities, constraint_error = _rattle_drift(
                    coordinates, velocities, inverse_masses, constraints,
                    contact_time, tolerance_bohr=tolerance_bohr,
                    maximum_iterations=maximum_iterations,
                )
            contact_velocities = _project_velocities(
                contact_velocities, contact_coordinates, inverse_masses,
                constraints, tolerance=velocity_tolerance,
                maximum_iterations=maximum_iterations,
            )
            boundary_trial = _rattle_drift(
                coordinates, velocities, inverse_masses, constraints,
                impact, tolerance_bohr=tolerance_bohr,
                maximum_iterations=maximum_iterations,
            )
            contact = int(np.argmax(self.scaled_radii(boundary_trial[0])))
            point = boundary_trial[0][contact]
            local = (point - self.center_bohr) @ self.rotation
            normal = (local / self.guarded_semiaxes_bohr**2) @ self.rotation.T
            normal /= np.linalg.norm(normal)
            outward_speed = float(np.dot(contact_velocities[contact], normal))
            response = np.zeros_like(velocities)
            response[contact] = inverse_masses[contact] * normal
            response = _project_velocities(
                response, contact_coordinates, inverse_masses, constraints,
                tolerance=velocity_tolerance,
                maximum_iterations=maximum_iterations,
            )
            mobility = float(np.dot(response[contact], normal))
            if outward_speed <= 0.0 or mobility <= np.finfo(float).tiny:
                raise RuntimeError("constrained wall contact has no outward mobility")
            impulse = (1.0 + self.restitution) * outward_speed / mobility
            velocities = contact_velocities - impulse * response
            velocities = _project_velocities(
                velocities, contact_coordinates, inverse_masses, constraints,
                tolerance=velocity_tolerance,
                maximum_iterations=maximum_iterations,
            )
            coordinates = contact_coordinates
            remaining -= contact_time
            self.collision_count += 1
            if remaining <= np.finfo(float).eps * max(1.0, duration):
                return coordinates, velocities, constraint_error
        raise RuntimeError("constrained reflecting drift did not finish")


@dataclass(frozen=True)
class VelocityVerlet:
    """Time-reversible NVE velocity Verlet with optional SHAKE/RATTLE."""

    time_step_atomic: float
    constraints: tuple[DistanceConstraint, ...] = ()
    constraint_tolerance_bohr: float = 1.0e-10
    constraint_velocity_tolerance: float = 1.0e-12
    constraint_maximum_iterations: int = 100
    reflecting_boundary: CartesianEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.time_step_atomic)
            or self.time_step_atomic <= 0.0
            or self.constraint_tolerance_bohr <= 0.0
            or self.constraint_velocity_tolerance <= 0.0
            or int(self.constraint_maximum_iterations) < 1
        ):
            raise ValueError("velocity-Verlet step or constraint controls are invalid")
        object.__setattr__(self, "constraints", tuple(self.constraints))

    @classmethod
    def from_femtoseconds(
        cls,
        time_step_femtosecond: float,
        **kwargs: object,
    ) -> VelocityVerlet:
        return cls(
            float(time_step_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME,
            **kwargs,
        )

    def step(
        self,
        state: CartesianState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[CartesianState, DynamicsDiagnostics]:
        evaluation = (
            _evaluate(evaluator, state.coordinates_bohr)
            if state.gradient_hartree_per_bohr is None
            else AnalyticEvaluation(
                float(state.energy_hartree),
                state.gradient_hartree_per_bohr,
            )
        )
        inverse = _inverse_masses(state)
        mobile = state.mobile_atoms
        velocities = state.velocities_bohr_per_atomic_time.copy()
        velocities[mobile] -= (
            0.5
            * self.time_step_atomic
            * evaluation.gradient_hartree_per_bohr[mobile]
            * inverse[:, None][mobile]
        )
        velocities = _project_velocities(
            velocities,
            state.coordinates_bohr,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        if self.reflecting_boundary is None:
            coordinates, velocities, constraint_error = _rattle_drift(
                state.coordinates_bohr, velocities, inverse, self.constraints,
                self.time_step_atomic,
                tolerance_bohr=self.constraint_tolerance_bohr,
                maximum_iterations=self.constraint_maximum_iterations,
            )
        else:
            boundary = self.reflecting_boundary
            free_endpoint = state.coordinates_bohr + self.time_step_atomic * velocities
            collision_free = np.all(boundary.scaled_radii(free_endpoint) < 1.0)
            if collision_free:
                candidate = _rattle_drift(
                    state.coordinates_bohr, velocities, inverse, self.constraints,
                    self.time_step_atomic,
                    tolerance_bohr=self.constraint_tolerance_bohr,
                    maximum_iterations=self.constraint_maximum_iterations,
                )
                collision_free = np.all(boundary.scaled_radii(candidate[0]) < 1.0)
            if collision_free:
                coordinates, velocities, constraint_error = candidate
            elif self.constraints:
                coordinates, velocities, constraint_error = boundary.constrained_drift(
                    state.coordinates_bohr, velocities, inverse, self.constraints,
                    self.time_step_atomic,
                    tolerance_bohr=self.constraint_tolerance_bohr,
                    velocity_tolerance=self.constraint_velocity_tolerance,
                    maximum_iterations=self.constraint_maximum_iterations,
                )
            else:
                coordinates, velocities = boundary.drift(
                    state.coordinates_bohr,
                    velocities,
                    mobile,
                    self.time_step_atomic,
                )
                constraint_error = 0.0
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        new_evaluation = _evaluate(evaluator, coordinates)
        velocities[mobile] -= (
            0.5
            * self.time_step_atomic
            * new_evaluation.gradient_hartree_per_bohr[mobile]
            * np.repeat(inverse, 3).reshape(-1, 3)[mobile]
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        velocities[~state.mobile_atoms] = 0.0
        updated = replace(
            state,
            coordinates_bohr=coordinates,
            velocities_bohr_per_atomic_time=velocities,
            energy_hartree=new_evaluation.energy_hartree,
            gradient_hartree_per_bohr=new_evaluation.gradient_hartree_per_bohr,
            step=state.step + 1,
            time_atomic=state.time_atomic + self.time_step_atomic,
        )
        return updated, _diagnostics(updated, self.constraints, constraint_error)


@dataclass(frozen=True)
class CSVRVelocityVerlet:
    """Symmetric velocity-Verlet with canonical stochastic velocity rescaling."""

    time_step_atomic: float
    temperature_kelvin: float
    relaxation_time_atomic: float
    constraints: tuple[DistanceConstraint, ...] = ()
    constraint_tolerance_bohr: float = 1.0e-10
    constraint_velocity_tolerance: float = 1.0e-12
    constraint_maximum_iterations: int = 100
    initial_seed: int = 0
    reflecting_boundary: CartesianEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.time_step_atomic)
            or self.time_step_atomic <= 0.0
            or not np.isfinite(self.temperature_kelvin)
            or self.temperature_kelvin < 0.0
            or not np.isfinite(self.relaxation_time_atomic)
            or self.relaxation_time_atomic <= 0.0
        ):
            raise ValueError("CSVR step, temperature or relaxation time is invalid")
        object.__setattr__(self, "constraints", tuple(self.constraints))

    @classmethod
    def from_femtoseconds(
        cls,
        time_step_femtosecond: float,
        temperature_kelvin: float,
        relaxation_time_femtosecond: float,
        **kwargs: object,
    ) -> CSVRVelocityVerlet:
        return cls(
            time_step_atomic=(
                float(time_step_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME
            ),
            temperature_kelvin=float(temperature_kelvin),
            relaxation_time_atomic=(
                float(relaxation_time_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME
            ),
            **kwargs,
        )

    def step(
        self,
        state: CartesianState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[CartesianState, DynamicsDiagnostics]:
        half = 0.5 * self.time_step_atomic
        first = _csvr_rescale(
            state,
            self.constraints,
            temperature_kelvin=self.temperature_kelvin,
            interval_atomic=half,
            relaxation_time_atomic=self.relaxation_time_atomic,
            initial_seed=self.initial_seed,
        )
        verlet = VelocityVerlet(
            self.time_step_atomic,
            constraints=self.constraints,
            constraint_tolerance_bohr=self.constraint_tolerance_bohr,
            constraint_velocity_tolerance=self.constraint_velocity_tolerance,
            constraint_maximum_iterations=self.constraint_maximum_iterations,
            reflecting_boundary=self.reflecting_boundary,
        )
        propagated, diagnostics = verlet.step(first, evaluator)
        updated = _csvr_rescale(
            propagated,
            self.constraints,
            temperature_kelvin=self.temperature_kelvin,
            interval_atomic=half,
            relaxation_time_atomic=self.relaxation_time_atomic,
            initial_seed=self.initial_seed,
        )
        return updated, _diagnostics(
            updated,
            self.constraints,
            diagnostics.maximum_constraint_error_bohr,
        )


@dataclass(frozen=True)
class BAOABLangevin:
    """BAOAB Langevin with an exact Ornstein--Uhlenbeck momentum step."""

    time_step_atomic: float
    temperature_kelvin: float
    friction_per_atomic_time: float
    constraints: tuple[DistanceConstraint, ...] = ()
    constraint_tolerance_bohr: float = 1.0e-10
    constraint_velocity_tolerance: float = 1.0e-12
    constraint_maximum_iterations: int = 100
    initial_seed: int = 0
    reflecting_boundary: CartesianEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.time_step_atomic)
            or self.time_step_atomic <= 0.0
            or not np.isfinite(self.temperature_kelvin)
            or self.temperature_kelvin < 0.0
            or not np.isfinite(self.friction_per_atomic_time)
            or self.friction_per_atomic_time < 0.0
        ):
            raise ValueError("BAOAB time step, temperature or friction is invalid")
        object.__setattr__(self, "constraints", tuple(self.constraints))

    @classmethod
    def from_femtoseconds(
        cls,
        time_step_femtosecond: float,
        temperature_kelvin: float,
        friction_per_femtosecond: float,
        **kwargs: object,
    ) -> BAOABLangevin:
        return cls(
            time_step_atomic=(
                float(time_step_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME
            ),
            temperature_kelvin=float(temperature_kelvin),
            friction_per_atomic_time=(
                float(friction_per_femtosecond) / FEMTOSECOND_TO_ATOMIC_TIME
            ),
            **kwargs,
        )

    def step(
        self,
        state: CartesianState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[CartesianState, DynamicsDiagnostics]:
        evaluation = (
            _evaluate(evaluator, state.coordinates_bohr)
            if state.gradient_hartree_per_bohr is None
            else AnalyticEvaluation(
                float(state.energy_hartree),
                state.gradient_hartree_per_bohr,
            )
        )
        inverse = _inverse_masses(state)
        inverse_xyz = inverse[:, None]
        mobile = state.mobile_atoms
        velocities = state.velocities_bohr_per_atomic_time.copy()
        coordinates = state.coordinates_bohr.copy()

        velocities[mobile] -= (
            0.5
            * self.time_step_atomic
            * evaluation.gradient_hartree_per_bohr[mobile]
            * inverse_xyz[mobile]
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        if self.reflecting_boundary is None:
            coordinates[mobile] += 0.5 * self.time_step_atomic * velocities[mobile]
        else:
            coordinates, velocities = self.reflecting_boundary.drift(
                coordinates,
                velocities,
                mobile,
                0.5 * self.time_step_atomic,
            )
        coordinates, first_error = _project_positions(
            coordinates,
            inverse,
            self.constraints,
            tolerance_bohr=self.constraint_tolerance_bohr,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )

        rng = np.random.default_rng(
            np.random.SeedSequence([int(self.initial_seed), int(state.rng_stream)])
        )
        if state.rng_state is not None:
            rng.bit_generator.state = deepcopy(state.rng_state)
        damping = np.exp(-self.friction_per_atomic_time * self.time_step_atomic)
        variance = (
            KB_HARTREE_PER_KELVIN
            * self.temperature_kelvin
            * (1.0 - damping**2)
            * inverse
        )
        noise = rng.normal(size=velocities.shape)
        velocities[mobile] = (
            damping * velocities[mobile]
            + np.sqrt(variance[:, None][mobile]) * noise[mobile]
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )

        if self.reflecting_boundary is None:
            coordinates[mobile] += 0.5 * self.time_step_atomic * velocities[mobile]
        else:
            coordinates, velocities = self.reflecting_boundary.drift(
                coordinates,
                velocities,
                mobile,
                0.5 * self.time_step_atomic,
            )
        coordinates, second_error = _project_positions(
            coordinates,
            inverse,
            self.constraints,
            tolerance_bohr=self.constraint_tolerance_bohr,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        new_evaluation = _evaluate(evaluator, coordinates)
        velocities[mobile] -= (
            0.5
            * self.time_step_atomic
            * new_evaluation.gradient_hartree_per_bohr[mobile]
            * inverse_xyz[mobile]
        )
        velocities = _project_velocities(
            velocities,
            coordinates,
            inverse,
            self.constraints,
            tolerance=self.constraint_velocity_tolerance,
            maximum_iterations=self.constraint_maximum_iterations,
        )
        velocities[~state.mobile_atoms] = 0.0
        updated = replace(
            state,
            coordinates_bohr=coordinates,
            velocities_bohr_per_atomic_time=velocities,
            energy_hartree=new_evaluation.energy_hartree,
            gradient_hartree_per_bohr=new_evaluation.gradient_hartree_per_bohr,
            step=state.step + 1,
            time_atomic=state.time_atomic + self.time_step_atomic,
            rng_state=deepcopy(rng.bit_generator.state),
        )
        return updated, _diagnostics(
            updated,
            self.constraints,
            max(first_error, second_error),
        )
