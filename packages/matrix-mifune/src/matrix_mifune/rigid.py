"""Quaternion Lie-group dynamics for explicitly declared rigid bodies."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
from typing import Sequence

import numpy as np

from .cartesian import (
    AnalyticEvaluation,
    DynamicsDiagnostics,
    EnergyGradientEvaluator,
    FEMTOSECOND_TO_ATOMIC_TIME,
    KB_HARTREE_PER_KELVIN,
    _evaluate,
)
from .native_kernels import (
    native_mifune_backend,
    rigid_atomic_coordinates,
    rigid_forces_and_torques,
    rigid_advance_orientations,
    native_rigid_orientation_available,
)


def quaternion_normalize(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (4,) or not np.isfinite(norm) or norm <= np.finfo(float).tiny:
        raise ValueError("a quaternion must be finite and nonzero")
    normalized = value / norm
    return normalized if normalized[0] >= 0.0 else -normalized


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.asarray(left, dtype=float)
    rw, rx, ry, rz = np.asarray(right, dtype=float)
    return np.asarray(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )


def quaternion_from_rotation_vector(vector: np.ndarray) -> np.ndarray:
    rotation = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(rotation))
    if angle < 1.0e-14:
        scale = 0.5 - angle**2 / 48.0
        return quaternion_normalize(
            np.asarray((1.0 - angle**2 / 8.0, *(scale * rotation)))
        )
    half = 0.5 * angle
    return np.asarray((np.cos(half), *(np.sin(half) * rotation / angle)))


def quaternion_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion_normalize(quaternion)
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        )
    )


def quaternion_from_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to the canonical unit quaternion."""

    matrix = np.asarray(rotation, dtype=float)
    if (
        matrix.shape != (3, 3)
        or np.any(~np.isfinite(matrix))
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=2.0e-12, rtol=0.0)
        or np.linalg.det(matrix) < 0.0
    ):
        raise ValueError("quaternion conversion requires a proper rotation matrix")
    symmetric = np.asarray(
        (
            (
                matrix[0, 0] - matrix[1, 1] - matrix[2, 2],
                matrix[0, 1] + matrix[1, 0],
                matrix[0, 2] + matrix[2, 0],
                matrix[2, 1] - matrix[1, 2],
            ),
            (
                matrix[0, 1] + matrix[1, 0],
                matrix[1, 1] - matrix[0, 0] - matrix[2, 2],
                matrix[1, 2] + matrix[2, 1],
                matrix[0, 2] - matrix[2, 0],
            ),
            (
                matrix[0, 2] + matrix[2, 0],
                matrix[1, 2] + matrix[2, 1],
                matrix[2, 2] - matrix[0, 0] - matrix[1, 1],
                matrix[1, 0] - matrix[0, 1],
            ),
            (
                matrix[2, 1] - matrix[1, 2],
                matrix[0, 2] - matrix[2, 0],
                matrix[1, 0] - matrix[0, 1],
                np.trace(matrix),
            ),
        )
    )
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    xyzw = eigenvectors[:, int(np.argmax(eigenvalues))]
    return quaternion_normalize(
        np.asarray((xyzw[3], xyzw[0], xyzw[1], xyzw[2]))
    )


@dataclass(frozen=True)
class RigidBodyTopology:
    """Principal-axis body geometries and inertias in atomic units."""

    body_coordinates_bohr: tuple[np.ndarray, ...]
    body_atom_masses_electron: tuple[np.ndarray, ...]
    body_masses_electron: np.ndarray
    body_inertia_electron_bohr2: np.ndarray
    body_active_rotation_axes: np.ndarray | None = None
    _flat_body_coordinates_bohr: np.ndarray = field(
        init=False,
        repr=False,
        compare=False,
    )
    _body_offsets: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        coordinates = tuple(np.asarray(value, dtype=float) for value in self.body_coordinates_bohr)
        atom_masses = tuple(
            np.asarray(value, dtype=float) for value in self.body_atom_masses_electron
        )
        body_masses = np.asarray(self.body_masses_electron, dtype=float)
        inertia = np.asarray(self.body_inertia_electron_bohr2, dtype=float)
        active_rotation = (
            inertia > np.maximum(1., np.max(inertia,axis=1))[:,None]*1.0e-12
            if self.body_active_rotation_axes is None
            else np.asarray(self.body_active_rotation_axes, dtype=bool)
        )
        body_count = len(coordinates)
        if (
            body_count == 0
            or len(atom_masses) != body_count
            or body_masses.shape != (body_count,)
            or inertia.shape != (body_count, 3)
            or active_rotation.shape != (body_count, 3)
            or np.any(body_masses <= 0.0)
            or np.any(inertia < 0.0)
            or np.any(~np.isfinite(body_masses))
            or np.any(~np.isfinite(inertia))
        ):
            raise ValueError("rigid-body topology masses or inertia are invalid")
        for xyz, masses in zip(coordinates, atom_masses, strict=True):
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or masses.shape != (len(xyz),)
                or len(xyz) < 1
                or np.any(masses <= 0.0)
                or np.any(~np.isfinite(xyz))
                or np.any(~np.isfinite(masses))
                or np.linalg.norm(np.sum(masses[:, None] * xyz, axis=0)) > 1.0e-9
            ):
                raise ValueError("body coordinates must be finite and center-of-mass centered")
        object.__setattr__(
            self,
            "body_coordinates_bohr",
            tuple(value.copy() for value in coordinates),
        )
        object.__setattr__(
            self,
            "body_atom_masses_electron",
            tuple(value.copy() for value in atom_masses),
        )
        counts = np.fromiter((len(value) for value in coordinates), dtype=np.intp)
        offsets = np.empty(body_count + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        object.__setattr__(
            self,
            "_flat_body_coordinates_bohr",
            np.ascontiguousarray(np.concatenate(coordinates, axis=0)),
        )
        object.__setattr__(self, "_body_offsets", offsets)
        object.__setattr__(self, "body_masses_electron", body_masses.copy())
        object.__setattr__(
            self,
            "body_inertia_electron_bohr2",
            inertia.copy(),
        )
        object.__setattr__(
            self,
            "body_active_rotation_axes",
            active_rotation.copy(),
        )

    @classmethod
    def from_body_geometries(
        cls,
        coordinates_bohr: Sequence[np.ndarray],
        masses_electron: Sequence[np.ndarray],
    ) -> RigidBodyTopology:
        """Center each body and rotate it into a deterministic principal frame."""

        body_coordinates = []
        body_atom_masses = []
        body_masses = []
        body_inertia = []
        for raw_coordinates, raw_masses in zip(
            coordinates_bohr,
            masses_electron,
            strict=True,
        ):
            xyz = np.asarray(raw_coordinates, dtype=float)
            masses = np.asarray(raw_masses, dtype=float)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or masses.shape != (len(xyz),):
                raise ValueError("each rigid body needs matching (atoms, 3) and mass arrays")
            total_mass = float(np.sum(masses))
            centered = xyz - np.sum(masses[:, None] * xyz, axis=0) / total_mass
            inertia_tensor = np.zeros((3, 3), dtype=float)
            for mass, point in zip(masses, centered, strict=True):
                inertia_tensor += mass * (
                    np.dot(point, point) * np.eye(3) - np.outer(point, point)
                )
            if len(xyz) == 1:
                eigenvalues = np.zeros(3)
                eigenvectors = np.eye(3)
            else:
                eigenvalues, eigenvectors = np.linalg.eigh(inertia_tensor)
                threshold=max(1.,float(np.max(np.abs(eigenvalues))))*1.0e-12
                eigenvalues[np.abs(eigenvalues) <= threshold] = 0.0
            if np.linalg.det(eigenvectors) < 0.0:
                eigenvectors[:, 0] *= -1.0
            body_coordinates.append(centered @ eigenvectors)
            body_atom_masses.append(masses)
            body_masses.append(total_mass)
            body_inertia.append(eigenvalues)
        return cls(
            tuple(body_coordinates),
            tuple(body_atom_masses),
            np.asarray(body_masses),
            np.asarray(body_inertia),
        )

    @property
    def atom_count(self) -> int:
        return sum(len(value) for value in self.body_coordinates_bohr)

    def state_dict(self) -> dict[str, object]:
        return {
            "body_coordinates_bohr": [
                value.tolist() for value in self.body_coordinates_bohr
            ],
            "body_atom_masses_electron": [
                value.tolist() for value in self.body_atom_masses_electron
            ],
            "body_masses_electron": self.body_masses_electron.tolist(),
            "body_inertia_electron_bohr2": (
                self.body_inertia_electron_bohr2.tolist()
            ),
            "body_active_rotation_axes": self.body_active_rotation_axes.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> RigidBodyTopology:
        return cls(
            tuple(
                np.asarray(value, dtype=float)
                for value in state["body_coordinates_bohr"]
            ),
            tuple(
                np.asarray(value, dtype=float)
                for value in state["body_atom_masses_electron"]
            ),
            np.asarray(state["body_masses_electron"], dtype=float),
            np.asarray(state["body_inertia_electron_bohr2"], dtype=float),
            (
                None
                if state.get("body_active_rotation_axes") is None
                else np.asarray(state["body_active_rotation_axes"], dtype=bool)
            ),
        )


@dataclass(frozen=True)
class RigidBodyState:
    """Restart-complete translational and rotational rigid-body state."""

    topology: RigidBodyTopology
    centers_bohr: np.ndarray
    quaternions: np.ndarray
    linear_velocities_bohr_per_atomic_time: np.ndarray
    angular_momenta_atomic: np.ndarray
    mobile_bodies: np.ndarray
    energy_hartree: float | None = None
    atomic_gradient_hartree_per_bohr: np.ndarray | None = None
    step: int = 0
    time_atomic: float = 0.0
    rng_state: dict[str, object] | None = None
    rng_stream: int = 0
    removed_degrees_of_freedom: int = 0

    def __post_init__(self) -> None:
        body_count = len(self.topology.body_coordinates_bohr)
        centers = np.asarray(self.centers_bohr, dtype=float)
        quaternions = np.asarray(self.quaternions, dtype=float)
        velocities = np.asarray(
            self.linear_velocities_bohr_per_atomic_time,
            dtype=float,
        )
        momenta = np.asarray(self.angular_momenta_atomic, dtype=float)
        mobile = np.asarray(self.mobile_bodies, dtype=bool)
        if (
            centers.shape != (body_count, 3)
            or quaternions.shape != (body_count, 4)
            or velocities.shape != (body_count, 3)
            or momenta.shape != (body_count, 3)
            or mobile.shape != (body_count,)
            or np.any(~np.isfinite(centers))
            or np.any(~np.isfinite(quaternions))
            or np.any(~np.isfinite(velocities))
            or np.any(~np.isfinite(momenta))
            or int(self.step) < 0
            or int(self.removed_degrees_of_freedom) < 0
            or int(self.removed_degrees_of_freedom)
            > sum(
                3 + int(np.count_nonzero(active))
                for active, is_mobile in zip(
                    self.topology.body_active_rotation_axes,
                    mobile,
                    strict=True,
                )
                if is_mobile
            )
            or not np.isfinite(self.time_atomic)
            or self.time_atomic < 0.0
        ):
            raise ValueError("rigid-body state arrays, step or time are invalid")
        if native_mifune_backend(self.topology.atom_count).accelerated:
            norms = np.linalg.norm(quaternions, axis=1)
            if np.any(~np.isfinite(norms)) or np.any(norms <= np.finfo(float).tiny):
                raise ValueError("a quaternion must be finite and nonzero")
            normalized = quaternions / norms[:, None]
            normalized[normalized[:, 0] < 0.] *= -1.
        else:
            normalized = np.asarray([quaternion_normalize(value) for value in quaternions])
        velocities = velocities.copy()
        momenta = momenta.copy()
        for index, (quaternion, active) in enumerate(
            zip(
                normalized,
                self.topology.body_active_rotation_axes,
                strict=True,
            )
        ):
            if np.all(active):
                continue
            rotation = quaternion_rotation_matrix(quaternion)
            body_momentum = rotation.T @ momenta[index]
            body_momentum[~active] = 0.0
            momenta[index] = rotation @ body_momentum
        velocities[~mobile] = 0.0
        momenta[~mobile] = 0.0
        gradient = self.atomic_gradient_hartree_per_bohr
        if gradient is not None:
            gradient = np.asarray(gradient, dtype=float)
            if gradient.shape != (self.topology.atom_count, 3) or np.any(
                ~np.isfinite(gradient)
            ):
                raise ValueError("stored rigid-body atomic gradient is invalid")
            gradient = gradient.copy()
        object.__setattr__(self, "centers_bohr", centers.copy())
        object.__setattr__(self, "quaternions", normalized)
        object.__setattr__(
            self,
            "linear_velocities_bohr_per_atomic_time",
            velocities,
        )
        object.__setattr__(self, "angular_momenta_atomic", momenta)
        object.__setattr__(self, "mobile_bodies", mobile.copy())
        object.__setattr__(self, "atomic_gradient_hartree_per_bohr", gradient)
        object.__setattr__(self, "rng_state", deepcopy(self.rng_state))

    def atomic_coordinates_bohr(self) -> np.ndarray:
        if native_mifune_backend(self.topology.atom_count).accelerated:
            return rigid_atomic_coordinates(
                self.centers_bohr,
                self.quaternions,
                self.topology._flat_body_coordinates_bohr,
                self.topology._body_offsets,
            )
        atoms = []
        for center, quaternion, body in zip(
            self.centers_bohr,
            self.quaternions,
            self.topology.body_coordinates_bohr,
            strict=True,
        ):
            rotation = quaternion_rotation_matrix(quaternion)
            atoms.append(center + body @ rotation.T)
        return np.concatenate(atoms, axis=0)

    @classmethod
    def from_body_geometries(
        cls,
        body_geometries_bohr: Sequence[np.ndarray],
        body_atom_masses_electron: Sequence[np.ndarray],
        *,
        linear_velocities_bohr_per_atomic_time: np.ndarray | None = None,
        angular_momenta_atomic: np.ndarray | None = None,
        mobile_bodies: np.ndarray | None = None,
        rng_state: dict[str, object] | None = None,
        rng_stream: int = 0,
    ) -> RigidBodyState:
        """Construct a state that exactly reproduces oriented input bodies."""

        geometries = tuple(
            np.asarray(value, dtype=float) for value in body_geometries_bohr
        )
        masses = tuple(
            np.asarray(value, dtype=float) for value in body_atom_masses_electron
        )
        topology = RigidBodyTopology.from_body_geometries(geometries, masses)
        centers = []
        quaternions = []
        for geometry, atom_masses, body in zip(
            geometries,
            masses,
            topology.body_coordinates_bohr,
            strict=True,
        ):
            center = np.sum(atom_masses[:, None] * geometry, axis=0) / np.sum(
                atom_masses
            )
            target = geometry - center
            left, _singular, right_transpose = np.linalg.svd(body.T @ target)
            row_rotation = left @ right_transpose
            if np.linalg.det(row_rotation) < 0.0:
                left[:, -1] *= -1.0
                row_rotation = left @ right_transpose
            centers.append(center)
            quaternions.append(
                quaternion_from_rotation_matrix(row_rotation.T)
            )
        count = len(geometries)
        state = cls(
            topology=topology,
            centers_bohr=np.asarray(centers),
            quaternions=np.asarray(quaternions),
            linear_velocities_bohr_per_atomic_time=(
                np.zeros((count, 3))
                if linear_velocities_bohr_per_atomic_time is None
                else np.asarray(
                    linear_velocities_bohr_per_atomic_time,
                    dtype=float,
                )
            ),
            angular_momenta_atomic=(
                np.zeros((count, 3))
                if angular_momenta_atomic is None
                else np.asarray(angular_momenta_atomic, dtype=float)
            ),
            mobile_bodies=(
                np.ones(count, dtype=bool)
                if mobile_bodies is None
                else np.asarray(mobile_bodies, dtype=bool)
            ),
            rng_state=deepcopy(rng_state),
            rng_stream=int(rng_stream),
        )
        target = np.concatenate(geometries, axis=0)
        if not np.allclose(
            state.atomic_coordinates_bohr(),
            target,
            atol=2.0e-11,
            rtol=0.0,
        ):
            raise RuntimeError("rigid-body state did not reproduce its input geometry")
        return state

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.rigid_body_state.v1",
            "topology": self.topology.state_dict(),
            "centers_bohr": self.centers_bohr.tolist(),
            "quaternions": self.quaternions.tolist(),
            "linear_velocities_bohr_per_atomic_time": (
                self.linear_velocities_bohr_per_atomic_time.tolist()
            ),
            "angular_momenta_atomic": self.angular_momenta_atomic.tolist(),
            "mobile_bodies": self.mobile_bodies.tolist(),
            "energy_hartree": self.energy_hartree,
            "atomic_gradient_hartree_per_bohr": (
                None
                if self.atomic_gradient_hartree_per_bohr is None
                else self.atomic_gradient_hartree_per_bohr.tolist()
            ),
            "step": int(self.step),
            "time_atomic": float(self.time_atomic),
            "rng_state": deepcopy(self.rng_state),
            "rng_stream": int(self.rng_stream),
            "removed_degrees_of_freedom": int(self.removed_degrees_of_freedom),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> RigidBodyState:
        if state.get("schema") != "matrix.mifune.rigid_body_state.v1":
            raise ValueError("unsupported rigid-body dynamics state schema")
        restored = cls(
            topology=RigidBodyTopology.from_state_dict(dict(state["topology"])),
            centers_bohr=np.asarray(state["centers_bohr"], dtype=float),
            quaternions=np.asarray(state["quaternions"], dtype=float),
            linear_velocities_bohr_per_atomic_time=np.asarray(
                state["linear_velocities_bohr_per_atomic_time"],
                dtype=float,
            ),
            angular_momenta_atomic=np.asarray(
                state["angular_momenta_atomic"],
                dtype=float,
            ),
            mobile_bodies=np.asarray(state["mobile_bodies"], dtype=bool),
            energy_hartree=(
                None
                if state.get("energy_hartree") is None
                else float(state["energy_hartree"])
            ),
            atomic_gradient_hartree_per_bohr=(
                None
                if state.get("atomic_gradient_hartree_per_bohr") is None
                else np.asarray(
                    state["atomic_gradient_hartree_per_bohr"],
                    dtype=float,
                )
            ),
            step=int(state.get("step", 0)),
            time_atomic=float(state.get("time_atomic", 0.0)),
            rng_state=deepcopy(state.get("rng_state")),
            rng_stream=int(state.get("rng_stream", 0)),
            removed_degrees_of_freedom=int(
                state.get("removed_degrees_of_freedom", 0)
            ),
        )
        # A serialized canonical unit quaternion is already normalized.
        # Renormalizing it on every read changes a few last bits and prevents
        # exact stochastic continuation, although the physical pose is equal.
        raw = np.asarray(state['quaternions'], dtype=float)
        norms = np.linalg.norm(raw, axis=1)
        if np.all(np.abs(norms - 1.) <= 8*np.finfo(float).eps) and np.all(raw[:, 0] >= 0.):
            object.__setattr__(restored, 'quaternions', raw.copy())
        return restored


def _restart_json_value(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _restart_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_restart_json_value(item) for item in value]
    return value


def rigid_body_restart_payload(
    state: RigidBodyState,
    *,
    prefix: str = "",
) -> dict[str, object]:
    """Return a portable NPZ payload containing a complete rigid-body state.

    Quaternions are meaningful only together with the exact body-fixed
    topology that defined them.  The state JSON therefore owns the topology,
    rather than relying on a geometry-derived template at restart.  An
    independent atomic-coordinate snapshot closes the contract by detecting
    topology/quaternion corruption during loading.
    """

    if not isinstance(prefix, str):
        raise TypeError("rigid restart prefix must be a string")
    return {
        f"{prefix}state_json": json.dumps(
            _restart_json_value(state.state_dict()),
            sort_keys=True,
            separators=(",", ":"),
        ),
        f"{prefix}atomic_coordinates_bohr": state.atomic_coordinates_bohr(),
    }


def rigid_body_state_from_restart(
    archive: Mapping[str, object],
    *,
    prefix: str = "",
    coordinate_tolerance_bohr: float = 2.0e-11,
) -> RigidBodyState:
    """Restore and geometrically authenticate a portable rigid-body state."""

    state_key = f"{prefix}state_json"
    coordinates_key = f"{prefix}atomic_coordinates_bohr"
    if (
        not isinstance(prefix, str)
        or not np.isfinite(coordinate_tolerance_bohr)
        or coordinate_tolerance_bohr <= 0.0
    ):
        raise ValueError("rigid restart loading controls are invalid")
    if state_key not in archive or coordinates_key not in archive:
        raise ValueError(
            "rigid restart lacks its body-fixed topology or coordinate witness"
        )
    encoded = np.asarray(archive[state_key])
    if encoded.size != 1:
        raise ValueError("rigid restart state JSON must be scalar")
    state = RigidBodyState.from_state_dict(
        json.loads(str(encoded.reshape(-1)[0]))
    )
    expected = np.asarray(archive[coordinates_key], dtype=float)
    reconstructed = state.atomic_coordinates_bohr()
    if (
        expected.shape != reconstructed.shape
        or np.any(~np.isfinite(expected))
        or not np.allclose(
            reconstructed,
            expected,
            atol=float(coordinate_tolerance_bohr),
            rtol=0.0,
        )
    ):
        raise ValueError(
            "rigid restart topology and quaternions do not reproduce its "
            "atomic-coordinate witness"
        )
    return state


def validate_rigid_body_restart(
    state: RigidBodyState,
    evaluator: EnergyGradientEvaluator,
    *,
    energy_tolerance_hartree: float = 1.0e-9,
    gradient_tolerance_hartree_per_bohr: float = 1.0e-8,
) -> RigidBodyState:
    """Re-evaluate a restart and reject a changed physical Hamiltonian."""

    if (
        state.energy_hartree is None
        or state.atomic_gradient_hartree_per_bohr is None
    ):
        raise ValueError(
            "validated rigid restart requires stored energy and gradient"
        )
    if (
        not np.isfinite(energy_tolerance_hartree)
        or energy_tolerance_hartree <= 0.0
        or not np.isfinite(gradient_tolerance_hartree_per_bohr)
        or gradient_tolerance_hartree_per_bohr <= 0.0
    ):
        raise ValueError("rigid restart validation tolerances are invalid")
    evaluation = _rigid_evaluate(state, evaluator)
    energy_error = abs(evaluation.energy_hartree - state.energy_hartree)
    gradient_error = float(
        np.max(
            np.abs(
                evaluation.gradient_hartree_per_bohr
                - state.atomic_gradient_hartree_per_bohr
            )
        )
    )
    if (
        energy_error > energy_tolerance_hartree
        or gradient_error > gradient_tolerance_hartree_per_bohr
    ):
        raise ValueError(
            "rigid restart does not match the active Hamiltonian: "
            f"energy error {energy_error:.6e} hartree, gradient error "
            f"{gradient_error:.6e} hartree/bohr"
        )
    return replace(
        state,
        energy_hartree=evaluation.energy_hartree,
        atomic_gradient_hartree_per_bohr=(
            evaluation.gradient_hartree_per_bohr
        ),
    )


def _body_forces_and_torques(
    state: RigidBodyState,
    gradient: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if native_mifune_backend(state.topology.atom_count).accelerated:
        return rigid_forces_and_torques(
            state.quaternions,
            state.topology._flat_body_coordinates_bohr,
            state.topology._body_offsets,
            gradient,
        )
    body_sizes = tuple(
        len(body) for body in state.topology.body_coordinates_bohr
    )
    if len(set(body_sizes)) == 1:
        atom_count = body_sizes[0]
        atomic_force = -np.asarray(gradient, dtype=float).reshape(
            len(body_sizes),
            atom_count,
            3,
        )
        body_coordinates = np.stack(
            state.topology.body_coordinates_bohr,
            axis=0,
        )
        rotations = _quaternion_rotation_matrices(state.quaternions)
        relative = np.einsum(
            "bni,bji->bnj",
            body_coordinates,
            rotations,
        )
        return (
            np.sum(atomic_force, axis=1),
            np.sum(np.cross(relative, atomic_force), axis=1),
        )
    forces = np.zeros_like(state.centers_bohr)
    torques = np.zeros_like(state.centers_bohr)
    offset = 0
    for index, (quaternion, body) in enumerate(
        zip(
            state.quaternions,
            state.topology.body_coordinates_bohr,
            strict=True,
        )
    ):
        count = len(body)
        atomic_force = -gradient[offset : offset + count]
        relative = body @ quaternion_rotation_matrix(quaternion).T
        forces[index] = np.sum(atomic_force, axis=0)
        torques[index] = np.sum(np.cross(relative, atomic_force), axis=0)
        offset += count
    return forces, torques


def _quaternion_rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Vectorized quaternion-to-rotation conversion for uniform rigid bodies."""

    values = np.asarray(quaternions, dtype=float)
    norms = np.linalg.norm(values, axis=1)
    if (
        values.ndim != 2
        or values.shape[1] != 4
        or np.any(~np.isfinite(norms))
        or np.any(norms <= np.finfo(float).tiny)
    ):
        raise ValueError("rigid-body quaternions must be finite and nonzero")
    values = values / norms[:, None]
    w, x, y, z = values.T
    result = np.empty((len(values), 3, 3), dtype=float)
    result[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    result[:, 0, 1] = 2.0 * (x * y - z * w)
    result[:, 0, 2] = 2.0 * (x * z + y * w)
    result[:, 1, 0] = 2.0 * (x * y + z * w)
    result[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    result[:, 1, 2] = 2.0 * (y * z - x * w)
    result[:, 2, 0] = 2.0 * (x * z - y * w)
    result[:, 2, 1] = 2.0 * (y * z + x * w)
    result[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return result


def _inverse_inertia(inertia: np.ndarray) -> np.ndarray:
    values = np.asarray(inertia, dtype=float)
    return np.divide(
        1.0,
        values,
        out=np.zeros_like(values),
        where=values > max(1.,float(np.max(np.abs(values))))*1.0e-12,
    )


def _project_angular_momenta(
    state: RigidBodyState,
    momenta: np.ndarray,
    quaternions: np.ndarray | None = None,
) -> np.ndarray:
    projected = np.asarray(momenta, dtype=float).copy()
    orientations = state.quaternions if quaternions is None else quaternions
    if native_mifune_backend(state.topology.atom_count).accelerated:
        rotations = _quaternion_rotation_matrices(orientations)
        body = np.einsum('bji,bj->bi', rotations, projected)
        body[~state.topology.body_active_rotation_axes] = 0.0
        return np.einsum('bij,bj->bi', rotations, body)
    for index, (quaternion, active) in enumerate(
        zip(
            orientations,
            state.topology.body_active_rotation_axes,
            strict=True,
        )
    ):
        rotation = quaternion_rotation_matrix(quaternion)
        body = rotation.T @ projected[index]
        body[~active] = 0.0
        projected[index] = rotation @ body
    return projected


def _advance_orientation(
    quaternion: np.ndarray,
    angular_momentum_space: np.ndarray,
    inertia_body: np.ndarray,
    time_step: float,
    *,
    tolerance: float = 1.0e-13,
    maximum_iterations: int = 20,
) -> np.ndarray:
    """Second-order implicit-midpoint Lie-group drift for a free asymmetric top."""

    initial = quaternion_normalize(quaternion)
    updated = initial.copy()
    for _iteration in range(maximum_iterations):
        aligned = updated if np.dot(initial, updated) >= 0.0 else -updated
        midpoint = quaternion_normalize(initial + aligned)
        rotation = quaternion_rotation_matrix(midpoint)
        momentum_body = rotation.T @ angular_momentum_space
        omega_space = rotation @ (momentum_body * _inverse_inertia(inertia_body))
        candidate = quaternion_normalize(
            quaternion_multiply(
                quaternion_from_rotation_vector(omega_space * time_step),
                initial,
            )
        )
        if np.linalg.norm(candidate - updated) <= tolerance:
            return candidate
        updated = candidate
    raise RuntimeError("implicit quaternion midpoint failed to converge")


def _rigid_evaluate(
    state: RigidBodyState,
    evaluator: EnergyGradientEvaluator,
) -> AnalyticEvaluation:
    return _evaluate(evaluator, state.atomic_coordinates_bohr())


def _rigid_kinetic_components(state: RigidBodyState) -> tuple[float, float]:
    translational = 0.5 * np.sum(
        state.topology.body_masses_electron[:, None]
        * state.linear_velocities_bohr_per_atomic_time**2
    )
    if native_mifune_backend(state.topology.atom_count).accelerated:
        rotation = _quaternion_rotation_matrices(state.quaternions)
        body = np.einsum('bji,bj->bi', rotation, state.angular_momenta_atomic)
        inertia = state.topology.body_inertia_electron_bohr2
        threshold = np.maximum(1., np.max(np.abs(inertia), axis=1))[:, None] * 1.e-12
        inverse = np.divide(1., inertia, out=np.zeros_like(inertia), where=inertia > threshold)
        return float(translational), float(.5 * np.sum(body**2 * inverse))
    rotational = 0.0
    for quaternion, momentum, inertia in zip(
        state.quaternions,
        state.angular_momenta_atomic,
        state.topology.body_inertia_electron_bohr2,
        strict=True,
    ):
        body_momentum = quaternion_rotation_matrix(quaternion).T @ momentum
        rotational += 0.5 * np.sum(
            body_momentum**2 * _inverse_inertia(inertia)
        )
    return float(translational), float(rotational)


def _rigid_diagnostics(state: RigidBodyState) -> DynamicsDiagnostics:
    assert state.energy_hartree is not None
    translational, rotational = _rigid_kinetic_components(state)
    kinetic = translational + rotational
    degrees = (
        sum(
            3 + int(np.count_nonzero(active))
            for active, mobile in zip(
                state.topology.body_active_rotation_axes,
                state.mobile_bodies,
                strict=True,
            )
            if mobile
        )
        - int(state.removed_degrees_of_freedom)
    )
    temperature = (
        0.0
        if degrees == 0
        else 2.0 * kinetic / (degrees * KB_HARTREE_PER_KELVIN)
    )
    return DynamicsDiagnostics(
        step=state.step,
        time_atomic=state.time_atomic,
        potential_energy_hartree=state.energy_hartree,
        kinetic_energy_hartree=kinetic,
        total_energy_hartree=state.energy_hartree + kinetic,
        instantaneous_temperature_kelvin=temperature,
        maximum_constraint_error_bohr=0.0,
        degrees_of_freedom=max(degrees, 0),
        translational_kinetic_energy_hartree=translational,
        rotational_kinetic_energy_hartree=rotational,
    )


@dataclass
class RigidBodyEllipsoidalReflectingBoundary:
    """Event-driven specular wall for finite-domain rigid-body dynamics.

    A smooth potential should keep ordinary trajectories away from the wall.
    This guard resolves the rare drift step that would otherwise cross the
    strict CPCM surface, applies a frictionless elastic contact impulse, and
    completes the remaining drift inside a slightly contracted ellipsoid.
    """

    center_bohr: np.ndarray
    semiaxes_bohr: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    safety_clearance_bohr: float = 1.0e-6
    restitution: float = 1.0
    maximum_collisions_per_drift: int = 8
    collision_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        center = np.asarray(self.center_bohr, dtype=float).reshape(3)
        axes = np.asarray(self.semiaxes_bohr, dtype=float).reshape(3)
        rotation = np.asarray(self.rotation, dtype=float).reshape(3, 3)
        clearance = float(self.safety_clearance_bohr)
        restitution = float(self.restitution)
        if (
            np.any(~np.isfinite(center))
            or np.any(~np.isfinite(axes))
            or np.any(axes <= clearance)
            or np.any(~np.isfinite(rotation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2.0e-12)
            or np.linalg.det(rotation) <= 0.0
            or not np.isfinite(clearance)
            or clearance <= 0.0
            or not np.isfinite(restitution)
            or not 0.0 <= restitution <= 1.0
            or int(self.maximum_collisions_per_drift) < 1
        ):
            raise ValueError("rigid reflecting ellipsoid parameters are invalid")
        self.center_bohr = center.copy()
        self.semiaxes_bohr = axes.copy()
        self.rotation = rotation.copy()
        self.safety_clearance_bohr = clearance
        self.restitution = restitution
        self.maximum_collisions_per_drift = int(self.maximum_collisions_per_drift)

    @property
    def guarded_semiaxes_bohr(self) -> np.ndarray:
        return self.semiaxes_bohr - self.safety_clearance_bohr

    def _atomic_coordinates(
        self,
        center: np.ndarray,
        quaternion: np.ndarray,
        body_coordinates: np.ndarray,
    ) -> np.ndarray:
        return center + body_coordinates @ quaternion_rotation_matrix(quaternion).T

    def _scaled_radii(self, coordinates: np.ndarray) -> np.ndarray:
        local = (coordinates - self.center_bohr) @ self.rotation
        return np.linalg.norm(local / self.guarded_semiaxes_bohr, axis=1)

    def _pose_at(
        self,
        center: np.ndarray,
        quaternion: np.ndarray,
        velocity: np.ndarray,
        angular_momentum: np.ndarray,
        inertia: np.ndarray,
        duration: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if native_mifune_backend(len(inertia)).accelerated and native_rigid_orientation_available():
            orientation = rigid_advance_orientations(
                quaternion[None, :], angular_momentum[None, :], inertia[None, :],
                np.ones(1, dtype=bool), duration,
            )[0]
            return center + duration * velocity, orientation
        return (
            center + duration * velocity,
            _advance_orientation(
                quaternion,
                angular_momentum,
                inertia,
                duration,
            ),
        )

    def drift(
        self,
        topology: RigidBodyTopology,
        centers_bohr: np.ndarray,
        quaternions: np.ndarray,
        velocities_bohr_per_atomic_time: np.ndarray,
        angular_momenta_atomic: np.ndarray,
        mobile_bodies: np.ndarray,
        duration_atomic: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance free rigid drift with elastic wall events."""

        centers = np.asarray(centers_bohr, dtype=float).copy()
        orientations = np.asarray(quaternions, dtype=float).copy()
        velocities = np.asarray(velocities_bohr_per_atomic_time, dtype=float).copy()
        momenta = np.asarray(angular_momenta_atomic, dtype=float).copy()
        duration = float(duration_atomic)
        pending = np.asarray(mobile_bodies, dtype=bool).copy()
        if (native_mifune_backend(topology.atom_count).accelerated
                and native_rigid_orientation_available()):
            # Only collision-free bodies use the batched version of the same
            # midpoint drift. Every wall event retains the scalar event solver.
            candidate_orientations = rigid_advance_orientations(
                orientations, momenta, topology.body_inertia_electron_bohr2,
                pending, duration,
            )
            candidate_centers = centers.copy()
            candidate_centers[pending] += duration * velocities[pending]
            start_xyz = rigid_atomic_coordinates(
                centers, orientations, topology._flat_body_coordinates_bohr,
                topology._body_offsets,
            )
            end_xyz = rigid_atomic_coordinates(
                candidate_centers, candidate_orientations,
                topology._flat_body_coordinates_bohr, topology._body_offsets,
            )
            starts = np.maximum.reduceat(
                self._scaled_radii(start_xyz), topology._body_offsets[:-1],
            )
            ends = np.maximum.reduceat(
                self._scaled_radii(end_xyz), topology._body_offsets[:-1],
            )
            # Near-wall rounding is deliberately handled by the reference.
            accepted = pending & (starts < 1.0 - 1.0e-12) & (ends < 1.0 - 1.0e-12)
            centers[accepted] = candidate_centers[accepted]
            orientations[accepted] = candidate_orientations[accepted]
            pending[accepted] = False
        for index in np.flatnonzero(pending):
            body = topology.body_coordinates_bohr[index]
            inertia = topology.body_inertia_electron_bohr2[index]
            mass = float(topology.body_masses_electron[index])
            center = centers[index]
            orientation = orientations[index]
            velocity = velocities[index]
            momentum = momenta[index]
            if np.max(
                self._scaled_radii(
                    self._atomic_coordinates(center, orientation, body)
                )
            ) >= 1.0:
                raise ValueError("rigid body starts outside the reflecting boundary")
            remaining = duration
            for _collision in range(self.maximum_collisions_per_drift + 1):
                candidate_center, candidate_orientation = self._pose_at(
                    center,
                    orientation,
                    velocity,
                    momentum,
                    inertia,
                    remaining,
                )
                candidate_coordinates = self._atomic_coordinates(
                    candidate_center,
                    candidate_orientation,
                    body,
                )
                if np.max(self._scaled_radii(candidate_coordinates)) < 1.0:
                    center = candidate_center
                    orientation = candidate_orientation
                    remaining = 0.0
                    break
                if _collision >= self.maximum_collisions_per_drift:
                    raise RuntimeError("too many rigid-body wall collisions in one drift")
                lower = 0.0
                upper = remaining
                for _iteration in range(60):
                    middle = 0.5 * (lower + upper)
                    middle_center, middle_orientation = self._pose_at(
                        center,
                        orientation,
                        velocity,
                        momentum,
                        inertia,
                        middle,
                    )
                    middle_coordinates = self._atomic_coordinates(
                        middle_center,
                        middle_orientation,
                        body,
                    )
                    if np.max(self._scaled_radii(middle_coordinates)) < 1.0:
                        lower = middle
                    else:
                        upper = middle
                impact_center, impact_orientation = self._pose_at(
                    center,
                    orientation,
                    velocity,
                    momentum,
                    inertia,
                    upper,
                )
                impact_coordinates = self._atomic_coordinates(
                    impact_center,
                    impact_orientation,
                    body,
                )
                radii = self._scaled_radii(impact_coordinates)
                contact = int(np.argmax(radii))
                contact_point = impact_coordinates[contact]
                local = (contact_point - self.center_bohr) @ self.rotation
                normal = (
                    local / self.guarded_semiaxes_bohr**2
                ) @ self.rotation.T
                normal /= np.linalg.norm(normal)
                relative = contact_point - impact_center
                body_rotation = quaternion_rotation_matrix(impact_orientation)
                inverse_inertia_space = (
                    body_rotation
                    @ np.diag(_inverse_inertia(inertia))
                    @ body_rotation.T
                )
                omega = inverse_inertia_space @ momentum
                contact_velocity = velocity + np.cross(omega, relative)
                outward_speed = float(np.dot(contact_velocity, normal))
                if outward_speed <= 0.0:
                    raise RuntimeError(
                        "wall crossing has no outward rigid-body contact velocity"
                    )
                rotational_response = np.cross(
                    inverse_inertia_space @ np.cross(relative, normal),
                    relative,
                )
                denominator = 1.0 / mass + float(
                    np.dot(normal, rotational_response)
                )
                impulse = (
                    -(1.0 + self.restitution) * outward_speed / denominator
                ) * normal
                velocity = velocity + impulse / mass
                momentum = momentum + np.cross(relative, impulse)
                # Resume from the last strictly interior pose. The guard
                # clearance makes the subsequent CPCM evaluation fail closed
                # without relying on floating-point equality at rho=1.
                center, orientation = self._pose_at(
                    center,
                    orientation,
                    velocities[index],
                    momenta[index],
                    inertia,
                    lower,
                )
                remaining -= upper
                self.collision_count += 1
            if remaining > np.finfo(float).eps * max(1.0, duration):
                raise RuntimeError("rigid reflecting drift did not consume its time step")
            centers[index] = center
            orientations[index] = orientation
            velocities[index] = velocity
            momenta[index] = momentum
        return centers, orientations, velocities, momenta


@dataclass(frozen=True)
class RigidBodyVelocityVerlet:
    """Lie-group velocity Verlet for nonlinear rigid bodies."""

    time_step_atomic: float
    reflecting_boundary: RigidBodyEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_step_atomic) or self.time_step_atomic <= 0.0:
            raise ValueError("rigid-body time step must be finite and positive")

    @classmethod
    def from_femtoseconds(
        cls,
        time_step_femtosecond: float,
    ) -> RigidBodyVelocityVerlet:
        return cls(float(time_step_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME)

    def step(
        self,
        state: RigidBodyState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[RigidBodyState, DynamicsDiagnostics]:
        evaluation = (
            _rigid_evaluate(state, evaluator)
            if state.atomic_gradient_hartree_per_bohr is None
            else AnalyticEvaluation(
                float(state.energy_hartree),
                state.atomic_gradient_hartree_per_bohr,
            )
        )
        force, torque = _body_forces_and_torques(
            state,
            evaluation.gradient_hartree_per_bohr,
        )
        mobile = state.mobile_bodies
        velocities = state.linear_velocities_bohr_per_atomic_time.copy()
        momenta = state.angular_momenta_atomic.copy()
        velocities[mobile] += (
            0.5
            * self.time_step_atomic
            * force[mobile]
            / state.topology.body_masses_electron[mobile, None]
        )
        momenta[mobile] += 0.5 * self.time_step_atomic * torque[mobile]
        momenta = _project_angular_momenta(state, momenta)
        if self.reflecting_boundary is None:
            centers = state.centers_bohr.copy()
            centers[mobile] += self.time_step_atomic * velocities[mobile]
            quaternions = state.quaternions.copy()
            for index in np.flatnonzero(mobile):
                quaternions[index] = _advance_orientation(
                    quaternions[index],
                    momenta[index],
                    state.topology.body_inertia_electron_bohr2[index],
                    self.time_step_atomic,
                )
        else:
            centers, quaternions, velocities, momenta = (
                self.reflecting_boundary.drift(
                    state.topology,
                    state.centers_bohr,
                    state.quaternions,
                    velocities,
                    momenta,
                    mobile,
                    self.time_step_atomic,
                )
            )
        momenta = _project_angular_momenta(state, momenta, quaternions)
        trial = replace(
            state,
            centers_bohr=centers,
            quaternions=quaternions,
            linear_velocities_bohr_per_atomic_time=velocities,
            angular_momenta_atomic=momenta,
            atomic_gradient_hartree_per_bohr=None,
        )
        new_evaluation = _rigid_evaluate(trial, evaluator)
        new_force, new_torque = _body_forces_and_torques(
            trial,
            new_evaluation.gradient_hartree_per_bohr,
        )
        velocities[mobile] += (
            0.5
            * self.time_step_atomic
            * new_force[mobile]
            / state.topology.body_masses_electron[mobile, None]
        )
        momenta[mobile] += 0.5 * self.time_step_atomic * new_torque[mobile]
        momenta = _project_angular_momenta(trial, momenta)
        updated = replace(
            trial,
            linear_velocities_bohr_per_atomic_time=velocities,
            angular_momenta_atomic=momenta,
            energy_hartree=new_evaluation.energy_hartree,
            atomic_gradient_hartree_per_bohr=(
                new_evaluation.gradient_hartree_per_bohr
            ),
            step=state.step + 1,
            time_atomic=state.time_atomic + self.time_step_atomic,
        )
        return updated, _rigid_diagnostics(updated)


@dataclass(frozen=True)
class RigidBodyBAOABLangevin:
    """BAOAB with exact translational and body-frame rotational OU baths."""

    time_step_atomic: float
    temperature_kelvin: float
    translational_friction_per_atomic_time: float
    rotational_friction_per_atomic_time: float
    initial_seed: int = 0
    reflecting_boundary: RigidBodyEllipsoidalReflectingBoundary | None = None

    def __post_init__(self) -> None:
        values = (
            self.time_step_atomic,
            self.temperature_kelvin,
            self.translational_friction_per_atomic_time,
            self.rotational_friction_per_atomic_time,
        )
        if (
            any(not np.isfinite(value) for value in values)
            or self.time_step_atomic <= 0.0
            or self.temperature_kelvin < 0.0
            or self.translational_friction_per_atomic_time < 0.0
            or self.rotational_friction_per_atomic_time < 0.0
        ):
            raise ValueError("rigid BAOAB time step, temperature or frictions are invalid")

    @classmethod
    def from_femtoseconds(
        cls,
        time_step_femtosecond: float,
        temperature_kelvin: float,
        translational_friction_per_femtosecond: float,
        rotational_friction_per_femtosecond: float,
        **kwargs: object,
    ) -> RigidBodyBAOABLangevin:
        return cls(
            float(time_step_femtosecond) * FEMTOSECOND_TO_ATOMIC_TIME,
            float(temperature_kelvin),
            float(translational_friction_per_femtosecond)
            / FEMTOSECOND_TO_ATOMIC_TIME,
            float(rotational_friction_per_femtosecond)
            / FEMTOSECOND_TO_ATOMIC_TIME,
            **kwargs,
        )

    def step(
        self,
        state: RigidBodyState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[RigidBodyState, DynamicsDiagnostics]:
        evaluation = (
            _rigid_evaluate(state, evaluator)
            if state.atomic_gradient_hartree_per_bohr is None
            else AnalyticEvaluation(
                float(state.energy_hartree),
                state.atomic_gradient_hartree_per_bohr,
            )
        )
        force, torque = _body_forces_and_torques(
            state,
            evaluation.gradient_hartree_per_bohr,
        )
        mobile = state.mobile_bodies
        velocities = state.linear_velocities_bohr_per_atomic_time.copy()
        momenta = state.angular_momenta_atomic.copy()
        centers = state.centers_bohr.copy()
        quaternions = state.quaternions.copy()
        half_step = 0.5 * self.time_step_atomic

        velocities[mobile] += (
            half_step
            * force[mobile]
            / state.topology.body_masses_electron[mobile, None]
        )
        momenta[mobile] += half_step * torque[mobile]
        momenta = _project_angular_momenta(state, momenta, quaternions)
        if self.reflecting_boundary is None:
            centers[mobile] += half_step * velocities[mobile]
            for index in np.flatnonzero(mobile):
                quaternions[index] = _advance_orientation(
                    quaternions[index],
                    momenta[index],
                    state.topology.body_inertia_electron_bohr2[index],
                    half_step,
                )
        else:
            centers, quaternions, velocities, momenta = (
                self.reflecting_boundary.drift(
                    state.topology,
                    centers,
                    quaternions,
                    velocities,
                    momenta,
                    mobile,
                    half_step,
                )
            )

        rng = np.random.default_rng(
            np.random.SeedSequence([int(self.initial_seed), int(state.rng_stream)])
        )
        if state.rng_state is not None:
            rng.bit_generator.state = deepcopy(state.rng_state)
        translation_damping = np.exp(
            -self.translational_friction_per_atomic_time * self.time_step_atomic
        )
        rotation_damping = np.exp(
            -self.rotational_friction_per_atomic_time * self.time_step_atomic
        )
        indices = np.flatnonzero(mobile)
        if native_mifune_backend(state.topology.atom_count).accelerated:
            # One batched draw preserves the interleaved translation/rotation
            # Gaussian stream of the scalar loop, including frozen bodies.
            noise = rng.normal(size=(len(indices), 2, 3))
            velocities[indices] = (
                translation_damping * velocities[indices]
                + np.sqrt(KB_HARTREE_PER_KELVIN * self.temperature_kelvin
                          * (1. - translation_damping**2)
                          / state.topology.body_masses_electron[indices, None]) * noise[:, 0]
            )
            rotation = _quaternion_rotation_matrices(quaternions[indices])
            body = np.einsum('bji,bj->bi', rotation, momenta[indices])
            body = (rotation_damping * body
                    + np.sqrt(state.topology.body_inertia_electron_bohr2[indices]
                              * KB_HARTREE_PER_KELVIN * self.temperature_kelvin
                              * (1. - rotation_damping**2)) * noise[:, 1])
            momenta[indices] = np.einsum('bij,bj->bi', rotation, body)
            indices = ()
        for index in indices:
            mass = state.topology.body_masses_electron[index]
            velocities[index] = (
                translation_damping * velocities[index]
                + np.sqrt(
                    KB_HARTREE_PER_KELVIN
                    * self.temperature_kelvin
                    * (1.0 - translation_damping**2)
                    / mass
                )
                * rng.normal(size=3)
            )
            rotation = quaternion_rotation_matrix(quaternions[index])
            body_momentum = rotation.T @ momenta[index]
            body_momentum = (
                rotation_damping * body_momentum
                + np.sqrt(
                    state.topology.body_inertia_electron_bohr2[index]
                    * KB_HARTREE_PER_KELVIN
                    * self.temperature_kelvin
                    * (1.0 - rotation_damping**2)
                )
                * rng.normal(size=3)
            )
            momenta[index] = rotation @ body_momentum
        momenta = _project_angular_momenta(state, momenta, quaternions)

        if self.reflecting_boundary is None:
            centers[mobile] += half_step * velocities[mobile]
            for index in np.flatnonzero(mobile):
                quaternions[index] = _advance_orientation(
                    quaternions[index],
                    momenta[index],
                    state.topology.body_inertia_electron_bohr2[index],
                    half_step,
                )
        else:
            centers, quaternions, velocities, momenta = (
                self.reflecting_boundary.drift(
                    state.topology,
                    centers,
                    quaternions,
                    velocities,
                    momenta,
                    mobile,
                    half_step,
                )
            )
        trial = replace(
            state,
            centers_bohr=centers,
            quaternions=quaternions,
            linear_velocities_bohr_per_atomic_time=velocities,
            angular_momenta_atomic=momenta,
            atomic_gradient_hartree_per_bohr=None,
        )
        new_evaluation = _rigid_evaluate(trial, evaluator)
        new_force, new_torque = _body_forces_and_torques(
            trial,
            new_evaluation.gradient_hartree_per_bohr,
        )
        velocities[mobile] += (
            half_step
            * new_force[mobile]
            / state.topology.body_masses_electron[mobile, None]
        )
        momenta[mobile] += half_step * new_torque[mobile]
        momenta = _project_angular_momenta(trial, momenta)
        updated = replace(
            trial,
            linear_velocities_bohr_per_atomic_time=velocities,
            angular_momenta_atomic=momenta,
            energy_hartree=new_evaluation.energy_hartree,
            atomic_gradient_hartree_per_bohr=(
                new_evaluation.gradient_hartree_per_bohr
            ),
            step=state.step + 1,
            time_atomic=state.time_atomic + self.time_step_atomic,
            rng_state=deepcopy(rng.bit_generator.state),
        )
        return updated, _rigid_diagnostics(updated)


@dataclass
class RigidBodyCollisionGuard:
    """Reject numerical core penetration and retry a rigid step at finer resolution.

    The wrapped propagator remains responsible for the physical interaction.  This
    guard only detects an integration failure, restores the pre-step state (including
    the reflecting-wall counter), and recursively replaces the failed interval by two
    half steps.  Consequently, rejected configurations never enter a trajectory.
    """

    propagator: RigidBodyVelocityVerlet | RigidBodyBAOABLangevin
    minimum_interbody_distance_bohr: float = 0.0
    maximum_temperature_kelvin: float = float("inf")
    maximum_total_energy_increase_hartree: float = float("inf")
    maximum_subdivisions: int = 4
    rejected_trial_count: int = 0
    rescued_step_count: int = 0
    deepest_subdivision: int = 0
    maximum_energy_error_rate_hartree_per_atomic_time: float = float("inf")
    energy_roundoff_allowance_hartree: float = 0.0
    _body_ids: np.ndarray | None = field(default=None, init=False, repr=False)
    _topology_identity: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        values = (
            self.minimum_interbody_distance_bohr,
            self.maximum_temperature_kelvin,
            self.maximum_total_energy_increase_hartree,
            self.maximum_energy_error_rate_hartree_per_atomic_time,
            self.energy_roundoff_allowance_hartree,
        )
        if (
            any(np.isnan(value) for value in values)
            or self.minimum_interbody_distance_bohr < 0.0
            or self.maximum_temperature_kelvin <= 0.0
            or self.maximum_total_energy_increase_hartree <= 0.0
            or self.maximum_energy_error_rate_hartree_per_atomic_time <= 0.0
            or not np.isfinite(self.energy_roundoff_allowance_hartree)
            or self.energy_roundoff_allowance_hartree < 0.0
            or int(self.maximum_subdivisions) < 0
        ):
            raise ValueError("rigid collision-guard thresholds are invalid")
        if (np.isfinite(self.maximum_energy_error_rate_hartree_per_atomic_time)
                and isinstance(self.propagator, RigidBodyBAOABLangevin)):
            raise ValueError("an NVE energy-error budget cannot constrain a stochastic bath")

    @property
    def reflecting_boundary(self) -> RigidBodyEllipsoidalReflectingBoundary | None:
        return self.propagator.reflecting_boundary

    def _minimum_interbody_distance(self, state: RigidBodyState) -> float:
        if self.minimum_interbody_distance_bohr <= 0.0:
            return float("inf")
        coordinates = state.atomic_coordinates_bohr()
        topology_identity = id(state.topology)
        if self._body_ids is None or self._topology_identity != topology_identity:
            counts = np.diff(state.topology._body_offsets)
            self._body_ids = np.repeat(np.arange(len(counts), dtype=np.intp), counts)
            self._topology_identity = topology_identity
        delta = coordinates[:, None, :] - coordinates[None, :, :]
        squared = np.einsum("...i,...i->...", delta, delta)
        squared[self._body_ids[:, None] == self._body_ids[None, :]] = np.inf
        minimum_squared = float(np.min(squared))
        return float(np.sqrt(minimum_squared))

    def _failure_reason(
        self,
        previous: RigidBodyState,
        trial: RigidBodyState,
        diagnostics: DynamicsDiagnostics,
    ) -> str | None:
        scalar_values = np.asarray(
            (
                diagnostics.potential_energy_hartree,
                diagnostics.kinetic_energy_hartree,
                diagnostics.total_energy_hartree,
                diagnostics.instantaneous_temperature_kelvin,
            ),
            dtype=float,
        )
        if np.any(~np.isfinite(scalar_values)):
            return "non-finite energy or temperature"
        if diagnostics.instantaneous_temperature_kelvin > self.maximum_temperature_kelvin:
            return "kinetic-energy spike"
        if previous.energy_hartree is not None:
            previous_total = _rigid_diagnostics(previous).total_energy_hartree
            if (
                diagnostics.total_energy_hartree - previous_total
                > self.maximum_total_energy_increase_hartree
            ):
                return "total-energy spike"
            rate = self.maximum_energy_error_rate_hartree_per_atomic_time
            if np.isfinite(rate):
                elapsed = trial.time_atomic - previous.time_atomic
                if elapsed <= 0.0:
                    raise ValueError("NVE error control requires a positive elapsed time")
                roundoff = max(
                    self.energy_roundoff_allowance_hartree,
                    64 * np.finfo(float).eps * max(
                        1.0, abs(previous_total), abs(diagnostics.total_energy_hartree)
                    ),
                )
                if abs(diagnostics.total_energy_hartree - previous_total) > rate * elapsed + roundoff:
                    return "NVE local energy error"
        if (
            self._minimum_interbody_distance(trial)
            < self.minimum_interbody_distance_bohr
        ):
            return "interbody core penetration"
        return None

    def _advance(
        self,
        state: RigidBodyState,
        evaluator: EnergyGradientEvaluator,
        propagator: RigidBodyVelocityVerlet | RigidBodyBAOABLangevin,
        depth: int,
    ) -> tuple[RigidBodyState, DynamicsDiagnostics]:
        wall = propagator.reflecting_boundary
        wall_collisions = None if wall is None else int(wall.collision_count)
        trial, diagnostics = propagator.step(state, evaluator)
        reason = self._failure_reason(state, trial, diagnostics)
        if reason is None:
            return trial, diagnostics
        if wall is not None and wall_collisions is not None:
            wall.collision_count = wall_collisions
        self.rejected_trial_count += 1
        if depth >= int(self.maximum_subdivisions):
            raise RuntimeError(
                f"rigid collision guard exhausted {self.maximum_subdivisions} "
                f"subdivisions after {reason}"
            )
        self.deepest_subdivision = max(self.deepest_subdivision, depth + 1)
        half = replace(
            propagator,
            time_step_atomic=0.5 * propagator.time_step_atomic,
        )
        midpoint, _ = self._advance(state, evaluator, half, depth + 1)
        return self._advance(midpoint, evaluator, half, depth + 1)

    def step(
        self,
        state: RigidBodyState,
        evaluator: EnergyGradientEvaluator,
    ) -> tuple[RigidBodyState, DynamicsDiagnostics]:
        rejected_before = self.rejected_trial_count
        updated, _ = self._advance(state, evaluator, self.propagator, 0)
        if self.rejected_trial_count > rejected_before:
            self.rescued_step_count += 1
        updated = replace(
            updated,
            step=state.step + 1,
            time_atomic=state.time_atomic + self.propagator.time_step_atomic,
        )
        return updated, _rigid_diagnostics(updated)
