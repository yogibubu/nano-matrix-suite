"""Topology-free adaptive solvent shells for mixed-resolution dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .native_kernels import minimum_site_distance, native_mifune_backend


FLEXIBLE = np.int8(0)
BUFFER = np.int8(1)
RIGID = np.int8(2)


@dataclass(frozen=True)
class ResolutionShellAssignment:
    """Weights of arbitrary radial resolution levels for every molecule."""

    labels: tuple[str, ...]
    distance_bohr: np.ndarray
    weights: np.ndarray
    dominant_level: np.ndarray

    def __post_init__(self) -> None:
        labels = tuple(str(value) for value in self.labels)
        distance = np.asarray(self.distance_bohr, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        dominant = np.asarray(self.dominant_level, dtype=np.int64)
        if (
            len(labels) < 1
            or len(set(labels)) != len(labels)
            or any(not value for value in labels)
            or distance.ndim != 1
            or weights.shape != (len(distance), len(labels))
            or dominant.shape != distance.shape
            or np.any(~np.isfinite(distance))
            or np.any(distance < 0.0)
            or np.any(~np.isfinite(weights))
            or np.any(weights < -1.0e-14)
            or not np.allclose(np.sum(weights, axis=1), 1.0, atol=2.0e-14)
            or np.any((dominant < 0) | (dominant >= len(labels)))
        ):
            raise ValueError("invalid multi-resolution shell assignment")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "distance_bohr", distance.copy())
        object.__setattr__(self, "weights", np.maximum(weights, 0.0))
        object.__setattr__(self, "dominant_level", dominant.copy())

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.resolution_shell_assignment.v1",
            "labels": list(self.labels),
            "distance_bohr": self.distance_bohr.tolist(),
            "weights": self.weights.tolist(),
            "dominant_level": self.dominant_level.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> ResolutionShellAssignment:
        if state.get("schema") != "matrix.mifune.resolution_shell_assignment.v1":
            raise ValueError("unsupported resolution-shell assignment")
        return cls(
            labels=tuple(str(value) for value in state["labels"]),
            distance_bohr=np.asarray(state["distance_bohr"], dtype=float),
            weights=np.asarray(state["weights"], dtype=float),
            dominant_level=np.asarray(state["dominant_level"], dtype=np.int64),
        )


@dataclass(frozen=True)
class RadialResolutionShellField:
    """Resolution weights and their first two radial derivatives."""

    assignment: ResolutionShellAssignment
    first_derivative_per_bohr: np.ndarray
    second_derivative_per_bohr2: np.ndarray
    radial_unit_vectors: np.ndarray

    def __post_init__(self) -> None:
        first = np.asarray(self.first_derivative_per_bohr, dtype=float)
        second = np.asarray(self.second_derivative_per_bohr2, dtype=float)
        unit = np.asarray(self.radial_unit_vectors, dtype=float)
        expected = self.assignment.weights.shape
        if (
            first.shape != expected
            or second.shape != expected
            or unit.shape != (expected[0], 3)
            or np.any(~np.isfinite(first))
            or np.any(~np.isfinite(second))
            or np.any(~np.isfinite(unit))
            or not np.allclose(np.sum(first, axis=1), 0.0, atol=2.0e-13)
            or not np.allclose(np.sum(second, axis=1), 0.0, atol=2.0e-12)
        ):
            raise ValueError("invalid radial resolution-shell derivatives")
        nonzero = self.assignment.distance_bohr > 0.0
        if np.any(
            np.abs(np.linalg.norm(unit[nonzero], axis=1) - 1.0) > 2.0e-13
        ) or np.any(unit[~nonzero] != 0.0):
            raise ValueError("radial shell unit vectors are inconsistent")
        object.__setattr__(self, "first_derivative_per_bohr", first.copy())
        object.__setattr__(self, "second_derivative_per_bohr2", second.copy())
        object.__setattr__(self, "radial_unit_vectors", unit.copy())


@dataclass(frozen=True)
class ConservativeResolutionBlendResult:
    """Energy and center forces for a coordinate-dependent level blend."""

    energy_hartree: float
    solvent_center_gradient_hartree_per_bohr: np.ndarray
    solute_center_gradient_hartree_per_bohr: np.ndarray
    interpolation_gradient_hartree_per_bohr: np.ndarray


@dataclass(frozen=True)
class MultiResolutionShells:
    """Arbitrary concentric resolution levels joined by analytic C2 buffers.

    ``boundaries_bohr[i]`` separates ``labels[i]`` and ``labels[i + 1]``.
    ``buffer_widths_bohr[i]`` is the full transition width around that
    boundary.  Buffers may not overlap, so every set of weights is nonnegative
    and sums exactly to one.
    """

    labels: tuple[str, ...]
    boundaries_bohr: tuple[float, ...]
    buffer_widths_bohr: tuple[float, ...]

    def __post_init__(self) -> None:
        labels = tuple(str(value) for value in self.labels)
        boundaries = np.asarray(self.boundaries_bohr, dtype=float)
        widths = np.asarray(self.buffer_widths_bohr, dtype=float)
        if (
            len(labels) < 1
            or len(set(labels)) != len(labels)
            or any(not value for value in labels)
            or boundaries.shape != (len(labels) - 1,)
            or widths.shape != boundaries.shape
            or np.any(~np.isfinite(boundaries))
            or np.any(~np.isfinite(widths))
            or np.any(boundaries <= 0.0)
            or np.any(widths <= 0.0)
            or np.any(np.diff(boundaries) <= 0.0)
        ):
            raise ValueError("multi-resolution shell specification is invalid")
        if len(boundaries) > 1 and np.any(
            boundaries[1:] - 0.5 * widths[1:]
            <= boundaries[:-1] + 0.5 * widths[:-1]
        ):
            raise ValueError("multi-resolution shell buffers may not overlap")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(
            self, "boundaries_bohr", tuple(float(value) for value in boundaries)
        )
        object.__setattr__(
            self, "buffer_widths_bohr", tuple(float(value) for value in widths)
        )

    def _evaluate_distances(
        self,
        distance_bohr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        distance = np.asarray(distance_bohr, dtype=float)
        if (
            distance.ndim != 1
            or np.any(~np.isfinite(distance))
            or np.any(distance < 0.0)
        ):
            raise ValueError("shell distances must be finite and nonnegative")
        if len(self.labels) == 1:
            weights = np.ones((len(distance), 1))
            first = np.zeros_like(weights)
            second = np.zeros_like(weights)
        else:
            boundaries = np.asarray(self.boundaries_bohr)
            widths = np.asarray(self.buffer_widths_bohr)
            reduced = np.clip(
                (
                    distance[:, None]
                    - (boundaries - 0.5 * widths)[None, :]
                )
                / widths[None, :],
                0.0,
                1.0,
            )
            switches = 10.0 * reduced**3 - 15.0 * reduced**4 + 6.0 * reduced**5
            active = (reduced > 0.0) & (reduced < 1.0)
            switch_first = np.where(
                active,
                30.0 * reduced**2 * (1.0 - reduced) ** 2 / widths[None, :],
                0.0,
            )
            switch_second = np.where(
                active,
                (
                    60.0 * reduced
                    - 180.0 * reduced**2
                    + 120.0 * reduced**3
                )
                / widths[None, :] ** 2,
                0.0,
            )
            weights = np.empty((len(distance), len(self.labels)))
            first = np.empty_like(weights)
            second = np.empty_like(weights)
            weights[:, 0] = 1.0 - switches[:, 0]
            first[:, 0] = -switch_first[:, 0]
            second[:, 0] = -switch_second[:, 0]
            for level in range(1, len(self.labels) - 1):
                weights[:, level] = switches[:, level - 1] - switches[:, level]
                first[:, level] = (
                    switch_first[:, level - 1] - switch_first[:, level]
                )
                second[:, level] = (
                    switch_second[:, level - 1] - switch_second[:, level]
                )
            weights[:, -1] = switches[:, -1]
            first[:, -1] = switch_first[:, -1]
            second[:, -1] = switch_second[:, -1]
        return weights, first, second

    def assign(
        self,
        solvent_centers_bohr: np.ndarray,
        solute_sites_bohr: np.ndarray,
    ) -> ResolutionShellAssignment:
        distance = AdaptiveSolventShells._minimum_site_distance(
            solvent_centers_bohr, solute_sites_bohr
        )
        weights, _first, _second = self._evaluate_distances(distance)
        return ResolutionShellAssignment(
            self.labels,
            distance,
            weights,
            np.argmax(weights, axis=1),
        )

    def radial_field(
        self,
        solvent_centers_bohr: np.ndarray,
        solute_center_bohr: np.ndarray,
    ) -> RadialResolutionShellField:
        """Return a globally conservative field about one solute center."""

        centers = np.asarray(solvent_centers_bohr, dtype=float)
        origin = np.asarray(solute_center_bohr, dtype=float)
        if (
            centers.ndim != 2
            or centers.shape[1:] != (3,)
            or origin.shape != (3,)
            or np.any(~np.isfinite(centers))
            or np.any(~np.isfinite(origin))
        ):
            raise ValueError("radial shells need finite centers and origin")
        displacement = centers - origin
        distance = np.linalg.norm(displacement, axis=1)
        unit = np.zeros_like(displacement)
        nonzero = distance > 0.0
        unit[nonzero] = displacement[nonzero] / distance[nonzero, None]
        weights, first, second = self._evaluate_distances(distance)
        assignment = ResolutionShellAssignment(
            self.labels,
            distance,
            weights,
            np.argmax(weights, axis=1),
        )
        return RadialResolutionShellField(assignment, first, second, unit)

    def conservative_blend(
        self,
        field: RadialResolutionShellField,
        level_energy_hartree: np.ndarray,
        level_center_gradient_hartree_per_bohr: np.ndarray,
        level_solute_center_gradient_hartree_per_bohr: np.ndarray,
    ) -> ConservativeResolutionBlendResult:
        """Blend molecule-local Hamiltonians including the switching force."""

        energy = np.asarray(level_energy_hartree, dtype=float)
        gradient = np.asarray(
            level_center_gradient_hartree_per_bohr,
            dtype=float,
        )
        solute_gradient = np.asarray(
            level_solute_center_gradient_hartree_per_bohr,
            dtype=float,
        )
        weights = field.assignment.weights
        if (
            energy.shape != weights.shape
            or gradient.shape != (*weights.shape, 3)
            or solute_gradient.shape != (*weights.shape, 3)
            or np.any(~np.isfinite(energy))
            or np.any(~np.isfinite(gradient))
            or np.any(~np.isfinite(solute_gradient))
        ):
            raise ValueError("resolution-level energies or gradients are invalid")
        direct = np.einsum("ml,mld->md", weights, gradient)
        radial = np.sum(
            field.first_derivative_per_bohr * energy,
            axis=1,
        )
        interpolation = radial[:, None] * field.radial_unit_vectors
        solvent_gradient = direct + interpolation
        return ConservativeResolutionBlendResult(
            energy_hartree=float(np.sum(weights * energy)),
            solvent_center_gradient_hartree_per_bohr=solvent_gradient,
            solute_center_gradient_hartree_per_bohr=(
                np.sum(
                    weights[:, :, None] * solute_gradient,
                    axis=(0, 1),
                )
                - np.sum(interpolation, axis=0)
            ),
            interpolation_gradient_hartree_per_bohr=interpolation,
        )


@dataclass(frozen=True)
class SolventShellAssignment:
    """Serializable geometric resolution assignment for solvent molecules."""

    distance_bohr: np.ndarray
    flexible_weight: np.ndarray
    region: np.ndarray
    rigid_constraints_active: np.ndarray

    def __post_init__(self) -> None:
        distance = np.asarray(self.distance_bohr, dtype=float)
        weight = np.asarray(self.flexible_weight, dtype=float)
        region = np.asarray(self.region, dtype=np.int8)
        active = np.asarray(self.rigid_constraints_active, dtype=bool)
        if (
            distance.ndim != 1
            or weight.shape != distance.shape
            or region.shape != distance.shape
            or active.shape != distance.shape
            or np.any(~np.isfinite(distance))
            or np.any(distance < 0.0)
            or np.any(~np.isfinite(weight))
            or np.any((weight < 0.0) | (weight > 1.0))
            or np.any(~np.isin(region, (FLEXIBLE, BUFFER, RIGID)))
            or np.any(active & (region != RIGID))
        ):
            raise ValueError("invalid adaptive solvent-shell assignment")
        object.__setattr__(self, "distance_bohr", distance.copy())
        object.__setattr__(self, "flexible_weight", weight.copy())
        object.__setattr__(self, "region", region.copy())
        object.__setattr__(self, "rigid_constraints_active", active.copy())

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.solvent_shell_assignment.v1",
            "distance_bohr": self.distance_bohr.tolist(),
            "flexible_weight": self.flexible_weight.tolist(),
            "region": self.region.tolist(),
            "rigid_constraints_active": self.rigid_constraints_active.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> SolventShellAssignment:
        if state.get("schema") != "matrix.mifune.solvent_shell_assignment.v1":
            raise ValueError("unsupported solvent-shell assignment")
        return cls(
            distance_bohr=np.asarray(state["distance_bohr"], dtype=float),
            flexible_weight=np.asarray(state["flexible_weight"], dtype=float),
            region=np.asarray(state["region"], dtype=np.int8),
            rigid_constraints_active=np.asarray(
                state["rigid_constraints_active"], dtype=bool
            ),
        )


@dataclass(frozen=True)
class AdaptiveSolventShells:
    """Assign flexible, buffer and rigid regions from solute-site distance.

    The physical resolution weight is a coordinate-only quintic switch and is
    therefore twice differentiable.  Hysteresis is used only when exact rigid
    constraints are engaged beyond the smooth buffer.  This avoids chatter
    without making the force interpolation history dependent.
    """

    flexible_radius_bohr: float
    buffer_width_bohr: float
    constraint_hysteresis_bohr: float

    def __post_init__(self) -> None:
        values = np.asarray(
            (
                self.flexible_radius_bohr,
                self.buffer_width_bohr,
                self.constraint_hysteresis_bohr,
            ),
            dtype=float,
        )
        if (
            np.any(~np.isfinite(values))
            or self.flexible_radius_bohr < 0.0
            or self.buffer_width_bohr <= 0.0
            or self.constraint_hysteresis_bohr < 0.0
            or self.constraint_hysteresis_bohr >= self.buffer_width_bohr
        ):
            raise ValueError("adaptive shell radii or hysteresis are invalid")

    @staticmethod
    def _minimum_site_distance(
        solvent_centers_bohr: np.ndarray,
        solute_sites_bohr: np.ndarray,
    ) -> np.ndarray:
        centers = np.asarray(solvent_centers_bohr, dtype=float)
        sites = np.asarray(solute_sites_bohr, dtype=float)
        if (
            centers.ndim != 2
            or centers.shape[1:] != (3,)
            or sites.ndim != 2
            or sites.shape[1:] != (3,)
            or len(sites) == 0
            or np.any(~np.isfinite(centers))
            or np.any(~np.isfinite(sites))
        ):
            raise ValueError("shell assignment needs finite solvent and solute sites")
        if native_mifune_backend(len(centers) * len(sites)).accelerated:
            return minimum_site_distance(centers, sites)
        # Chunking prevents the temporary distance tensor from becoming large.
        distance = np.full(len(centers), np.inf)
        for start in range(0, len(sites), 256):
            delta = centers[:, None, :] - sites[None, start : start + 256, :]
            distance = np.minimum(
                distance,
                np.min(np.linalg.norm(delta, axis=2), axis=1),
            )
        return distance

    def assign(
        self,
        solvent_centers_bohr: np.ndarray,
        solute_sites_bohr: np.ndarray,
        *,
        previous: SolventShellAssignment | None = None,
    ) -> SolventShellAssignment:
        """Return a C2 resolution field and restartable constraint ownership."""

        distance = self._minimum_site_distance(
            solvent_centers_bohr, solute_sites_bohr
        )
        inner = float(self.flexible_radius_bohr)
        outer = inner + float(self.buffer_width_bohr)
        reduced = np.clip((distance - inner) / self.buffer_width_bohr, 0.0, 1.0)
        smoothstep = 10.0 * reduced**3 - 15.0 * reduced**4 + 6.0 * reduced**5
        flexible_weight = 1.0 - smoothstep
        region = np.full(len(distance), BUFFER, dtype=np.int8)
        region[distance <= inner] = FLEXIBLE
        region[distance >= outer] = RIGID

        if previous is not None and len(previous.region) != len(distance):
            raise ValueError("previous shell assignment has a different solvent count")
        active = (
            np.zeros(len(distance), dtype=bool)
            if previous is None
            else previous.rigid_constraints_active.copy()
        )
        # Engage only after leaving the buffer; release before re-entering it.
        active[distance >= outer + self.constraint_hysteresis_bohr] = True
        active[distance <= outer - self.constraint_hysteresis_bohr] = False
        # The hysteresis band is labelled rigid whenever its exact constraints
        # remain active, preserving the assignment invariant.
        region[active] = RIGID
        return SolventShellAssignment(distance, flexible_weight, region, active)


__all__ = [
    "BUFFER",
    "FLEXIBLE",
    "RIGID",
    "AdaptiveSolventShells",
    "ConservativeResolutionBlendResult",
    "MultiResolutionShells",
    "RadialResolutionShellField",
    "ResolutionShellAssignment",
    "SolventShellAssignment",
]
