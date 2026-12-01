"""Metropolis-correct volume and shape moves for ellipsoidal NPT sampling."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import math
from typing import Callable

import numpy as np

from .cartesian import EnergyGradientEvaluator, KB_HARTREE_PER_KELVIN
from .rigid import RigidBodyState


_LOG_SHAPE_BASIS = np.asarray(
    (
        (1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0),
        (1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)),
    )
)


def ellipsoid_log_axis_change(
    log_volume_change: float,
    log_shape_change: np.ndarray,
) -> np.ndarray:
    """Map log-volume and two traceless shape coordinates to three axes."""

    volume = float(log_volume_change)
    shape = np.asarray(log_shape_change, dtype=float)
    if not np.isfinite(volume) or shape.shape != (2,) or np.any(~np.isfinite(shape)):
        raise ValueError("ellipsoid log-coordinate change is invalid")
    change = np.full(3, volume / 3.0) + shape @ _LOG_SHAPE_BASIS
    if not np.isclose(np.sum(change), volume, rtol=0.0, atol=2.0e-15):
        raise RuntimeError("ellipsoid shape basis is not volume preserving")
    return change


def ellipsoid_surface_area_bohr2(
    semiaxes_bohr: np.ndarray,
    *,
    quadrature_order: int = 48,
) -> float:
    """Return ellipsoid area by tensor-product Gauss--Legendre quadrature."""

    axes = np.asarray(semiaxes_bohr, dtype=float)
    order = int(quadrature_order)
    if axes.shape != (3,) or np.any(~np.isfinite(axes)) or np.any(axes <= 0.0) or order < 12:
        raise ValueError("ellipsoid surface quadrature controls are invalid")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    # Map the second Gauss coordinate from [-1,1] to azimuth [0,2*pi].
    azimuth = math.pi * (nodes + 1.0)
    azimuth_weights = math.pi * weights
    u = nodes[:, None]
    cosine = np.cos(azimuth)[None, :]
    sine = np.sin(azimuth)[None, :]
    a, b, c = axes
    integrand = np.sqrt(
        c**2 * (1.0 - u**2) * (b**2 * cosine**2 + a**2 * sine**2) + a**2 * b**2 * u**2
    )
    return float(np.sum(weights[:, None] * azimuth_weights[None, :] * integrand))


@dataclass(frozen=True)
class EllipsoidCellState:
    """Restart-complete state of a breathing, shape-flexible ellipsoid."""

    center_bohr: np.ndarray
    semiaxes_bohr: np.ndarray
    rng_state: dict[str, object]
    attempted_moves: int = 0
    accepted_moves: int = 0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        center = np.asarray(self.center_bohr, dtype=float)
        axes = np.asarray(self.semiaxes_bohr, dtype=float)
        rotation = np.asarray(self.rotation, dtype=float)
        if (
            center.shape != (3,)
            or axes.shape != (3,)
            or rotation.shape != (3, 3)
            or np.any(~np.isfinite(center))
            or np.any(~np.isfinite(axes))
            or np.any(~np.isfinite(rotation))
            or np.any(axes <= 0.0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-12)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-12)
            or int(self.attempted_moves) < 0
            or int(self.accepted_moves) < 0
            or int(self.accepted_moves) > int(self.attempted_moves)
        ):
            raise ValueError("breathing ellipsoid state is invalid")
        object.__setattr__(self, "center_bohr", center.copy())
        object.__setattr__(self, "semiaxes_bohr", axes.copy())
        object.__setattr__(self, "rng_state", deepcopy(self.rng_state))
        object.__setattr__(self, "rotation", rotation.copy())

    @classmethod
    def from_axes(
        cls,
        semiaxes_bohr: np.ndarray,
        *,
        center_bohr: np.ndarray | None = None,
        rotation: np.ndarray | None = None,
        seed: int = 0,
    ) -> EllipsoidCellState:
        rng = np.random.default_rng(int(seed))
        return cls(
            np.zeros(3) if center_bohr is None else center_bohr,
            semiaxes_bohr,
            deepcopy(rng.bit_generator.state),
            rotation=np.eye(3) if rotation is None else rotation,
        )

    @property
    def volume_bohr3(self) -> float:
        return 4.0 * math.pi * float(np.prod(self.semiaxes_bohr)) / 3.0

    @property
    def acceptance_fraction(self) -> float:
        return 0.0 if self.attempted_moves == 0 else self.accepted_moves / self.attempted_moves


@dataclass(frozen=True)
class EllipsoidMoveReport:
    """One auditable NPT volume-and-shape proposal."""

    accepted: bool
    log_volume_change: float
    log_shape_change: np.ndarray
    log_axis_change: np.ndarray
    old_volume_bohr3: float
    new_volume_bohr3: float
    old_energy_hartree: float
    new_energy_hartree: float | None
    old_cell_energy_hartree: float
    new_cell_energy_hartree: float | None
    log_acceptance_ratio: float
    rejection_reason: str | None = None
    move_kind: str = "volume"

    def __post_init__(self) -> None:
        shape = np.asarray(self.log_shape_change, dtype=float)
        axes = np.asarray(self.log_axis_change, dtype=float)
        if (
            self.move_kind not in {"volume", "shape", "coupled"}
            or shape.shape != (2,)
            or axes.shape != (3,)
            or np.any(~np.isfinite(shape))
            or np.any(~np.isfinite(axes))
            or not np.isclose(
                np.sum(axes),
                float(self.log_volume_change),
                rtol=0.0,
                atol=2.0e-15,
            )
        ):
            raise ValueError("ellipsoid move report coordinates are invalid")
        object.__setattr__(self, "log_shape_change", shape.copy())
        object.__setattr__(self, "log_axis_change", axes.copy())


@dataclass(frozen=True)
class EllipsoidMoveTuner:
    """Diminishing-adaptation state for volume-only and shape-only proposals.

    The tuner is used only before production.  It applies independent
    Robbins--Monro updates on the logarithms of the two step sizes, so
    positivity is automatic and the amount of adaptation vanishes with the
    number of proposals of each kind.
    """

    maximum_log_volume_step: float
    maximum_log_shape_step: float
    volume_attempts: int = 0
    shape_attempts: int = 0
    target_volume_acceptance: float = 0.44
    target_shape_acceptance: float = 0.35
    gain_scale: float = 0.25
    gain_offset: float = 10.0
    gain_exponent: float = 0.60
    minimum_step: float = 1.0e-5
    maximum_step: float = 5.0e-2

    def __post_init__(self) -> None:
        values = np.asarray(
            (
                self.maximum_log_volume_step,
                self.maximum_log_shape_step,
                self.target_volume_acceptance,
                self.target_shape_acceptance,
                self.gain_scale,
                self.gain_offset,
                self.gain_exponent,
                self.minimum_step,
                self.maximum_step,
            ),
            dtype=float,
        )
        if (
            np.any(~np.isfinite(values))
            or self.maximum_log_volume_step <= 0.0
            or self.maximum_log_shape_step < 0.0
            or int(self.volume_attempts) < 0
            or int(self.shape_attempts) < 0
            or not 0.0 < self.target_volume_acceptance < 1.0
            or not 0.0 < self.target_shape_acceptance < 1.0
            or self.gain_scale <= 0.0
            or self.gain_offset <= 0.0
            or not 0.5 < self.gain_exponent <= 1.0
            or self.minimum_step <= 0.0
            or self.maximum_step <= self.minimum_step
            or not self.minimum_step <= self.maximum_log_volume_step <= self.maximum_step
            or (
                self.maximum_log_shape_step > 0.0
                and not self.minimum_step <= self.maximum_log_shape_step <= self.maximum_step
            )
        ):
            raise ValueError("ellipsoid move adaptation controls are invalid")

    @classmethod
    def from_move(cls, move: EllipsoidVolumeShapeMove) -> EllipsoidMoveTuner:
        """Initialize adaptation from one immutable proposal kernel."""

        return cls(
            maximum_log_volume_step=move.maximum_log_volume_step,
            maximum_log_shape_step=move.maximum_log_shape_step,
        )

    def update(self, report: EllipsoidMoveReport) -> EllipsoidMoveTuner:
        """Return the next diminishing-adaptation state."""

        if report.move_kind == "coupled":
            raise ValueError("coupled proposals cannot be tuned independently")
        if report.move_kind == "volume":
            attempts = self.volume_attempts + 1
            gain = self.gain_scale / (self.gain_offset + attempts) ** self.gain_exponent
            step = float(
                np.clip(
                    self.maximum_log_volume_step
                    * math.exp(gain * (float(report.accepted) - self.target_volume_acceptance)),
                    self.minimum_step,
                    self.maximum_step,
                )
            )
            return replace(
                self,
                maximum_log_volume_step=step,
                volume_attempts=attempts,
            )
        attempts = self.shape_attempts + 1
        gain = self.gain_scale / (self.gain_offset + attempts) ** self.gain_exponent
        step = float(
            np.clip(
                self.maximum_log_shape_step
                * math.exp(gain * (float(report.accepted) - self.target_shape_acceptance)),
                self.minimum_step,
                self.maximum_step,
            )
        )
        return replace(
            self,
            maximum_log_shape_step=step,
            shape_attempts=attempts,
        )

    def apply(
        self,
        move: EllipsoidVolumeShapeMove,
    ) -> EllipsoidVolumeShapeMove:
        """Apply the current steps without changing the invariant target."""

        return replace(
            move,
            maximum_log_volume_step=self.maximum_log_volume_step,
            maximum_log_shape_step=self.maximum_log_shape_step,
        )

    def to_dict(self) -> dict[str, float | int]:
        """Return restartable JSON-compatible adaptation state."""

        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class EllipsoidVolumeShapeMove:
    """Metropolis volume-and-shape move for a nonperiodic ellipsoid.

    Molecular centers are transformed affinely while intramolecular
    coordinates and orientations remain unchanged.  Proposals are symmetric
    in ``(log(V), xi_1, xi_2)``, where the two ``xi`` coordinates span
    traceless log-axis changes.  With target measure ``dV dxi_1 dxi_2``, the
    molecular coordinate transformation and log-volume proposal retain the
    exact ``N + 1`` coefficient even when axis ratios change.  Setting
    ``maximum_log_shape_step`` to zero recovers homothetic breathing.
    """

    temperature_kelvin: float
    external_pressure_hartree_per_bohr3: float
    maximum_log_volume_step: float
    minimum_fractional_clearance: float = 1.0e-8
    maximum_log_shape_step: float = 0.0
    shape_move_probability: float = 0.5

    def __post_init__(self) -> None:
        values = np.asarray(
            (
                self.temperature_kelvin,
                self.external_pressure_hartree_per_bohr3,
                self.maximum_log_volume_step,
                self.maximum_log_shape_step,
                self.shape_move_probability,
                self.minimum_fractional_clearance,
            ),
            dtype=float,
        )
        if (
            np.any(~np.isfinite(values))
            or self.temperature_kelvin <= 0.0
            or self.external_pressure_hartree_per_bohr3 < 0.0
            or self.maximum_log_volume_step <= 0.0
            or self.maximum_log_shape_step < 0.0
            or not 0.0 <= self.shape_move_probability <= 1.0
            or not 0.0 < self.minimum_fractional_clearance < 1.0
        ):
            raise ValueError("ellipsoidal NPT move controls are invalid")

    @staticmethod
    def log_acceptance_ratio(
        *,
        energy_change_hartree: float,
        volume_change_bohr3: float,
        log_volume_change: float,
        scaled_molecule_count: int,
        temperature_kelvin: float,
        external_pressure_hartree_per_bohr3: float,
    ) -> float:
        """Return the exact log-Metropolis ratio for a log-volume proposal."""

        if int(scaled_molecule_count) < 1:
            raise ValueError("at least one molecular center must scale")
        beta = 1.0 / (KB_HARTREE_PER_KELVIN * float(temperature_kelvin))
        return float(
            -beta
            * (
                float(energy_change_hartree)
                + float(external_pressure_hartree_per_bohr3) * float(volume_change_bohr3)
            )
            + (int(scaled_molecule_count) + 1) * float(log_volume_change)
        )

    @staticmethod
    def _inside_ellipsoid(
        coordinates_bohr: np.ndarray,
        cell: EllipsoidCellState,
        clearance: float,
    ) -> bool:
        local = (np.asarray(coordinates_bohr, dtype=float) - cell.center_bohr) @ cell.rotation
        scaled = local / cell.semiaxes_bohr
        return bool(np.max(np.linalg.norm(scaled, axis=1)) < 1.0 - float(clearance))

    def attempt(
        self,
        state: RigidBodyState,
        cell: EllipsoidCellState,
        evaluator: EnergyGradientEvaluator,
        evaluator_factory: Callable[[np.ndarray], EnergyGradientEvaluator],
        *,
        scaled_bodies: np.ndarray | None = None,
        proposed_log_volume_change: float | None = None,
        proposed_log_shape_change: np.ndarray | None = None,
        cell_energy_hartree: Callable[[np.ndarray], float] | None = None,
    ) -> tuple[
        RigidBodyState,
        EllipsoidCellState,
        EnergyGradientEvaluator,
        EllipsoidMoveReport,
    ]:
        """Attempt one cell move and return state, cell and active evaluator.

        Explicit proposed changes are reserved for deterministic replay and
        release tests.  Ordinary sampling leaves them unset.
        """

        mask = (
            state.mobile_bodies.copy()
            if scaled_bodies is None
            else np.asarray(scaled_bodies, dtype=bool)
        )
        if mask.shape != state.mobile_bodies.shape or not np.any(mask):
            raise ValueError("scaled-body mask is invalid")
        if not self._inside_ellipsoid(
            state.atomic_coordinates_bohr(),
            cell,
            self.minimum_fractional_clearance,
        ):
            raise ValueError("NPT state starts outside the breathing ellipsoid")

        rng = np.random.default_rng()
        rng.bit_generator.state = deepcopy(cell.rng_state)
        random_shape_move = (
            proposed_log_volume_change is None
            and proposed_log_shape_change is None
            and self.maximum_log_shape_step > 0.0
            and rng.random() < self.shape_move_probability
        )
        if proposed_log_volume_change is None:
            log_change = (
                0.0
                if random_shape_move
                else float(
                    rng.uniform(
                        -self.maximum_log_volume_step,
                        self.maximum_log_volume_step,
                    )
                )
            )
        else:
            log_change = float(proposed_log_volume_change)
            if not np.isfinite(log_change) or abs(log_change) > self.maximum_log_volume_step:
                raise ValueError("replayed log-volume proposal is invalid")
        if proposed_log_shape_change is None:
            shape_change = (
                rng.uniform(
                    -self.maximum_log_shape_step,
                    self.maximum_log_shape_step,
                    size=2,
                )
                if random_shape_move
                else np.zeros(2)
            )
        else:
            shape_change = np.asarray(proposed_log_shape_change, dtype=float)
            if (
                shape_change.shape != (2,)
                or np.any(~np.isfinite(shape_change))
                or np.any(np.abs(shape_change) > self.maximum_log_shape_step)
            ):
                raise ValueError("replayed log-shape proposal is invalid")
        axis_change = ellipsoid_log_axis_change(log_change, shape_change)
        move_kind = (
            "coupled"
            if log_change != 0.0 and np.any(shape_change != 0.0)
            else "shape"
            if np.any(shape_change != 0.0)
            else "volume"
        )

        old_evaluation = (
            evaluator.energy_gradient(state.atomic_coordinates_bohr())
            if state.energy_hartree is None
            else None
        )
        old_energy = (
            float(old_evaluation.energy_hartree)
            if old_evaluation is not None
            else float(state.energy_hartree)
        )
        old_cell_energy = (
            0.0
            if cell_energy_hartree is None
            else float(cell_energy_hartree(cell.semiaxes_bohr.copy()))
        )
        if not np.isfinite(old_cell_energy):
            raise ValueError("old ellipsoid cell energy is not finite")
        initialized = (
            replace(
                state,
                energy_hartree=old_evaluation.energy_hartree,
                atomic_gradient_hartree_per_bohr=(old_evaluation.gradient_hartree_per_bohr),
            )
            if old_evaluation is not None
            else state
        )
        axis_scale = np.exp(axis_change)
        proposed_axes = cell.semiaxes_bohr * axis_scale
        proposed_centers = initialized.centers_bohr.copy()
        local_centers = (proposed_centers[mask] - cell.center_bohr) @ cell.rotation
        proposed_centers[mask] = cell.center_bohr + (local_centers * axis_scale) @ cell.rotation.T
        proposed_state = replace(
            initialized,
            centers_bohr=proposed_centers,
            energy_hartree=None,
            atomic_gradient_hartree_per_bohr=None,
        )
        proposed_cell = EllipsoidCellState(
            cell.center_bohr,
            proposed_axes,
            deepcopy(rng.bit_generator.state),
            attempted_moves=cell.attempted_moves + 1,
            accepted_moves=cell.accepted_moves,
            rotation=cell.rotation,
        )
        if not self._inside_ellipsoid(
            proposed_state.atomic_coordinates_bohr(),
            proposed_cell,
            self.minimum_fractional_clearance,
        ):
            rejected_cell = EllipsoidCellState(
                cell.center_bohr,
                cell.semiaxes_bohr,
                deepcopy(rng.bit_generator.state),
                attempted_moves=cell.attempted_moves + 1,
                accepted_moves=cell.accepted_moves,
                rotation=cell.rotation,
            )
            report = EllipsoidMoveReport(
                False,
                log_change,
                shape_change,
                axis_change,
                cell.volume_bohr3,
                proposed_cell.volume_bohr3,
                old_energy,
                None,
                old_cell_energy,
                None,
                -math.inf,
                "molecular site would cross the ellipsoid",
                move_kind,
            )
            return initialized, rejected_cell, evaluator, report

        proposed_evaluator = evaluator_factory(proposed_axes.copy())
        new_evaluation = proposed_evaluator.energy_gradient(
            proposed_state.atomic_coordinates_bohr()
        )
        new_cell_energy = (
            0.0 if cell_energy_hartree is None else float(cell_energy_hartree(proposed_axes.copy()))
        )
        if not np.isfinite(new_cell_energy):
            raise ValueError("proposed ellipsoid cell energy is not finite")
        log_ratio = self.log_acceptance_ratio(
            energy_change_hartree=(
                new_evaluation.energy_hartree + new_cell_energy - old_energy - old_cell_energy
            ),
            volume_change_bohr3=(proposed_cell.volume_bohr3 - cell.volume_bohr3),
            log_volume_change=log_change,
            scaled_molecule_count=int(np.count_nonzero(mask)),
            temperature_kelvin=self.temperature_kelvin,
            external_pressure_hartree_per_bohr3=(self.external_pressure_hartree_per_bohr3),
        )
        accepted = bool(math.log(rng.random()) < min(0.0, log_ratio))
        final_cell = EllipsoidCellState(
            cell.center_bohr,
            proposed_axes if accepted else cell.semiaxes_bohr,
            deepcopy(rng.bit_generator.state),
            attempted_moves=cell.attempted_moves + 1,
            accepted_moves=cell.accepted_moves + int(accepted),
            rotation=cell.rotation,
        )
        report = EllipsoidMoveReport(
            accepted,
            log_change,
            shape_change,
            axis_change,
            cell.volume_bohr3,
            proposed_cell.volume_bohr3,
            old_energy,
            float(new_evaluation.energy_hartree),
            old_cell_energy,
            new_cell_energy,
            log_ratio,
            move_kind=move_kind,
        )
        if not accepted:
            return initialized, final_cell, evaluator, report
        accepted_state = replace(
            proposed_state,
            energy_hartree=new_evaluation.energy_hartree,
            atomic_gradient_hartree_per_bohr=(new_evaluation.gradient_hartree_per_bohr),
        )
        return accepted_state, final_cell, proposed_evaluator, report


HomotheticEllipsoidState = EllipsoidCellState
HomotheticEllipsoidVolumeMove = EllipsoidVolumeShapeMove
HomotheticVolumeMoveReport = EllipsoidMoveReport


__all__ = [
    "EllipsoidCellState",
    "EllipsoidMoveReport",
    "EllipsoidMoveTuner",
    "EllipsoidVolumeShapeMove",
    "HomotheticEllipsoidState",
    "HomotheticEllipsoidVolumeMove",
    "HomotheticVolumeMoveReport",
    "ellipsoid_log_axis_change",
    "ellipsoid_surface_area_bohr2",
]
