"""Local internal-coordinate maps with exactly quadratic diagonal models.

The LINK optimizer stores gradients and Hessians in its ordinary SONIC chart.
This module supplies a local, separable change of displacement variables for
the step calculation only. Each map has unit Jacobian at the current point,
so the existing metric, RFO, trust-region and secant infrastructure remains
authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


MORSE = "morse"
GAUSSIAN = "gaussian"
PERIODIC = "periodic"
LINEAR = "linear"
COSINE = "cosine_power"
PLANAR_COSINE = "planar_cosine_linear"
_KINDS = frozenset({MORSE, GAUSSIAN, PERIODIC, LINEAR, COSINE, PLANAR_COSINE})
_DOMAIN_MARGIN = 1.0 - 1.0e-10


@dataclass(frozen=True)
class CosinePowerPotential:
    """An angular model in powers of cos(angle)-cos(reference).

    The basis starts at z**2 for regular angles and z for planar dihedrals.
    The reference energy and first angular derivative vanish in both cases.
    """

    reference_angle: float
    coefficients: tuple[float, ...]

    first_power: int = 2

    def __post_init__(self) -> None:
        if (not math.isfinite(self.reference_angle) or not self.coefficients
                or not all(math.isfinite(x) for x in self.coefficients)):
            raise ValueError("a finite cosine-power model is required")
        if self.first_power == 1:
            if (abs(math.sin(self.reference_angle)) > 1e-12
                    or -math.cos(self.reference_angle) * self.coefficients[0] <= 0.0):
                raise ValueError("linear cosine requires a planar reference and positive angular curvature")
        elif self.first_power != 2 or self.coefficients[0] <= 0.0:
            raise ValueError("a positive leading square is required for a regular cosine model")

    def evaluate(self, angle: float) -> tuple[float, float, float]:
        z = math.cos(angle) - math.cos(self.reference_angle)
        dz = -math.sin(angle)
        d2z = -math.cos(angle)
        value = first = second = 0.0
        for power, coefficient in enumerate(self.coefficients, self.first_power):
            value += coefficient * z**power
            first += power * coefficient * z**(power - 1)
            if power >= 2:
                second += power * (power - 1) * coefficient * z**(power - 2)
        return value, first * dz, second * dz * dz + first * d2z


@dataclass(frozen=True)
class QuadraticizedCoordinateMap:
    """Separable local map from physical displacements ``s`` to quadratic ``u``."""

    kinds: tuple[str, ...]
    scales: np.ndarray
    periods: np.ndarray
    # Dimensionless local Morse/Gaussian exponents.  ``scales`` remains the
    # public displacement scale for backwards compatibility; alpha is stored
    # explicitly so the map can be audited against the SH force constants.
    alphas: np.ndarray | None = None
    reference_angles: np.ndarray | None = None

    def __post_init__(self) -> None:
        kinds = tuple(str(item).strip().lower() for item in self.kinds)
        scales = np.asarray(self.scales, dtype=float).reshape(-1)
        periods = np.asarray(self.periods, dtype=float).reshape(-1)
        alphas = (
            1.0 / scales
            if self.alphas is None
            else np.asarray(self.alphas, dtype=float).reshape(-1)
        )
        if len(kinds) == 0 or scales.shape != (len(kinds),) or periods.shape != (len(kinds),):
            raise ValueError("quadraticized coordinate metadata has inconsistent dimensions")
        if any(kind not in _KINDS for kind in kinds):
            raise ValueError(
                "quadraticized coordinate kind must be Morse, Gaussian, periodic, cosine_power or linear"
            )
        if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("quadraticized coordinate scales must be finite and positive")
        if alphas.shape != scales.shape or np.any(~np.isfinite(alphas)) or np.any(alphas <= 0.0):
            raise ValueError("quadraticized coordinate alphas must be finite and positive")
        periodic = np.asarray([kind == PERIODIC for kind in kinds], dtype=bool)
        if np.any(~np.isfinite(periods[periodic])) or np.any(periods[periodic] <= 0.0):
            raise ValueError("periodic quadraticized coordinates require a positive period")
        references = (np.full(len(kinds), np.nan) if self.reference_angles is None
                      else np.asarray(self.reference_angles, dtype=float).reshape(-1))
        if references.shape != scales.shape:
            raise ValueError("one reference angle per quadraticized component is required")
        angular = np.asarray([kind == COSINE for kind in kinds], dtype=bool)
        if (np.any(~np.isfinite(references[angular]))
                or np.any(np.abs(np.sin(references[angular])) < 1.0e-6)):
            raise ValueError("cosine-power angular map loses rank at a zero sine; select a regular primitive block")
        planar = np.asarray([kind == PLANAR_COSINE for kind in kinds], dtype=bool)
        if (np.any(~np.isfinite(references[planar]))
                or np.any(np.abs(np.sin(references[planar])) > 1e-12)):
            raise ValueError("the planar cosine map requires a reference of zero or pi modulo 2*pi")
        object.__setattr__(self, "kinds", kinds)
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "alphas", alphas)
        object.__setattr__(self, "reference_angles", references)

    @property
    def size(self) -> int:
        return len(self.kinds)

    def forward(self, displacement: Sequence[float] | np.ndarray) -> np.ndarray:
        """Map a physical internal displacement to its quadratic variable."""

        step = self._vector(displacement, "physical displacement")
        transformed = np.empty_like(step)
        for index, (kind, value) in enumerate(zip(self.kinds, step, strict=True)):
            scale = float(self.scales[index])
            if kind == MORSE:
                transformed[index] = -scale * math.expm1(-float(value) / scale)
            elif kind == GAUSSIAN:
                ratio = float(value) / scale
                magnitude = scale * math.sqrt(
                    max(0.0, -2.0 * math.expm1(-0.5 * ratio * ratio))
                )
                transformed[index] = math.copysign(magnitude, float(value))
            elif kind == PERIODIC:
                period = float(self.periods[index])
                frequency = 2.0 * math.pi / period
                local = (float(value) + 0.5 * period) % period - 0.5 * period
                transformed[index] = 2.0 * math.sin(0.5 * frequency * local) / frequency
            elif kind == PLANAR_COSINE:
                self._check_planar_branch(float(value))
                transformed[index] = 2.0 * math.sin(float(value) / 2.0)
            elif kind == COSINE:
                reference = float(self.reference_angles[index])
                self._cosine_branch(reference, float(value))
                # Stable centered cosine with unit reference derivative.
                transformed[index] = (2.0 * math.sin(float(value) / 2.0)
                                      * math.sin(reference + float(value) / 2.0)
                                      / math.sin(reference))
            else:
                transformed[index] = float(value)
        return transformed

    def inverse(self, transformed_step: Sequence[float] | np.ndarray) -> tuple[np.ndarray, float]:
        """Return the physical displacement and any common domain scaling."""

        requested = self._vector(transformed_step, "quadraticized displacement")
        factor = 1.0
        for index, (kind, value) in enumerate(zip(self.kinds, requested, strict=True)):
            if kind == MORSE and value > 0.0:
                limit = float(self.scales[index]) * _DOMAIN_MARGIN
                factor = min(factor, limit / float(value))
            elif kind == GAUSSIAN and value != 0.0:
                limit = math.sqrt(2.0) * float(self.scales[index]) * _DOMAIN_MARGIN
                factor = min(factor, limit / abs(float(value)))
            elif kind == PERIODIC and value != 0.0:
                frequency = 2.0 * math.pi / float(self.periods[index])
                limit = 2.0 / frequency * _DOMAIN_MARGIN
                factor = min(factor, limit / abs(float(value)))
            elif kind == PLANAR_COSINE and value != 0.0:
                factor = min(factor, 2.0 * _DOMAIN_MARGIN / abs(float(value)))
            elif kind == COSINE and value != 0.0:
                reference = float(self.reference_angles[index])
                branch = math.floor(reference / math.pi)
                ends = [(math.cos(reference) - math.cos(k * math.pi)) / math.sin(reference)
                        for k in (branch, branch + 1)]
                lower, upper = sorted(ends)
                bound = upper if value > 0.0 else lower
                factor = min(factor, abs(bound / float(value)) * _DOMAIN_MARGIN)
        factor = float(np.clip(factor, 0.0, 1.0))
        values = factor * requested
        displacement = np.empty_like(values)
        for index, (kind, value) in enumerate(zip(self.kinds, values, strict=True)):
            scale = float(self.scales[index])
            if kind == MORSE:
                displacement[index] = -scale * math.log1p(-float(value) / scale)
            elif kind == GAUSSIAN:
                ratio2 = 0.5 * (float(value) / scale) ** 2
                magnitude = scale * math.sqrt(max(0.0, -2.0 * math.log1p(-ratio2)))
                displacement[index] = math.copysign(magnitude, float(value))
            elif kind == PERIODIC:
                frequency = 2.0 * math.pi / float(self.periods[index])
                argument = float(np.clip(0.5 * frequency * float(value), -1.0, 1.0))
                displacement[index] = 2.0 * math.asin(argument) / frequency
            elif kind == PLANAR_COSINE:
                displacement[index] = 2.0 * math.asin(float(value) / 2.0)
            elif kind == COSINE:
                reference = float(self.reference_angles[index])
                cosine = math.cos(reference) - float(value) * math.sin(reference)
                if not -1.0 < cosine < 1.0:
                    raise ValueError("cosine-power inverse leaves its regular angular branch")
                principal = math.acos(cosine)
                branch = math.floor(reference / math.pi)
                angle = ((branch + 1) * math.pi - principal if branch % 2
                         else branch * math.pi + principal)
                displacement[index] = angle - reference
            else:
                displacement[index] = float(value)
        if not np.all(np.isfinite(displacement)):
            raise FloatingPointError("quadraticized coordinate inverse produced a non-finite step")
        return displacement, factor

    def hessian_at_origin(
        self,
        gradient: Sequence[float] | np.ndarray,
        physical_hessian: np.ndarray,
    ) -> np.ndarray:
        """Transform a physical Hessian to the local quadratic coordinates."""

        covector = self._vector(gradient, "gradient")
        matrix = np.asarray(physical_hessian, dtype=float)
        if matrix.shape != (self.size, self.size) or not np.all(np.isfinite(matrix)):
            raise ValueError("physical Hessian does not match the quadraticized coordinates")
        transformed = 0.5 * (matrix + matrix.T)
        transformed = transformed.copy()
        diagonal = np.diag(transformed).copy()
        diagonal += covector * self.inverse_second_at_origin()
        np.fill_diagonal(transformed, diagonal)
        return transformed

    def covector_to_transformed(
        self,
        displacement: Sequence[float] | np.ndarray,
        physical_covector: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Transform a covector at a displaced historical point to ``u``."""

        step = self._vector(displacement, "historical displacement")
        covector = self._vector(physical_covector, "historical gradient")
        inverse_derivative = np.empty(self.size, dtype=float)
        for index, (kind, value) in enumerate(zip(self.kinds, step, strict=True)):
            scale = float(self.scales[index])
            if kind == MORSE:
                inverse_derivative[index] = math.exp(float(value) / scale)
            elif kind == GAUSSIAN:
                ratio = abs(float(value) / scale)
                if ratio <= 1.0e-7:
                    inverse_derivative[index] = 1.0 + 0.375 * ratio * ratio
                else:
                    exponential = math.exp(-0.5 * ratio * ratio)
                    image = math.sqrt(max(0.0, 2.0 * (1.0 - exponential)))
                    inverse_derivative[index] = image / (ratio * exponential)
            elif kind == PERIODIC:
                period = float(self.periods[index])
                frequency = 2.0 * math.pi / period
                local = (float(value) + 0.5 * period) % period - 0.5 * period
                cosine = math.cos(0.5 * frequency * local)
                inverse_derivative[index] = 1.0 / max(cosine, 1.0e-10)
            elif kind == PLANAR_COSINE:
                self._check_planar_branch(float(value))
                inverse_derivative[index] = 1.0 / math.cos(float(value) / 2.0)
            elif kind == COSINE:
                reference = float(self.reference_angles[index])
                self._cosine_branch(reference, float(value))
                inverse_derivative[index] = math.sin(reference) / math.sin(reference + float(value))
            else:
                inverse_derivative[index] = 1.0
        transformed = inverse_derivative * covector
        if not np.all(np.isfinite(transformed)):
            raise FloatingPointError("quadraticized historical covector is non-finite")
        return transformed

    def inverse_second_at_origin(self) -> np.ndarray:
        """Connection for the unit-Jacobian inverse; retain nonzero forces."""
        return np.asarray([
            1.0 / self.scales[i] if kind == MORSE else
            -1.0 / math.tan(self.reference_angles[i]) if kind == COSINE else 0.0
            for i, kind in enumerate(self.kinds)
        ])

    @staticmethod
    def _check_planar_branch(displacement: float) -> None:
        if abs(displacement) >= math.pi:
            raise ValueError("planar cosine displacement leaves its signed local branch")

    @staticmethod
    def _cosine_branch(reference: float, displacement: float) -> None:
        branch = math.floor(reference / math.pi)
        angle = reference + displacement
        if not branch * math.pi < angle < (branch + 1) * math.pi:
            raise ValueError("cosine-power displacement crosses a rank-deficient angular turning point")

    def predicted_reduction(
        self,
        physical_step: Sequence[float] | np.ndarray,
        gradient: Sequence[float] | np.ndarray,
        transformed_hessian: np.ndarray,
    ) -> float:
        """Evaluate the exact quadratic model after mapping a realized step."""

        covector = self._vector(gradient, "gradient")
        matrix = np.asarray(transformed_hessian, dtype=float)
        if matrix.shape != (self.size, self.size):
            raise ValueError("transformed Hessian has the wrong shape")
        step = self.forward(physical_step)
        return float(-(covector @ step + 0.5 * step @ (0.5 * (matrix + matrix.T)) @ step))

    def _vector(self, values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.shape != (self.size,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} does not match the quadraticized coordinates")
        return vector


@dataclass(frozen=True)
class ProjectedQuadraticizedCoordinateMap:
    """Quadraticize SONIC components within a full-rank projected task space."""

    components: QuadraticizedCoordinateMap
    sonic_from_coordinates: np.ndarray
    model_metadata: dict | None = None

    def __post_init__(self) -> None:
        transform = np.asarray(self.sonic_from_coordinates, dtype=float)
        if transform.ndim != 2 or transform.shape[0] != self.components.size:
            raise ValueError("projected quadraticization has incompatible SONIC dimensions")
        if not np.all(np.isfinite(transform)) or np.linalg.matrix_rank(transform) != transform.shape[1]:
            raise ValueError("projected quadraticization requires full column rank")
        left_inverse = np.linalg.pinv(transform, rcond=1.0e-12)
        if not np.allclose(left_inverse @ transform, np.eye(transform.shape[1]), atol=1.0e-9):
            raise ValueError("projected SONIC map has an unstable left inverse")
        object.__setattr__(self, "sonic_from_coordinates", transform)
        object.__setattr__(self, "_left_inverse", left_inverse)

    @property
    def size(self) -> int:
        return int(self.sonic_from_coordinates.shape[1])

    def _vector(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.shape != (self.size,) or not np.all(np.isfinite(vector)):
            raise ValueError("projected displacement has invalid dimension or values")
        return vector

    def forward(self, displacement: Sequence[float] | np.ndarray) -> np.ndarray:
        active = self._vector(displacement)
        return self._left_inverse @ self.components.forward(self.sonic_from_coordinates @ active)

    def _jacobian(self, active: np.ndarray) -> np.ndarray:
        component_step = self.sonic_from_coordinates @ active
        inverse_derivative = self.components.covector_to_transformed(
            component_step, np.ones(self.components.size, dtype=float)
        )
        return self._left_inverse @ (
            self.sonic_from_coordinates / inverse_derivative[:, None]
        )

    def inverse(self, transformed_step: Sequence[float] | np.ndarray) -> tuple[np.ndarray, float]:
        requested = self._vector(transformed_step)
        factor = 1.0
        for _attempt in range(12):
            target = factor * requested
            active = target.copy()
            for _iteration in range(30):
                try:
                    residual = self.forward(active) - target
                    error = float(np.linalg.norm(residual))
                    if error <= 1.0e-10 * max(1.0, float(np.linalg.norm(target))):
                        return active, factor
                    correction = np.linalg.solve(self._jacobian(active), residual)
                    for line_search in range(12):
                        candidate = active - (0.5**line_search) * correction
                        try:
                            candidate_error = float(np.linalg.norm(self.forward(candidate) - target))
                        except (ValueError, FloatingPointError, OverflowError):
                            continue
                        if candidate_error < error:
                            active = candidate
                            break
                    else:
                        break
                except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError):
                    break
            factor *= 0.5
        raise ValueError("projected quadraticized displacement has no realizable local inverse")

    def hessian_at_origin(
        self, gradient: Sequence[float] | np.ndarray, physical_hessian: np.ndarray
    ) -> np.ndarray:
        covector = self._vector(gradient)
        matrix = np.asarray(physical_hessian, dtype=float)
        if matrix.shape != (self.size, self.size) or not np.all(np.isfinite(matrix)):
            raise ValueError("projected Hessian has invalid dimension or values")
        component_covector = self._left_inverse.T @ covector
        curvature = component_covector * self.components.inverse_second_at_origin()
        transformed = matrix + self.sonic_from_coordinates.T @ (
            curvature[:, None] * self.sonic_from_coordinates
        )
        return 0.5 * (transformed + transformed.T)

    def covector_to_transformed(
        self, displacement: Sequence[float] | np.ndarray,
        physical_covector: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        active = self._vector(displacement)
        covector = self._vector(physical_covector)
        return np.linalg.solve(self._jacobian(active).T, covector)

    def predicted_reduction(
        self, physical_step: Sequence[float] | np.ndarray,
        gradient: Sequence[float] | np.ndarray,
        transformed_hessian: np.ndarray,
    ) -> float:
        step = self.forward(physical_step)
        covector = self._vector(gradient)
        matrix = np.asarray(transformed_hessian, dtype=float)
        if matrix.shape != (self.size, self.size):
            raise ValueError("projected transformed Hessian has the wrong shape")
        return float(-(covector @ step + 0.5 * step @ matrix @ step))
