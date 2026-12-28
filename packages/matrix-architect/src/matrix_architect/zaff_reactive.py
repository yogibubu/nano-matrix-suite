"""Two distinct reactive extensions of independently certified ZAFF fields.

``ZAFFBasinInterpolation`` constructs one scalar adiabatic surface with a
partition of unity.  ``ZAFFMultiStateEVB`` constructs a matrix-valued diabatic
model with explicit off-diagonal couplings.  Neither construction is a ZAFF
level.  Reactive basin coupling is deliberately limited to ZAFF1 and ZAFF2:
ZAFF1 supplies the compact local model and ZAFF2 the complete harmonic basin
response.  ZAFF3 and ZAFF4 remain local spectroscopic resolutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .model import ArchitectEvaluation


ZAFF_EVB_KINETICS_CERTIFICATE_SCHEMA = "matrix.architect.zaff_evb_kinetics_certificate.v1"
ZAFF_INTERPOLATION_KINETICS_CERTIFICATE_SCHEMA = (
    "matrix.architect.zaff_interpolation_kinetics_certificate.v1"
)


@dataclass(frozen=True)
class EVBCouplingJet:
    """Off-diagonal EVB matrix and its Cartesian derivatives in atomic units."""

    matrix_hartree: np.ndarray
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray

    @property
    def matrix(self):
        return self.matrix_hartree

    @property
    def gradient(self):
        return self.gradient_hartree_per_bohr

    @property
    def hessian(self):
        return self.hessian_hartree_per_bohr2


@dataclass(frozen=True)
class BasinWeightJet:
    """Partition-of-unity weights and Cartesian derivatives."""

    values: np.ndarray
    gradients_per_bohr: np.ndarray
    hessians_per_bohr2: np.ndarray


@dataclass(frozen=True)
class ReactiveCoordinateJet:
    """Reactive ESALC-I values and their Cartesian derivatives."""

    values: np.ndarray
    jacobian_per_bohr: np.ndarray
    hessians_per_bohr2: np.ndarray


@dataclass(frozen=True)
class MillerGaussianParameters:
    """Generalized-Gaussian parameters for the squared EVB coupling.

    The convention is
    ``H_AB(q)^2 = A exp(B.T dq - 0.5 dq.T C dq)``.
    """

    amplitude_squared_hartree2: float
    linear: np.ndarray
    exponent: np.ndarray


@dataclass(frozen=True)
class MillerCompactSupport:
    """C2 compact support for a Chang--Miller Gaussian in ESALC-I space.

    The radial coordinate is ``sqrt(dq.T metric dq)``.  The support is one up
    to ``inner_radius``, follows a quintic smoothstep, and is exactly zero from
    ``outer_radius`` onward.  Consequently it preserves the complete TS jet
    while enforcing a vanishing coupling in every asymptotic direction.
    """

    metric: np.ndarray
    inner_radius: float
    outer_radius: float


@dataclass(frozen=True)
class CompactQuadraticParameters:
    """Value, gradient, and Hessian of a scalar bridge at its center."""

    value_hartree: float
    gradient_hartree: np.ndarray
    hessian_hartree: np.ndarray


def fit_compact_quadratic_bridge_from_transition_state(
    baseline_energy_hartree: float,
    baseline_gradient: np.ndarray,
    baseline_hessian: np.ndarray,
    target_energy_hartree: float,
    target_gradient: np.ndarray,
    target_hessian: np.ndarray,
) -> CompactQuadraticParameters:
    """Return the exact residual jet for one scalar adiabatic bridge."""

    baseline_gradient = np.asarray(baseline_gradient, dtype=float)
    baseline_hessian = np.asarray(baseline_hessian, dtype=float)
    target_gradient = np.asarray(target_gradient, dtype=float)
    target_hessian = np.asarray(target_hessian, dtype=float)
    dimension = target_gradient.size
    if baseline_gradient.shape != (dimension,):
        raise ValueError("the baseline gradient shape is inconsistent")
    if baseline_hessian.shape != (dimension, dimension):
        raise ValueError("the baseline Hessian shape is inconsistent")
    if target_hessian.shape != (dimension, dimension):
        raise ValueError("the target Hessian shape is inconsistent")
    arrays = (baseline_gradient, baseline_hessian, target_gradient, target_hessian)
    if not all(np.all(np.isfinite(item)) for item in arrays) or not all(
        np.isfinite(item) for item in (baseline_energy_hartree, target_energy_hartree)
    ):
        raise ValueError("finite scalar transition-state jets are required")
    residual_hessian = target_hessian - baseline_hessian
    return CompactQuadraticParameters(
        float(target_energy_hartree) - float(baseline_energy_hartree),
        target_gradient - baseline_gradient,
        0.5 * (residual_hessian + residual_hessian.T),
    )


def _compact_support_jet(
    delta: np.ndarray,
    support: MillerCompactSupport | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return a C2 quintic support and its first two coordinate derivatives."""

    dimension = delta.size
    if support is None:
        return 1.0, np.zeros(dimension), np.zeros((dimension, dimension))
    metric = np.asarray(support.metric, dtype=float)
    metric_delta = metric @ delta
    radius_squared = float(delta @ metric_delta)
    radius = float(np.sqrt(max(radius_squared, 0.0)))
    if radius <= support.inner_radius:
        return 1.0, np.zeros(dimension), np.zeros((dimension, dimension))
    if radius >= support.outer_radius:
        return 0.0, np.zeros(dimension), np.zeros((dimension, dimension))
    width = support.outer_radius - support.inner_radius
    reduced = (radius - support.inner_radius) / width
    smooth = 6.0 * reduced**5 - 15.0 * reduced**4 + 10.0 * reduced**3
    first_reduced = -30.0 * reduced**2 * (reduced - 1.0) ** 2
    second_reduced = -(120.0 * reduced**3 - 180.0 * reduced**2 + 60.0 * reduced)
    radial_gradient = metric_delta / radius
    radial_hessian = metric / radius - np.outer(metric_delta, metric_delta) / radius**3
    first_radius = first_reduced / width
    second_radius = second_reduced / width**2
    gradient = first_radius * radial_gradient
    hessian = (
        second_radius * np.outer(radial_gradient, radial_gradient)
        + first_radius * radial_hessian
    )
    return 1.0 - smooth, gradient, 0.5 * (hessian + hessian.T)


def _validate_compact_support(support: MillerCompactSupport, dimension: int) -> None:
    metric = np.asarray(support.metric, dtype=float)
    if metric.shape != (dimension, dimension):
        raise ValueError("the compact-support metric has the wrong dimension")
    metric = 0.5 * (metric + metric.T)
    if not np.all(np.isfinite(metric)) or np.min(np.linalg.eigvalsh(metric)) <= 0.0:
        raise ValueError("the compact-support metric must be positive definite")
    if (
        not np.isfinite(support.inner_radius)
        or not np.isfinite(support.outer_radius)
        or support.inner_radius < 0.0
        or support.outer_radius <= support.inner_radius
    ):
        raise ValueError("compact-support radii must satisfy 0 <= inner < outer")


def fit_miller_gaussian_from_transition_state(
    parent_energies_hartree: Sequence[float],
    parent_gradients: np.ndarray,
    parent_hessians: np.ndarray,
    target_energy_hartree: float,
    target_gradient: np.ndarray,
    target_hessian: np.ndarray,
) -> MillerGaussianParameters:
    """Fit the Chang--Miller Gaussian from one target transition-state jet.

    All derivatives must use the same independent reactive coordinates.  The
    identity ``H_AB^2=(V_A-E)(V_B-E)`` determines the value, gradient, and
    Hessian of the squared coupling before conversion to Gaussian parameters.
    """

    energies = np.asarray(parent_energies_hartree, dtype=float)
    gradients = np.asarray(parent_gradients, dtype=float)
    hessians = np.asarray(parent_hessians, dtype=float)
    target_gradient = np.asarray(target_gradient, dtype=float)
    target_hessian = np.asarray(target_hessian, dtype=float)
    if energies.shape != (2,) or gradients.shape != (2, target_gradient.size):
        raise ValueError("two parent energies and aligned gradients are required")
    if hessians.shape != (2, target_gradient.size, target_gradient.size):
        raise ValueError("two aligned parent Hessians are required")
    if target_hessian.shape != (target_gradient.size, target_gradient.size):
        raise ValueError("the target Hessian shape is inconsistent")
    if not all(
        np.all(np.isfinite(item))
        for item in (energies, gradients, hessians, target_gradient, target_hessian)
    ) or not np.isfinite(target_energy_hartree):
        raise ValueError("finite transition-state jets are required")
    offsets = energies - float(target_energy_hartree)
    amplitude = float(offsets[0] * offsets[1])
    if amplitude <= 0.0:
        raise ValueError("the target surface must lie below both diabatic fields")
    delta_gradients = gradients - target_gradient
    gradient_squared = (
        offsets[1] * delta_gradients[0] + offsets[0] * delta_gradients[1]
    )
    hessian_squared = (
        offsets[1] * (hessians[0] - target_hessian)
        + offsets[0] * (hessians[1] - target_hessian)
        + np.outer(delta_gradients[0], delta_gradients[1])
        + np.outer(delta_gradients[1], delta_gradients[0])
    )
    linear = gradient_squared / amplitude
    exponent = np.outer(linear, linear) - hessian_squared / amplitude
    return MillerGaussianParameters(
        amplitude,
        linear,
        0.5 * (exponent + exponent.T),
    )


class MillerGaussianEVBCoupling:
    """Generalized Gaussian EVB coupling with analytic Cartesian E/G/H jets."""

    schema = "matrix.architect.miller_gaussian_evb_coupling.v1"

    def __init__(
        self,
        parameters: MillerGaussianParameters,
        center: Sequence[float],
        coordinate_jet: Callable[[np.ndarray], ReactiveCoordinateJet],
        *,
        compact_support: MillerCompactSupport | None = None,
    ) -> None:
        self.parameters = parameters
        self.center = np.asarray(center, dtype=float)
        self.coordinate_jet = coordinate_jet
        dimension = self.center.size
        if dimension == 0 or not np.all(np.isfinite(self.center)):
            raise ValueError("a finite nonempty Gaussian center is required")
        if np.asarray(parameters.linear).shape != (dimension,):
            raise ValueError("the Gaussian linear term has the wrong dimension")
        if np.asarray(parameters.exponent).shape != (dimension, dimension):
            raise ValueError("the Gaussian exponent has the wrong dimension")
        if parameters.amplitude_squared_hartree2 <= 0.0:
            raise ValueError("the squared coupling amplitude must be positive")
        if not callable(coordinate_jet):
            raise ValueError("a reactive-coordinate jet provider is required")
        self.compact_support = compact_support
        minimum_exponent = np.min(
            np.linalg.eigvalsh(np.asarray(parameters.exponent, dtype=float))
        )
        if compact_support is None:
            if minimum_exponent < -1.0e-12:
                raise ValueError(
                    "an indefinite Miller exponent requires compact asymptotic support"
                )
        else:
            _validate_compact_support(compact_support, dimension)

    def _support_q(self, delta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        return _compact_support_jet(delta, self.compact_support)

    def __call__(self, xyz: np.ndarray) -> EVBCouplingJet:
        jet = self.coordinate_jet(np.asarray(xyz, dtype=float))
        values = np.asarray(jet.values, dtype=float)
        jacobian = np.asarray(jet.jacobian_per_bohr, dtype=float)
        coordinate_hessians = np.asarray(jet.hessians_per_bohr2, dtype=float)
        dimension, ncart = self.center.size, np.asarray(xyz).size
        if values.shape != (dimension,) or jacobian.shape != (dimension, ncart):
            raise ValueError("the reactive-coordinate value or Jacobian shape is invalid")
        if coordinate_hessians.shape != (dimension, ncart, ncart):
            raise ValueError("the reactive-coordinate Hessian shape is invalid")
        delta = values - self.center
        support_value, support_gradient_q, support_hessian_q = self._support_q(delta)
        if support_value == 0.0:
            matrix = np.zeros((2, 2))
            first = np.zeros((2, 2, ncart))
            second = np.zeros((2, 2, ncart, ncart))
            return EVBCouplingJet(matrix, first, second)
        linear = np.asarray(self.parameters.linear, dtype=float)
        exponent = np.asarray(self.parameters.exponent, dtype=float)
        log_squared = (
            np.log(self.parameters.amplitude_squared_hartree2)
            + linear @ delta
            - 0.5 * delta @ exponent @ delta
        )
        gaussian = float(np.exp(0.5 * log_squared))
        log_squared_gradient_q = linear - exponent @ delta
        gaussian_gradient_q = 0.5 * gaussian * log_squared_gradient_q
        gaussian_hessian_q = gaussian * (
            -0.5 * exponent
            + 0.25 * np.outer(log_squared_gradient_q, log_squared_gradient_q)
        )
        coupling = support_value * gaussian
        coupling_gradient_q = (
            support_value * gaussian_gradient_q + gaussian * support_gradient_q
        )
        coupling_hessian_q = (
            support_value * gaussian_hessian_q
            + np.outer(support_gradient_q, gaussian_gradient_q)
            + np.outer(gaussian_gradient_q, support_gradient_q)
            + gaussian * support_hessian_q
        )
        coupling_gradient = jacobian.T @ coupling_gradient_q
        coupling_hessian = jacobian.T @ coupling_hessian_q @ jacobian
        coupling_hessian += np.einsum(
            "i,iab->ab", coupling_gradient_q, coordinate_hessians, optimize=True
        )
        matrix = np.array([[0.0, coupling], [coupling, 0.0]])
        first = np.zeros((2, 2, ncart))
        second = np.zeros((2, 2, ncart, ncart))
        first[0, 1] = first[1, 0] = coupling_gradient
        second[0, 1] = second[1, 0] = coupling_hessian
        return EVBCouplingJet(matrix, first, second)


class CompactQuadraticBridge:
    """Scalar residual bridge with compact support and analytic Cartesian E/G/H."""

    schema = "matrix.architect.compact_quadratic_bridge.v1"

    def __init__(
        self,
        parameters: CompactQuadraticParameters,
        center: Sequence[float],
        coordinate_jet: Callable[[np.ndarray], ReactiveCoordinateJet],
        compact_support: MillerCompactSupport,
    ) -> None:
        self.parameters = parameters
        self.center = np.asarray(center, dtype=float)
        self.coordinate_jet = coordinate_jet
        self.compact_support = compact_support
        dimension = self.center.size
        gradient = np.asarray(parameters.gradient_hartree, dtype=float)
        hessian = np.asarray(parameters.hessian_hartree, dtype=float)
        if dimension == 0 or gradient.shape != (dimension,):
            raise ValueError("the bridge gradient has the wrong dimension")
        if hessian.shape != (dimension, dimension):
            raise ValueError("the bridge Hessian has the wrong dimension")
        if not callable(coordinate_jet):
            raise ValueError("a reactive-coordinate jet provider is required")
        if not all(
            np.all(np.isfinite(item))
            for item in (self.center, gradient, hessian)
        ) or not np.isfinite(parameters.value_hartree):
            raise ValueError("finite bridge parameters are required")
        _validate_compact_support(compact_support, dimension)

    def __call__(self, xyz: np.ndarray) -> ArchitectEvaluation:
        jet = self.coordinate_jet(np.asarray(xyz, dtype=float))
        values = np.asarray(jet.values, dtype=float)
        jacobian = np.asarray(jet.jacobian_per_bohr, dtype=float)
        coordinate_hessians = np.asarray(jet.hessians_per_bohr2, dtype=float)
        dimension, ncart = self.center.size, np.asarray(xyz).size
        if values.shape != (dimension,) or jacobian.shape != (dimension, ncart):
            raise ValueError("the bridge coordinate value or Jacobian shape is invalid")
        if coordinate_hessians.shape != (dimension, ncart, ncart):
            raise ValueError("the bridge coordinate Hessian shape is invalid")
        delta = values - self.center
        support, support_gradient, support_hessian = _compact_support_jet(
            delta, self.compact_support
        )
        if support == 0.0:
            return ArchitectEvaluation(
                0.0,
                np.zeros(ncart),
                np.zeros((ncart, ncart)),
                ("energy", "gradient", "hessian"),
                source="ARCHITECT/ZAFF-ADIABATIC-BRIDGE",
            )
        gradient0 = np.asarray(self.parameters.gradient_hartree, dtype=float)
        hessian0 = np.asarray(self.parameters.hessian_hartree, dtype=float)
        polynomial = float(
            self.parameters.value_hartree
            + gradient0 @ delta
            + 0.5 * delta @ hessian0 @ delta
        )
        polynomial_gradient = gradient0 + hessian0 @ delta
        polynomial_hessian = hessian0
        energy = support * polynomial
        gradient_q = support * polynomial_gradient + polynomial * support_gradient
        hessian_q = (
            support * polynomial_hessian
            + np.outer(support_gradient, polynomial_gradient)
            + np.outer(polynomial_gradient, support_gradient)
            + polynomial * support_hessian
        )
        gradient = jacobian.T @ gradient_q
        hessian = jacobian.T @ hessian_q @ jacobian
        hessian += np.einsum(
            "i,iab->ab", gradient_q, coordinate_hessians, optimize=True
        )
        return ArchitectEvaluation(
            energy,
            gradient,
            0.5 * (hessian + hessian.T),
            ("energy", "gradient", "hessian"),
            source="ARCHITECT/ZAFF-ADIABATIC-BRIDGE",
        )


class TwoBasinQuinticWeights:
    """Metric reaction-progress weights with analytic Cartesian derivatives."""

    schema = "matrix.architect.two_basin_quintic_weights.v1"

    def __init__(
        self,
        basin_a: Sequence[float],
        basin_b: Sequence[float],
        coordinate_jet: Callable[[np.ndarray], ReactiveCoordinateJet],
        *,
        metric: np.ndarray | None = None,
    ) -> None:
        self.basin_a = np.asarray(basin_a, dtype=float)
        self.basin_b = np.asarray(basin_b, dtype=float)
        self.coordinate_jet = coordinate_jet
        if self.basin_a.shape != self.basin_b.shape or self.basin_a.ndim != 1:
            raise ValueError("two aligned basin coordinate vectors are required")
        if not callable(coordinate_jet):
            raise ValueError("a reactive-coordinate jet provider is required")
        dimension = self.basin_a.size
        self.metric = np.eye(dimension) if metric is None else np.asarray(metric, dtype=float)
        if self.metric.shape != (dimension, dimension):
            raise ValueError("the reaction-progress metric has the wrong dimension")
        self.metric = 0.5 * (self.metric + self.metric.T)
        if np.min(np.linalg.eigvalsh(self.metric)) <= 0.0:
            raise ValueError("the reaction-progress metric must be positive definite")
        displacement = self.basin_b - self.basin_a
        denominator = float(displacement @ self.metric @ displacement)
        if denominator <= 0.0:
            raise ValueError("the two basin centers must be distinct")
        self.progress_gradient = self.metric @ displacement / denominator

    def __call__(self, xyz: np.ndarray) -> BasinWeightJet:
        jet = self.coordinate_jet(np.asarray(xyz, dtype=float))
        values = np.asarray(jet.values, dtype=float)
        jacobian = np.asarray(jet.jacobian_per_bohr, dtype=float)
        coordinate_hessians = np.asarray(jet.hessians_per_bohr2, dtype=float)
        dimension, ncart = self.basin_a.size, np.asarray(xyz).size
        if values.shape != (dimension,) or jacobian.shape != (dimension, ncart):
            raise ValueError("the weight coordinate value or Jacobian shape is invalid")
        if coordinate_hessians.shape != (dimension, ncart, ncart):
            raise ValueError("the weight coordinate Hessian shape is invalid")
        progress = float(self.progress_gradient @ (values - self.basin_a))
        if progress <= 0.0:
            value = first = second = 0.0
        elif progress >= 1.0:
            value, first, second = 1.0, 0.0, 0.0
        else:
            value = 6.0 * progress**5 - 15.0 * progress**4 + 10.0 * progress**3
            first = 30.0 * progress**2 * (progress - 1.0) ** 2
            second = 120.0 * progress**3 - 180.0 * progress**2 + 60.0 * progress
        gradient_q = first * self.progress_gradient
        hessian_q = second * np.outer(self.progress_gradient, self.progress_gradient)
        gradient = jacobian.T @ gradient_q
        hessian = jacobian.T @ hessian_q @ jacobian
        hessian += np.einsum(
            "i,iab->ab", gradient_q, coordinate_hessians, optimize=True
        )
        return BasinWeightJet(
            np.asarray([1.0 - value, value]),
            np.asarray([-gradient, gradient]),
            np.asarray([-hessian, hessian]),
        )


@dataclass(frozen=True)
class ZaffEVBKineticsThresholds:
    gradient_error: float = 2.0e-7
    hessian_error: float = 5.0e-6
    endpoint_energy_error_hartree: float = 1.0e-10
    endpoint_gradient_error: float = 1.0e-9
    endpoint_hessian_error: float = 1.0e-8
    minimum_gap_hartree: float = 1.0e-8
    stationarity_gradient: float = 1.0e-7


@dataclass(frozen=True)
class ZaffEVBKineticsCertificate:
    passed: bool
    sample_count: int
    maximum_gradient_error: float
    maximum_hessian_error: float
    maximum_endpoint_energy_error_hartree: float
    maximum_endpoint_gradient_error: float
    maximum_endpoint_hessian_error: float
    minimum_adiabatic_gap_hartree: float
    stationary_negative_curvature_counts: tuple[int, ...]
    checks: dict[str, bool]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": ZAFF_EVB_KINETICS_CERTIFICATE_SCHEMA,
            "passed": self.passed,
            "sample_count": self.sample_count,
            "maximum_gradient_error": self.maximum_gradient_error,
            "maximum_hessian_error": self.maximum_hessian_error,
            "maximum_endpoint_energy_error_hartree": self.maximum_endpoint_energy_error_hartree,
            "maximum_endpoint_gradient_error": self.maximum_endpoint_gradient_error,
            "maximum_endpoint_hessian_error": self.maximum_endpoint_hessian_error,
            "minimum_adiabatic_gap_hartree": self.minimum_adiabatic_gap_hartree,
            "stationary_negative_curvature_counts": list(
                self.stationary_negative_curvature_counts
            ),
            "checks": dict(self.checks),
        }


@dataclass(frozen=True)
class ZaffInterpolationKineticsCertificate:
    passed: bool
    sample_count: int
    maximum_gradient_error: float
    maximum_hessian_error: float
    maximum_partition_error: float
    maximum_endpoint_energy_error_hartree: float
    maximum_endpoint_gradient_error: float
    maximum_endpoint_hessian_error: float
    stationary_negative_curvature_counts: tuple[int, ...]
    checks: dict[str, bool]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": ZAFF_INTERPOLATION_KINETICS_CERTIFICATE_SCHEMA,
            "passed": self.passed,
            "sample_count": self.sample_count,
            "maximum_gradient_error": self.maximum_gradient_error,
            "maximum_hessian_error": self.maximum_hessian_error,
            "maximum_partition_error": self.maximum_partition_error,
            "maximum_endpoint_energy_error_hartree": self.maximum_endpoint_energy_error_hartree,
            "maximum_endpoint_gradient_error": self.maximum_endpoint_gradient_error,
            "maximum_endpoint_hessian_error": self.maximum_endpoint_hessian_error,
            "stationary_negative_curvature_counts": list(
                self.stationary_negative_curvature_counts
            ),
            "checks": dict(self.checks),
        }


def _complete_point(field: Callable, xyz: np.ndarray) -> ArchitectEvaluation:
    point = field(xyz)
    if not isinstance(point, ArchitectEvaluation):
        # The resident native PIC owner exposes the same atomic-unit E/G/H
        # contract; adapt its result instead of maintaining another EVB solver.
        from .native_pic_field import NativePicPoint
        if not isinstance(point, NativePicPoint):
            raise TypeError("reactive parent fields must return ArchitectEvaluation or NativePicPoint")
        point = ArchitectEvaluation(
            point.energy_hartree, point.gradient_hartree_per_bohr,
            point.hessian_hartree_per_bohr2, properties={},
        )
    if point.energy_hartree is None or point.gradient_hartree_per_bohr is None:
        raise ValueError("reactive parent fields require energy and gradient")
    if point.hessian_hartree_per_bohr2 is None:
        raise ValueError("reactive parent fields require an analytic Hessian")
    return point


class _ResidentComposition:
    """The same E/G/H and batch-energy surface interface as NativePicField."""
    def energy(self, xyz):
        return self(xyz).energy_hartree

    def energy_gradient(self, xyz):
        p = self(xyz)
        return p.energy_hartree, p.gradient_hartree_per_bohr

    def energy_gradient_vectorized(self, xyz):
        return self.energy_gradient(xyz)

    def energies(self, geometries, *, batch_size=64):
        xyz = np.asarray(geometries, float)
        if (xyz.ndim != 3 or xyz.shape[1:] != (len(self.atoms), 3)
                or not np.all(np.isfinite(xyz)) or isinstance(batch_size, bool)
                or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError('finite geometry batch and positive integer batch size required')
        result = np.empty(len(xyz))
        for start in range(0, len(xyz), batch_size):
            result[start:start+batch_size] = [self.energy(x) for x in xyz[start:start+batch_size]]
        return result



class ZAFFMultiStateEVB(_ResidentComposition):
    """Lowest ZAFF1/2-EVB surface with analytic energy, gradient, and Hessian."""

    schema = "matrix.architect.multistate_zaff_evb.v1"

    def __init__(
        self,
        fields: Sequence[Callable],
        couplings: Callable[[np.ndarray], EVBCouplingJet],
        *,
        atoms: Sequence[str] | None = None,
        gap_tolerance_hartree: float = 1.0e-10,
        zaff_level: str | None = None,
    ) -> None:
        self.fields = tuple(fields)
        if atoms is None:
            self.fields, inferred_atoms = _parents(self.fields)
            self.atoms = inferred_atoms
            # Historical native-field calls already freeze a common atom order.
            # This adapter names their local resolution; certification remains
            # a separate mandatory operation for production kinetics.
            zaff_level = "ZAFF1" if zaff_level is None else zaff_level
        else:
            self.atoms = tuple(atoms)
        if len(self.fields) < 2 or not self.atoms or any(not callable(item) for item in self.fields):
            raise ValueError("two or more fields and a nonempty atom order are required")
        if not callable(couplings):
            raise ValueError("a coupling-jet provider is required")
        if not np.isfinite(gap_tolerance_hartree) or gap_tolerance_hartree <= 0.0:
            raise ValueError("the gap tolerance must be positive")
        self.couplings = couplings
        self.gap_tolerance_hartree = float(gap_tolerance_hartree)
        normalized = str(zaff_level).strip().upper().replace("-", "")
        if normalized not in {"ZAFF1", "ZAFF2"}:
            raise ValueError("ZAFF/EVB resolution must be ZAFF1 or ZAFF2")
        self.zaff_level = normalized

    def matrix_jet(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        geometry = np.asarray(xyz, dtype=float)
        if geometry.shape not in ((len(self.atoms), 3), (3 * len(self.atoms),)):
            raise ValueError("Cartesian geometry does not match the declared atom order")
        if not np.all(np.isfinite(geometry)):
            raise ValueError("finite geometry required")
        points = [_complete_point(field, geometry) for field in self.fields]
        nstate, ndim = len(points), geometry.size
        jet = self.couplings(geometry)
        matrix = np.array(jet.matrix_hartree, dtype=float, copy=True)
        first = np.array(jet.gradient_hartree_per_bohr, dtype=float, copy=True)
        second = np.array(jet.hessian_hartree_per_bohr2, dtype=float, copy=True)
        if matrix.shape != (nstate, nstate):
            raise ValueError("invalid EVB coupling matrix shape")
        if first.shape != (nstate, nstate, ndim):
            raise ValueError("invalid EVB coupling-gradient shape")
        if second.shape != (nstate, nstate, ndim, ndim):
            raise ValueError("invalid EVB coupling-Hessian shape")
        arrays = (matrix, first, second)
        if not all(np.all(np.isfinite(item)) for item in arrays):
            raise ValueError("finite EVB coupling jet required")
        if any(
            not np.allclose(item, item.swapaxes(0, 1), atol=1.0e-12, rtol=1.0e-10)
            for item in arrays
        ) or not np.allclose(second, second.swapaxes(2, 3), atol=1.0e-12, rtol=1.0e-10):
            raise ValueError("symmetric off-diagonal EVB coupling jet required")
        diagonal = np.arange(nstate)
        if any(np.any(item[diagonal, diagonal] != 0.0) for item in arrays):
            raise ValueError("EVB coupling diagonal must be zero")
        matrix[diagonal, diagonal] = [float(point.energy_hartree) for point in points]
        first[diagonal, diagonal] = [
            np.asarray(point.gradient_hartree_per_bohr, dtype=float).reshape(-1)
            for point in points
        ]
        second[diagonal, diagonal] = [
            np.asarray(point.hessian_hartree_per_bohr2, dtype=float).reshape(ndim, ndim)
            for point in points
        ]
        return matrix, first, second

    def __call__(self, xyz: np.ndarray) -> ArchitectEvaluation:
        matrix, first, second = self.matrix_jet(xyz)
        values, vectors = np.linalg.eigh(matrix)
        gap = float(values[1] - values[0])
        if gap <= self.gap_tolerance_hartree:
            raise ValueError("degenerate lowest EVB surface has no unique derivative jet")
        ground = vectors[:, 0]
        gradient = np.einsum("i,ija,j->a", ground, first, ground, optimize=True)
        hessian = np.einsum("i,ijab,j->ab", ground, second, ground, optimize=True)
        response = np.einsum("ik,ija,j->ka", vectors[:, 1:], first, ground, optimize=True)
        hessian += 2.0 * np.einsum(
            "ka,kb,k->ab", response, response, 1.0 / (values[0] - values[1:]), optimize=True
        )
        return ArchitectEvaluation(
            float(values[0]),
            gradient,
            0.5 * (hessian + hessian.T),
            ("energy", "gradient", "hessian"),
            source=f"ARCHITECT/{self.zaff_level}-EVB",
        )

    def adiabatic_gap(self, xyz: np.ndarray) -> float:
        values = np.linalg.eigvalsh(self.matrix_jet(xyz)[0])
        return float(values[1] - values[0])


class ZAFFBasinInterpolation:
    """Partition-of-unity ZAFF interpolation with analytic energy, gradient, and Hessian.

    This is deliberately distinct from :class:`ZAFFMultiStateEVB`: it contains
    no diabatic Hamiltonian and no off-diagonal electronic coupling.
    """

    schema = "matrix.architect.zaff_basin_interpolation.v1"

    def __init__(
        self,
        fields: Sequence[Callable],
        weights: Callable,
        *,
        atoms: Sequence[str],
        bridge: Callable[[np.ndarray], ArchitectEvaluation] | None = None,
    ):
        self.fields = tuple(fields)
        self.atoms = tuple(atoms)
        if len(self.fields) < 2 or not self.atoms or any(not callable(item) for item in self.fields):
            raise ValueError("two or more fields and a nonempty atom order are required")
        if not callable(weights):
            raise ValueError("a partition-of-unity weight-jet provider is required")
        if bridge is not None and not callable(bridge):
            raise ValueError("the optional scalar bridge must be callable")
        self.weights = weights
        self.bridge = bridge

    def weight_jet(self, xyz: np.ndarray) -> BasinWeightJet:
        geometry = np.asarray(xyz, dtype=float)
        if geometry.shape not in ((len(self.atoms), 3), (3 * len(self.atoms),)):
            raise ValueError("Cartesian geometry does not match the declared atom order")
        jet = self.weights(geometry)
        nstate, ndim = len(self.fields), geometry.size
        values = np.asarray(jet.values, dtype=float)
        first = np.asarray(jet.gradients_per_bohr, dtype=float)
        second = np.asarray(jet.hessians_per_bohr2, dtype=float)
        if values.shape != (nstate,) or first.shape != (nstate, ndim):
            raise ValueError("invalid basin-weight value or gradient shape")
        if second.shape != (nstate, ndim, ndim):
            raise ValueError("invalid basin-weight Hessian shape")
        if not all(np.all(np.isfinite(item)) for item in (values, first, second)):
            raise ValueError("finite basin-weight jet required")
        if not np.allclose(second, second.swapaxes(1, 2), atol=1.0e-12, rtol=1.0e-10):
            raise ValueError("symmetric basin-weight Hessians required")
        if not np.isclose(values.sum(), 1.0, atol=1.0e-12, rtol=0.0):
            raise ValueError("basin weights must sum to one")
        if not np.allclose(first.sum(axis=0), 0.0, atol=1.0e-12, rtol=0.0):
            raise ValueError("basin-weight gradients must sum to zero")
        if not np.allclose(second.sum(axis=0), 0.0, atol=1.0e-12, rtol=0.0):
            raise ValueError("basin-weight Hessians must sum to zero")
        return BasinWeightJet(values, first, second)

    def __call__(self, xyz: np.ndarray) -> ArchitectEvaluation:
        geometry = np.asarray(xyz, dtype=float)
        points = [_complete_point(field, geometry) for field in self.fields]
        energies = np.asarray([point.energy_hartree for point in points], dtype=float)
        gradients = np.asarray([point.gradient_hartree_per_bohr for point in points], dtype=float)
        hessians = np.asarray([point.hessian_hartree_per_bohr2 for point in points], dtype=float)
        jet = self.weight_jet(geometry)
        energy = float(jet.values @ energies)
        gradient = np.einsum("i,ia->a", jet.values, gradients, optimize=True)
        gradient += np.einsum("i,ia->a", energies, jet.gradients_per_bohr, optimize=True)
        hessian = np.einsum("i,iab->ab", jet.values, hessians, optimize=True)
        hessian += np.einsum(
            "ia,ib->ab", jet.gradients_per_bohr, gradients, optimize=True
        )
        hessian += np.einsum(
            "ia,ib->ab", gradients, jet.gradients_per_bohr, optimize=True
        )
        hessian += np.einsum(
            "i,iab->ab", energies, jet.hessians_per_bohr2, optimize=True
        )
        if self.bridge is not None:
            bridge = _complete_point(self.bridge, geometry)
            energy += float(bridge.energy_hartree)
            gradient += np.asarray(bridge.gradient_hartree_per_bohr, dtype=float)
            hessian += np.asarray(bridge.hessian_hartree_per_bohr2, dtype=float)
        return ArchitectEvaluation(
            energy,
            gradient,
            0.5 * (hessian + hessian.T),
            ("energy", "gradient", "hessian"),
            source="ARCHITECT/ZAFF-BASIN-INTERPOLATION",
        )


def certify_zaff_interpolation_for_kinetics(
    model: ZAFFBasinInterpolation,
    geometries: Sequence[np.ndarray],
    *,
    endpoint_parent_indices: tuple[int, int],
    stationary_indices: Sequence[int] = (),
    expected_negative_curvatures: Sequence[int] = (),
    thresholds: ZaffEVBKineticsThresholds = ZaffEVBKineticsThresholds(),
    finite_difference_step_bohr: float = 2.0e-5,
) -> ZaffInterpolationKineticsCertificate:
    """Certify a two-basin ZAFF interpolation before a kinetics handoff."""

    points = [np.asarray(item, dtype=float).reshape(len(model.atoms), 3) for item in geometries]
    if len(points) < 3 or len(stationary_indices) != len(expected_negative_curvatures):
        raise ValueError("a path and aligned stationary-point expectations are required")
    gradient_errors: list[float] = []
    hessian_errors: list[float] = []
    partition_errors: list[float] = []
    evaluated: list[ArchitectEvaluation] = []
    for geometry in points:
        center = model(geometry)
        evaluated.append(center)
        weight_jet = model.weight_jet(geometry)
        partition_errors.append(
            max(
                abs(float(weight_jet.values.sum()) - 1.0),
                float(np.max(np.abs(weight_jet.gradients_per_bohr.sum(axis=0)))),
                float(np.max(np.abs(weight_jet.hessians_per_bohr2.sum(axis=0)))),
            )
        )
        flat = geometry.reshape(-1)
        numeric_gradient = np.empty_like(flat)
        numeric_hessian = np.empty((flat.size, flat.size))
        for index in range(flat.size):
            displacement = np.zeros_like(flat)
            displacement[index] = finite_difference_step_bohr
            plus = model((flat + displacement).reshape(geometry.shape))
            minus = model((flat - displacement).reshape(geometry.shape))
            numeric_gradient[index] = (
                plus.energy_hartree - minus.energy_hartree
            ) / (2.0 * finite_difference_step_bohr)
            numeric_hessian[:, index] = (
                plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr
            ) / (2.0 * finite_difference_step_bohr)
        gradient_errors.append(float(np.max(np.abs(numeric_gradient - center.gradient_hartree_per_bohr))))
        hessian_errors.append(float(np.max(np.abs(numeric_hessian - center.hessian_hartree_per_bohr2))))
    endpoint_errors = []
    for path_index, parent_index in ((0, endpoint_parent_indices[0]), (-1, endpoint_parent_indices[1])):
        parent = _complete_point(model.fields[parent_index], points[path_index])
        child = evaluated[path_index]
        endpoint_errors.append(
            (
                abs(child.energy_hartree - parent.energy_hartree),
                float(np.max(np.abs(child.gradient_hartree_per_bohr - parent.gradient_hartree_per_bohr))),
                float(np.max(np.abs(child.hessian_hartree_per_bohr2 - parent.hessian_hartree_per_bohr2))),
            )
        )
    endpoint_maxima = tuple(max(row[column] for row in endpoint_errors) for column in range(3))
    negative_counts = tuple(
        int(np.count_nonzero(np.linalg.eigvalsh(evaluated[index].hessian_hartree_per_bohr2) < 0.0))
        for index in stationary_indices
    )
    checks = {
        "partition_of_unity": max(partition_errors) <= 1.0e-12,
        "analytic_gradient": max(gradient_errors) <= thresholds.gradient_error,
        "analytic_hessian": max(hessian_errors) <= thresholds.hessian_error,
        "left_and_right_basin_recovery": (
            endpoint_maxima[0] <= thresholds.endpoint_energy_error_hartree
            and endpoint_maxima[1] <= thresholds.endpoint_gradient_error
            and endpoint_maxima[2] <= thresholds.endpoint_hessian_error
        ),
        "stationary_points": all(
            np.max(np.abs(evaluated[index].gradient_hartree_per_bohr))
            <= thresholds.stationarity_gradient
            for index in stationary_indices
        ),
        "stationary_curvature": negative_counts == tuple(expected_negative_curvatures),
    }
    return ZaffInterpolationKineticsCertificate(
        passed=all(checks.values()),
        sample_count=len(points),
        maximum_gradient_error=max(gradient_errors),
        maximum_hessian_error=max(hessian_errors),
        maximum_partition_error=max(partition_errors),
        maximum_endpoint_energy_error_hartree=endpoint_maxima[0],
        maximum_endpoint_gradient_error=endpoint_maxima[1],
        maximum_endpoint_hessian_error=endpoint_maxima[2],
        stationary_negative_curvature_counts=negative_counts,
        checks=checks,
    )


def certify_zaff_evb_for_kinetics(
    model: ZAFFMultiStateEVB,
    geometries: Sequence[np.ndarray],
    *,
    endpoint_parent_indices: tuple[int, int],
    stationary_indices: Sequence[int] = (),
    expected_negative_curvatures: Sequence[int] = (),
    thresholds: ZaffEVBKineticsThresholds = ZaffEVBKineticsThresholds(),
    finite_difference_step_bohr: float = 2.0e-5,
) -> ZaffEVBKineticsCertificate:
    """Certify an EVB path before handing it to a kinetics calculation."""

    points = [np.asarray(item, dtype=float).reshape(len(model.atoms), 3) for item in geometries]
    if len(points) < 3 or not all(np.all(np.isfinite(item)) for item in points):
        raise ValueError("at least three finite path geometries are required")
    if len(stationary_indices) != len(expected_negative_curvatures):
        raise ValueError("stationary indices and expected curvature counts must align")
    if finite_difference_step_bohr <= 0.0:
        raise ValueError("positive finite-difference step required")

    gradient_errors: list[float] = []
    hessian_errors: list[float] = []
    gaps: list[float] = []
    evaluated: list[ArchitectEvaluation] = []
    for geometry in points:
        center = model(geometry)
        evaluated.append(center)
        gaps.append(model.adiabatic_gap(geometry))
        flat = geometry.reshape(-1)
        numeric_gradient = np.empty_like(flat)
        numeric_hessian = np.empty((flat.size, flat.size))
        for index in range(flat.size):
            displacement = np.zeros_like(flat)
            displacement[index] = finite_difference_step_bohr
            plus = model((flat + displacement).reshape(geometry.shape))
            minus = model((flat - displacement).reshape(geometry.shape))
            numeric_gradient[index] = (
                float(plus.energy_hartree) - float(minus.energy_hartree)
            ) / (2.0 * finite_difference_step_bohr)
            numeric_hessian[:, index] = (
                np.asarray(plus.gradient_hartree_per_bohr)
                - np.asarray(minus.gradient_hartree_per_bohr)
            ) / (2.0 * finite_difference_step_bohr)
        gradient_errors.append(
            float(np.max(np.abs(numeric_gradient - np.asarray(center.gradient_hartree_per_bohr))))
        )
        hessian_errors.append(
            float(np.max(np.abs(numeric_hessian - np.asarray(center.hessian_hartree_per_bohr2))))
        )

    endpoint_errors = []
    for path_index, parent_index in ((0, endpoint_parent_indices[0]), (-1, endpoint_parent_indices[1])):
        parent = _complete_point(model.fields[parent_index], points[path_index])
        child = evaluated[path_index]
        endpoint_errors.append(
            (
                abs(float(child.energy_hartree) - float(parent.energy_hartree)),
                float(
                    np.max(
                        np.abs(
                            np.asarray(child.gradient_hartree_per_bohr)
                            - np.asarray(parent.gradient_hartree_per_bohr)
                        )
                    )
                ),
                float(
                    np.max(
                        np.abs(
                            np.asarray(child.hessian_hartree_per_bohr2)
                            - np.asarray(parent.hessian_hartree_per_bohr2)
                        )
                    )
                ),
            )
        )
    endpoint_maxima = tuple(max(row[column] for row in endpoint_errors) for column in range(3))

    negative_counts = tuple(
        int(np.count_nonzero(np.linalg.eigvalsh(evaluated[index].hessian_hartree_per_bohr2) < 0.0))
        for index in stationary_indices
    )
    stationary_gradient_ok = all(
        np.max(np.abs(evaluated[index].gradient_hartree_per_bohr))
        <= thresholds.stationarity_gradient
        for index in stationary_indices
    )
    checks = {
        "analytic_gradient": max(gradient_errors) <= thresholds.gradient_error,
        "analytic_hessian": max(hessian_errors) <= thresholds.hessian_error,
        "left_and_right_basin_recovery": (
            endpoint_maxima[0] <= thresholds.endpoint_energy_error_hartree
            and endpoint_maxima[1] <= thresholds.endpoint_gradient_error
            and endpoint_maxima[2] <= thresholds.endpoint_hessian_error
        ),
        "positive_adiabatic_gap": min(gaps) >= thresholds.minimum_gap_hartree,
        "stationary_points": stationary_gradient_ok,
        "stationary_curvature": negative_counts == tuple(expected_negative_curvatures),
    }
    return ZaffEVBKineticsCertificate(
        passed=all(checks.values()),
        sample_count=len(points),
        maximum_gradient_error=max(gradient_errors),
        maximum_hessian_error=max(hessian_errors),
        maximum_endpoint_energy_error_hartree=endpoint_maxima[0],
        maximum_endpoint_gradient_error=endpoint_maxima[1],
        maximum_endpoint_hessian_error=endpoint_maxima[2],
        minimum_adiabatic_gap_hartree=min(gaps),
        stationary_negative_curvature_counts=negative_counts,
        checks=checks,
    )

from scipy.interpolate import BPoly, CubicSpline

from .native_pic_field import NativePicPoint


@dataclass(frozen=True)
class ReactionCoordinateJet:
    value: float
    gradient_per_bohr: np.ndarray
    hessian_per_bohr2: np.ndarray



def _parents(fields):
    fields = tuple(fields)
    if len(fields) < 2 or any(not callable(f) for f in fields):
        raise ValueError('at least two callable resident fields are required')
    atoms = tuple(getattr(fields[0], 'atoms', ()))
    if not atoms or any(tuple(getattr(f, 'atoms', ())) != atoms for f in fields):
        raise ValueError('all fields must use the same nonempty atom order')
    return fields, atoms



def _points(fields, xyz):
    xyz = np.asarray(xyz, float)
    if (xyz.shape not in ((len(fields[0].atoms), 3), (3*len(fields[0].atoms),))
            or not np.all(np.isfinite(xyz))):
        raise ValueError('finite Cartesian geometry in the declared atom order required')
    points = [f(xyz) for f in fields]
    d = np.size(xyz)
    e = np.array([p.energy_hartree for p in points], float)
    g = np.array([p.gradient_hartree_per_bohr for p in points], float)
    h = np.array([p.hessian_hartree_per_bohr2 for p in points], float)
    if (g.shape != (len(fields), d) or h.shape != (len(fields), d, d)
            or not all(np.all(np.isfinite(a)) for a in (e, g, h))
            or not np.allclose(h, h.transpose(0, 2, 1), atol=1e-12, rtol=1e-10)):
        raise ValueError('finite symmetric native field E/G/H with flat derivatives required')
    return e, g, h



class IRCZAFFWeights:
    """C4 endpoint-flat interpolation of signed partition-of-unity weights.

    Each knot solves the energy and normalization equations with the smallest
    Euclidean change from an explicit prior. For >2 states that prior defines
    the otherwise underdetermined weights. No clipping is performed. Equal
    parent values are allowed only if the reference already agrees.
    """
    def __init__(self, positions, knot_weights, *, protected_indices=(),
                 knot_first=None, knot_second=None, report=None):
        s, w = np.asarray(positions, float), np.asarray(knot_weights, float)
        if (s.ndim != 1 or len(s) < 2 or not np.all(np.isfinite(s))
                or np.any(np.diff(s) <= 0) or w.ndim != 2 or w.shape[0] != len(s)
                or w.shape[1] < 2 or not np.all(np.isfinite(w))
                or not np.allclose(w.sum(axis=1), 1., atol=1e-10, rtol=0)):
            raise ValueError('ordered finite knots and normalized multistate weights required')
        anchors = tuple(sorted({0, len(s)-1, *protected_indices}))
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 or i >= len(s)
               for i in anchors):
            raise ValueError('protected knot indices must lie inside the IRC table')
        self.positions, self.knot_weights = s.copy(), w.copy()
        self.protected_indices = anchors
        # Estimate derivatives locally, then impose C4 Hermite joins. A global
        # degree-nine interpolating spline can oscillate catastrophically on
        # the strongly nonuniform near-TS knots of a physical IRC.
        first, second = knot_first, knot_second
        if (first is None) != (second is None):
            raise ValueError('first and second weight derivatives must be supplied together')
        if first is not None:
            first, second = np.asarray(first, float), np.asarray(second, float)
            if (first.shape != w.shape or second.shape != w.shape
                    or not np.all(np.isfinite(first)) or not np.all(np.isfinite(second))):
                raise ValueError('finite knot-aligned first and second weight derivatives required')
            guide = BPoly.from_derivatives(s, [np.array([v, d, h]) for v, d, h in zip(w, first, second)])
        else:
            guide = CubicSpline(s, w, axis=0)
        self.knot_first = None if first is None else first.copy()
        self.knot_second = None if second is None else second.copy()
        jets = [np.array([w[i], guide(s[i], 1), guide(s[i], 2),
                          guide(s[i], 3), np.zeros(w.shape[1])]) for i in range(len(s))]
        for i in anchors:
            jets[i][1:] = 0.
        self.spline = BPoly.from_derivatives(s, jets, extrapolate=False)
        self.report = dict(report or {})

    @classmethod
    def fit(cls, positions, parent_energies, reference_energies, *, prior,
            protected_indices=(), energy_tolerance_hartree=1e-10, gap_tolerance_hartree=1e-10,
            parent_first=None, parent_second=None, reference_first=None, reference_second=None,
            prior_first=None, prior_second=None, active_states=None):
        s = np.asarray(positions, float)
        e, target, w = (np.asarray(a, float) for a in
                        (parent_energies, reference_energies, prior))
        if (s.ndim != 1 or e.ndim != 2 or e.shape[0] != len(s)
                or e.shape[1] < 2 or target.shape != (len(s),) or w.shape != e.shape
                or not all(np.all(np.isfinite(a)) for a in (e, target, w))
                or not np.allclose(w.sum(axis=1), 1., atol=1e-10, rtol=0)
                or not np.isfinite(energy_tolerance_hartree) or energy_tolerance_hartree <= 0
                or not np.isfinite(gap_tolerance_hartree) or gap_tolerance_hartree <= 0):
            raise ValueError('finite energy table, normalized explicit prior and positive tolerances required')
        mask = np.ones(e.shape, bool) if active_states is None else np.asarray(active_states)
        if (mask.dtype.kind != 'b' or mask.shape != e.shape or np.any(mask.sum(axis=1) < 2)
                or np.any(w[~mask] != 0)):
            raise ValueError('boolean active-state mask with at least two states and zero inactive prior required')
        count = mask.sum(axis=1, keepdims=True)
        centered = np.where(mask, e-np.sum(e*mask, axis=1, keepdims=True)/count, 0.)
        norm = np.linalg.norm(centered, axis=1)
        residual = target - np.sum(w*e, axis=1)
        singular = norm <= gap_tolerance_hartree
        if np.any(np.abs(residual[singular]) > energy_tolerance_hartree):
            raise ValueError('coincident parent fields cannot reproduce the IRC reference')
        weights = w.copy()
        active = ~singular
        weights[active] += residual[active, None]*centered[active]/norm[active, None]**2
        protected = tuple(protected_indices)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 or i >= len(s)
               for i in protected):
            raise ValueError('protected knot indices must lie inside the IRC table')
        if protected:
            if np.any(np.abs(residual[list(protected)]) > energy_tolerance_hartree):
                raise ValueError('protected parent weights do not reproduce the IRC anchor energy')
            weights[list(protected)] = w[list(protected)]
        derivatives = (parent_first, parent_second, reference_first, reference_second, prior_first, prior_second)
        first = second = None
        if any(a is not None for a in derivatives):
            if any(a is None for a in derivatives):
                raise ValueError('complete first/second IRC energy and prior jets required')
            e1, e2, t1, t2, p1, p2 = (np.asarray(a, float) for a in derivatives)
            if (any(a.shape != e.shape for a in (e1, e2, p1, p2))
                    or t1.shape != target.shape or t2.shape != target.shape
                    or not all(np.all(np.isfinite(a)) for a in (e1, e2, t1, t2, p1, p2))
                    or not np.allclose(p1.sum(axis=1), 0., atol=1e-10)
                    or not np.allclose(p2.sum(axis=1), 0., atol=1e-10)):
                raise ValueError('finite normalized IRC energy and prior derivative tables required')
            if np.any(singular):
                raise ValueError('derivative-assisted fit requires a nonzero parent gap at every knot')
            if np.any(p1[~mask] != 0) or np.any(p2[~mask] != 0):
                raise ValueError('inactive prior derivatives must be zero')
            c1 = np.where(mask, e1-np.sum(e1*mask, axis=1, keepdims=True)/count, 0.)
            c2 = np.where(mask, e2-np.sum(e2*mask, axis=1, keepdims=True)/count, 0.)
            denominator = norm**2
            d1 = 2*np.sum(centered*c1, axis=1)
            d2 = 2*np.sum(c1*c1+centered*c2, axis=1)
            r1 = t1-np.sum(p1*e+w*e1, axis=1)
            r2 = t2-np.sum(p2*e+2*p1*e1+w*e2, axis=1)
            a = residual/denominator
            a1 = (r1-a*d1)/denominator
            a2 = (r2-2*a1*d1-a*d2)/denominator
            first = p1+a1[:, None]*centered+a[:, None]*c1
            second = p2+a2[:, None]*centered+2*a1[:, None]*c1+a[:, None]*c2
        error = np.max(np.abs(np.sum(weights*e, axis=1)-target))
        if error > energy_tolerance_hartree:
            raise ValueError('IRC weight solve exceeds the declared energy tolerance')
        return cls(s, weights, protected_indices=protected, knot_first=first, knot_second=second, report=dict(
            construction='IRC_partition_of_unity_not_matrix_EVB',
            maximum_knot_energy_error_hartree=float(error),
            coincident_parent_knots=int(singular.sum()),
            maximum_absolute_knot_weight=float(np.max(np.abs(weights))),
            convex_knot_weights=bool(np.all((weights >= 0) & (weights <= 1))),
            endpoint_derivatives_zero_through_order=4,
            active_states=mask.tolist(),
            prior_defines_multistate_nullspace=True, weights_clipped=False))

    def __call__(self, position, derivative=0):
        if derivative not in (0, 1, 2, 3, 4) or not np.isfinite(position):
            raise ValueError('finite scalar position and derivative order 0..4 required')
        if position <= self.positions[0] or position >= self.positions[-1]:
            endpoint = self.knot_weights[0 if position <= self.positions[0] else -1]
            return endpoint.copy() if derivative == 0 else np.zeros_like(endpoint)
        return np.asarray(self.spline(position, nu=derivative))

    def to_dict(self):
        return dict(schema='matrix.architect.irc_zaff_weights.v1',
                    positions=self.positions.tolist(), knot_weights=self.knot_weights.tolist(),
                    knot_first=None if self.knot_first is None else self.knot_first.tolist(),
                    knot_second=None if self.knot_second is None else self.knot_second.tolist(),
                    protected_indices=list(self.protected_indices), report=self.report)






class IRCZAFFBlend(_ResidentComposition):
    """Full-dimensional resident fields combined using a scalar IRC chart."""
    def __init__(self, fields, weights, coordinate):
        self.fields, self.atoms = _parents(fields)
        if not isinstance(weights, IRCZAFFWeights) or weights.knot_weights.shape[1] != len(self.fields):
            raise ValueError('one IRC weight per resident field required')
        if not callable(coordinate):
            raise ValueError('a differentiable reaction-coordinate provider is required')
        self.weights, self.coordinate = weights, coordinate
        self.schema = 'matrix.architect.irc_zaff_blend.v1'
        self.metadata = dict(model_level='ZAFF_IRC_BLEND', parent_count=len(self.fields),
                             physical_field_qualified=False, evb_matrix=False)

    def __call__(self, xyz):
        e, g, h = _points(self.fields, xyz)
        c = self.coordinate(xyz)
        ds, d2s = np.asarray(c.gradient_per_bohr, float), np.asarray(c.hessian_per_bohr2, float)
        if (ds.shape != g.shape[1:] or d2s.shape != h.shape[1:]
                or not np.all(np.isfinite(ds)) or not np.all(np.isfinite(d2s))
                or not np.allclose(d2s, d2s.T, atol=1e-12, rtol=1e-10)):
            raise ValueError('finite symmetric coordinate jet in Cartesian bohr required')
        w, first, second = (self.weights(c.value, i) for i in range(3))
        mixed = first@g
        gradient = w@g + (first@e)*ds
        hessian = (np.einsum('i,ijk->jk', w, h)
                   + np.outer(ds, mixed) + np.outer(mixed, ds)
                   + (second@e)*np.outer(ds, ds) + (first@e)*d2s)
        return NativePicPoint(float(w@e), gradient, hessian)



def two_state_irc_coupling_squared(parent_energies, reference_energies):
    """Invert the lower EVB eigenvalue on an IRC; do not confuse it with a blend.

    This determines H12**2, not its sign, transverse dependence or smooth
    square root. A target above either diagonal cannot be the lower root.
    """
    e, target = np.asarray(parent_energies, float), np.asarray(reference_energies, float)
    if (e.ndim != 2 or e.shape[1] != 2 or target.shape != e.shape[:1]
            or not np.all(np.isfinite(e)) or not np.all(np.isfinite(target))):
        raise ValueError('finite two-state energy table and IRC reference required')
    if np.any(target > e.min(axis=1)):
        raise ValueError('lower EVB root must not exceed either diabatic field')
    return (e[:, 0]-target)*(e[:, 1]-target)



@dataclass(frozen=True)
class PartitionWeightJet:
    """PES weights and their Cartesian derivatives, independent of flux owners."""

    values: np.ndarray
    gradient_per_bohr: np.ndarray
    hessian_per_bohr2: np.ndarray



def normalized_contact_weight_jet(scores, gradients, hessians, *, width):
    """Smooth contact weights from externally supplied ORACLE/SMITH score jets.

    The minimum score defines the disjoint integration owner elsewhere. Here
    weights overlap smoothly; they are only used to combine residual potentials.
    """
    from scipy.special import softmax

    s, g, h = (np.asarray(v, float) for v in (scores, gradients, hessians))
    if (s.ndim != 1 or not len(s) or g.ndim != 2 or g.shape[0] != len(s)
            or h.shape != (len(s), g.shape[1], g.shape[1])
            or not all(np.all(np.isfinite(v)) for v in (s, g, h))
            or not np.allclose(h, h.transpose(0, 2, 1), atol=1.e-12, rtol=1.e-10)
            or not np.isfinite(width) or width <= 0):
        raise ValueError('finite symmetric contact score jets and positive width required')
    w = softmax(-s/width)
    lg, lh = -g/width, -h/width
    centered = lg-w@lg
    covariance = np.einsum('a,ai,aj->ij', w, centered, centered)
    dw = w[:, None]*centered
    d2w = w[:, None, None]*(
        np.einsum('ai,aj->aij', centered, centered)+lh
        -np.einsum('a,aij->ij', w, lh)-covariance)
    return PartitionWeightJet(w, dw, d2w)



class PartitionedZAFFResidual(_ResidentComposition):
    """One common field plus a smoothly weighted sum of local residual fields.

    All parents use the same energy zero and atom order. Local parents contain
    only residuals relative to the common field, avoiding duplicated analytic
    intramolecular or asymptotic terms. The caller owns contact geometry and
    disjoint integration domains; this class does not repartition any flux.
    """

    def __init__(self, common_field, residual_fields, weights):
        parents, self.atoms = _parents((common_field, *residual_fields))
        self.common_field, self.residual_fields = parents[0], parents[1:]
        if not callable(weights):
            raise ValueError('a differentiable partition-weight provider is required')
        self.weights = weights
        self.schema = 'matrix.architect.partitioned_zaff_residual.v1'
        self.metadata = dict(model_level='ZAFF_PARTITIONED_RESIDUAL',
                             physical_field_qualified=False,
                             common_field_counted_once=True,
                             flux_ownership='unchanged; external ORACLE/SMITH owner')

    def __call__(self, xyz):
        e, g, h = _points((self.common_field, *self.residual_fields), xyz)
        jet = self.weights(xyz)
        w, dw, d2w = (np.asarray(v, float) for v in (
            jet.values, jet.gradient_per_bohr, jet.hessian_per_bohr2))
        n, d = len(e)-1, g.shape[1]
        if (w.shape != (n,) or dw.shape != (n, d) or d2w.shape != (n, d, d)
                or not all(np.all(np.isfinite(v)) for v in (w, dw, d2w))
                or np.any(w < 0) or not np.isclose(w.sum(), 1., atol=1.e-12, rtol=0)
                or not np.allclose(dw.sum(0), 0., atol=1.e-10, rtol=0)
                or not np.allclose(d2w.sum(0), 0., atol=1.e-9, rtol=0)
                or not np.allclose(d2w, d2w.transpose(0, 2, 1), atol=1.e-12, rtol=1.e-10)):
            raise ValueError('nonnegative normalized partition weights and consistent derivatives required')
        energy = e[0]+w@e[1:]
        gradient = g[0]+w@g[1:]+e[1:]@dw
        cross = np.einsum('ai,aj->ij', dw, g[1:])
        hessian = (h[0]+np.einsum('a,aij->ij', w, h[1:])
                   +np.einsum('a,aij->ij', e[1:], d2w)+cross+cross.T)
        return NativePicPoint(float(energy), gradient, (hessian+hessian.T)/2)

