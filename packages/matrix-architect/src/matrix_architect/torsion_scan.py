"""Fourier fitting and validation for economical ZAFF torsional prescans."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from typing import Sequence

import numpy as np

from matrix_numerics.fourier_fit import fourier_roughness_weights, solve_fourier_least_squares


HARTREE_TO_KCAL_MOL = 627.5094740631


@dataclass(frozen=True)
class ZaffTorsionScanPlan:
    coordinate_index: int
    coordinate_identifier: str
    periodicity: int
    symmetry_number: int
    reference_value_radian: float
    phase_offsets_radian: tuple[float, ...]
    harmonics: tuple[int, ...]
    barrier_seed_kcal_mol: float
    barrier_seed_status: str
    escalation_policy: str = "PRESCAN_THEN_FULL_LEVEL_ON_FAILED_CURVATURE_OR_RESIDUAL"

    def to_dict(self) -> dict[str, object]:
        return {
            "coordinate_index": self.coordinate_index,
            "coordinate_identifier": self.coordinate_identifier,
            "periodicity": self.periodicity,
            "symmetry_number": self.symmetry_number,
            "reference_value_radian": self.reference_value_radian,
            "reference_value_degree": float(np.degrees(self.reference_value_radian)),
            "phase_offsets_radian": list(self.phase_offsets_radian),
            "phase_offsets_degree": [
                float(np.degrees(value)) for value in self.phase_offsets_radian
            ],
            "harmonics": list(self.harmonics),
            "barrier_seed_kcal_mol": self.barrier_seed_kcal_mol,
            "barrier_seed_status": self.barrier_seed_status,
            "escalation_policy": self.escalation_policy,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "ZaffTorsionScanPlan":
        return cls(
            coordinate_index=int(payload["coordinate_index"]),
            coordinate_identifier=str(payload["coordinate_identifier"]),
            periodicity=int(payload["periodicity"]),
            symmetry_number=int(payload["symmetry_number"]),
            reference_value_radian=float(payload["reference_value_radian"]),
            phase_offsets_radian=tuple(float(value) for value in payload["phase_offsets_radian"]),
            harmonics=tuple(int(value) for value in payload["harmonics"]),
            barrier_seed_kcal_mol=float(payload["barrier_seed_kcal_mol"]),
            barrier_seed_status=str(payload["barrier_seed_status"]),
            escalation_policy=str(
                payload.get(
                    "escalation_policy",
                    "PRESCAN_THEN_FULL_LEVEL_ON_FAILED_CURVATURE_OR_RESIDUAL",
                )
            ),
        )


def build_zaff_torsion_scan_plans(
    periodic_coordinates: Sequence[object],
    anharmonic_coordinates: Sequence[object],
) -> tuple[ZaffTorsionScanPlan, ...]:
    """Convert SMITH torsion seeds into the production six-point prescan contract."""

    coordinate_by_label = {
        label: coordinate
        for coordinate in anharmonic_coordinates
        for label in (str(coordinate.identifier), str(coordinate.name))
    }
    plans = []
    for record in periodic_coordinates:
        if str(record.target) not in {"TORSION", "IMPROPER_DIHEDRAL"}:
            continue
        coordinate = coordinate_by_label.get(str(record.identifier)) or coordinate_by_label.get(
            str(record.name)
        )
        if coordinate is None:
            raise ValueError("periodic torsion has no matching frozen SONIC")
        symmetry = max(1, int(record.symmetry_number))
        span = 2.0 * pi / symmetry
        phases = tuple(float(value) for value in np.linspace(0.0, span, 6, endpoint=False))
        periodicity = max(1, int(record.periodicity))
        harmonics = tuple(sorted({1, 2, 3, periodicity}))
        plans.append(
            ZaffTorsionScanPlan(
                coordinate_index=int(coordinate.index),
                coordinate_identifier=str(coordinate.identifier),
                periodicity=periodicity,
                symmetry_number=symmetry,
                reference_value_radian=float(record.reference_value_radian or 0.0),
                phase_offsets_radian=phases,
                harmonics=harmonics,
                barrier_seed_kcal_mol=float(record.barrier_kcal_mol),
                barrier_seed_status=str(record.status),
            )
        )
    return tuple(plans)


@dataclass(frozen=True)
class ZaffTorsionFourierFit:
    harmonics: tuple[int, ...]
    constant: float
    cosine_coefficients: tuple[float, ...]
    sine_coefficients: tuple[float, ...]
    coordinate_scale_dq_dphi: float
    rmse_hartree: float
    maximum_residual_hartree: float
    local_gradient: float
    local_quadratic: float
    local_cubic: float
    local_quartic: float

    @property
    def coordinate_period(self) -> float:
        return 2.0 * pi * abs(self.coordinate_scale_dq_dphi)

    def energy(self, phase_offset_radian: float) -> float:
        phase = float(phase_offset_radian)
        return float(
            self.constant
            + sum(
                cosine * np.cos(harmonic * phase) + sine * np.sin(harmonic * phase)
                for harmonic, cosine, sine in zip(
                    self.harmonics,
                    self.cosine_coefficients,
                    self.sine_coefficients,
                    strict=True,
                )
            )
        )

    def phase_gradient(self, phase_offset_radian: float) -> float:
        """Derivative of the fitted energy with respect to the torsion angle."""

        phase = float(phase_offset_radian)
        return float(
            sum(
                harmonic * (
                    -cosine * np.sin(harmonic * phase)
                    + sine * np.cos(harmonic * phase)
                )
                for harmonic, cosine, sine in zip(
                    self.harmonics,
                    self.cosine_coefficients,
                    self.sine_coefficients,
                    strict=True,
                )
            )
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "harmonics": list(self.harmonics),
            "constant_hartree": self.constant,
            "cosine_coefficients_hartree": list(self.cosine_coefficients),
            "sine_coefficients_hartree": list(self.sine_coefficients),
            "coordinate_scale_dq_dphi": self.coordinate_scale_dq_dphi,
            "coordinate_period": self.coordinate_period,
            "rmse_hartree": self.rmse_hartree,
            "maximum_residual_hartree": self.maximum_residual_hartree,
            "local_gradient": self.local_gradient,
            "local_quadratic": self.local_quadratic,
            "local_cubic": self.local_cubic,
            "local_quartic": self.local_quartic,
        }


@dataclass(frozen=True)
class ZaffTorsionPrescanControl:
    passed: bool
    reasons: tuple[str, ...]
    curvature_relative_error: float
    gradient_absolute_error: float
    fit_rmse_kcal_mol: float
    constrained_fit_rmse_kcal_mol: float | None
    barrier_kcal_mol: float

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "curvature_relative_error": self.curvature_relative_error,
            "gradient_absolute_error": self.gradient_absolute_error,
            "fit_rmse_kcal_mol": self.fit_rmse_kcal_mol,
            "constrained_fit_rmse_kcal_mol": self.constrained_fit_rmse_kcal_mol,
            "barrier_kcal_mol": self.barrier_kcal_mol,
        }


def fit_zaff_torsion_fourier(
    phase_offsets_radian: Sequence[float],
    energies_hartree: Sequence[float],
    *,
    coordinate_scale_dq_dphi: float,
    harmonics: Sequence[int] = (1, 2, 3),
    local_derivatives: tuple[float, float, float] | None = None,
    reflection_even: bool = False,
) -> ZaffTorsionFourierFit:
    """Fit Fourier data, optionally preserving local QM derivatives.

    ``reflection_even`` uses only cosine terms and requires reflection symmetry
    established by the caller. It determines a global angular shape from
    energies without using a harmonic-curvature reconstruction.
    """

    phase = np.asarray(phase_offsets_radian, dtype=float).reshape(-1)
    energy = np.asarray(energies_hartree, dtype=float).reshape(-1)
    modes = tuple(int(value) for value in harmonics)
    scale = float(coordinate_scale_dq_dphi)
    if type(reflection_even) is not bool:raise ValueError("explicit boolean reflection parity required")
    if reflection_even and local_derivatives is not None:
        raise ValueError("even energy-only fit does not accept local derivative constraints")
    coefficient_count = 1 + (1 if reflection_even else 2) * len(modes)
    constraint_count = 0 if local_derivatives is None else 5
    minimum_points = max(2, coefficient_count - constraint_count)
    if phase.size != energy.size or phase.size < minimum_points:
        raise ValueError("torsional Fourier fit has insufficient paired scan points")
    if not modes or any(value <= 0 for value in modes) or len(set(modes)) != len(modes):
        raise ValueError("torsional Fourier harmonics must be unique positive integers")
    if not np.isfinite(scale) or abs(scale) < 1.0e-8:
        raise ValueError("torsional SONIC/phase scale must be finite and nonzero")
    if not np.all(np.isfinite(phase)) or not np.all(np.isfinite(energy)):
        raise ValueError("torsional scan values must be finite")

    design = _design_matrix(phase, modes)
    relative_energy = energy - energy[0]
    weights = fourier_roughness_weights(np.asarray(modes)[:, None])
    if local_derivatives is None:
        if reflection_even:
            if not np.isclose(phase[0],0.,atol=1e-12,rtol=0):
                raise ValueError('even phase offsets must start at their zero-energy reference')
            active=design[:,1:1+len(modes)]-1.
            fitted = solve_fourier_least_squares(active, relative_energy, weights)
            coefficients=np.r_[-fitted.sum(),fitted,np.zeros(len(modes))]
        else:
            coefficients = solve_fourier_least_squares(design, relative_energy, np.r_[0.0, weights, weights])
    else:
        constraints, targets = _local_constraint_matrix(modes, scale, local_derivatives)
        coefficients = solve_fourier_least_squares(
            design, relative_energy, np.r_[0.0, weights, weights],
            constraints=constraints, constraint_values=targets,
        )

    predicted = design @ coefficients
    residual = predicted - relative_energy
    constant = float(coefficients[0])
    count = len(modes)
    cosine = np.asarray(coefficients[1 : count + 1], dtype=float)
    sine = np.asarray(coefficients[count + 1 :], dtype=float)
    gradient, quadratic, cubic, quartic = _local_derivatives(modes, cosine, sine, scale)
    return ZaffTorsionFourierFit(
        harmonics=modes,
        constant=constant,
        cosine_coefficients=tuple(float(value) for value in cosine),
        sine_coefficients=tuple(float(value) for value in sine),
        coordinate_scale_dq_dphi=scale,
        rmse_hartree=float(np.sqrt(np.mean(residual**2))),
        maximum_residual_hartree=float(np.max(np.abs(residual))),
        local_gradient=gradient,
        local_quadratic=quadratic,
        local_cubic=cubic,
        local_quartic=quartic,
    )


def fit_zaff_reflection_symmetric_torsion(
    angles_radian: Sequence[float],
    energies_hartree: Sequence[float],
    phase_gradients_hartree_per_radian: Sequence[float],
    *,
    minimum_angle_radian: float,
    minimum_energy_hartree: float,
    reference_curvature_hartree_per_radian2: float | None = None,
    curvature_angle_radian: float | None = None,
    coordinate_scale_dq_dphi: float = 1.0,
    maximum_harmonic: int | None = None,
) -> ZaffTorsionFourierFit:
    """Fit an even torsion from 0, 60, 120, 180 degrees and its minimum.

    Reflection symmetry must be established for the molecular torsion before
    this reduced acquisition is used. The interior phase gradients supply the
    information missing from the four energies; no odd Fourier terms are fitted.
    """

    phase = np.asarray(angles_radian, dtype=float).reshape(-1)
    energy = np.asarray(energies_hartree, dtype=float).reshape(-1)
    gradient = np.asarray(phase_gradients_hartree_per_radian, dtype=float).reshape(-1)
    expected = np.deg2rad((0.0, 60.0, 120.0, 180.0))
    if phase.shape != (4,) or not np.allclose(phase, expected, atol=1.0e-9, rtol=0.0):
        raise ValueError("reflection-symmetric torsion requires 0, 60, 120, 180 degrees")
    if energy.shape != (4,) or gradient.shape != (4,):
        raise ValueError("each torsion angle needs an energy and phase gradient")
    if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(gradient)):
        raise ValueError("torsion energies and phase gradients must be finite")
    minimum_angle = float(minimum_angle_radian)
    minimum_energy = float(minimum_energy_hartree)
    scale = float(coordinate_scale_dq_dphi)
    if not 0.0 < minimum_angle_radian < pi or not np.isfinite(minimum_energy):
        raise ValueError("the additional minimum must lie inside the half-period")
    if not np.isfinite(scale) or abs(scale) < 1.0e-8:
        raise ValueError("torsional SONIC/phase scale must be finite and nonzero")
    if maximum_harmonic is None:
        maximum_harmonic = 6 if reference_curvature_hartree_per_radian2 is not None else 5
    maximum_supported = 6 if reference_curvature_hartree_per_radian2 is not None else 5
    if maximum_harmonic < 1 or maximum_harmonic > maximum_supported:
        raise ValueError("the requested Fourier order exceeds the independent observations")
    modes = np.arange(1, maximum_harmonic + 1, dtype=float)
    all_phase = np.concatenate((phase, (minimum_angle,)))
    all_energy = np.concatenate((energy, (minimum_energy,))) - energy[0]
    energy_design = np.column_stack((np.ones(5), np.cos(np.outer(all_phase, modes))))
    gradient_design = np.column_stack(
        (np.zeros(4), -np.sin(np.outer(phase, modes)) * modes)
    )
    # One 15-degree interval converts the phase derivative into an energy
    # difference of comparable scale. Endpoint gradients are symmetry checks.
    weight = pi / 12.0
    design = np.vstack((energy_design, weight * gradient_design))
    observations = np.concatenate((all_energy, weight * gradient))
    penalty = np.r_[0.0, fourier_roughness_weights(modes[:, None])]
    if reference_curvature_hartree_per_radian2 is None:
        rank = np.linalg.matrix_rank(design)
        coefficients = solve_fourier_least_squares(design, observations, penalty)
        if rank != maximum_harmonic + 1:
            raise ValueError("torsional Fourier coefficients are not identifiable")
    else:
        curvature = float(reference_curvature_hartree_per_radian2)
        curvature_angle = (
            minimum_angle if curvature_angle_radian is None else float(curvature_angle_radian)
        )
        if not np.isfinite(curvature) or not np.isfinite(curvature_angle):
            raise ValueError("reference torsional curvature and angle must be finite")
        constraint = np.concatenate(((0.0,), -(modes**2) * np.cos(modes * curvature_angle)))
        null_space = np.linalg.svd(constraint[None, :], full_matrices=True)[2][1:].T
        reduced = design @ null_space
        rank = np.linalg.matrix_rank(reduced)
        if rank != maximum_harmonic:
            raise ValueError("torsional Fourier coefficients are not identifiable")
        coefficients = solve_fourier_least_squares(
            design, observations, penalty,
            constraints=constraint[None, :], constraint_values=[curvature],
        )
    coefficients[0] -= np.sum(coefficients)
    residual = energy_design @ coefficients - all_energy
    cosine = np.asarray(coefficients[1:], dtype=float)
    sine = np.zeros(maximum_harmonic, dtype=float)
    local_gradient, quadratic, cubic, quartic = _local_derivatives(
        tuple(range(1, maximum_harmonic + 1)), cosine, sine, scale
    )
    return ZaffTorsionFourierFit(
        harmonics=tuple(range(1, maximum_harmonic + 1)),
        constant=float(coefficients[0]),
        cosine_coefficients=tuple(float(value) for value in cosine),
        sine_coefficients=tuple(float(value) for value in sine),
        coordinate_scale_dq_dphi=scale,
        rmse_hartree=float(np.sqrt(np.mean(residual**2))),
        maximum_residual_hartree=float(np.max(np.abs(residual))),
        local_gradient=local_gradient,
        local_quadratic=quadratic,
        local_cubic=cubic,
        local_quartic=quartic,
    )


def assess_zaff_torsion_prescan(
    fit: ZaffTorsionFourierFit,
    energies_hartree: Sequence[float],
    *,
    reference_quadratic: float,
    constrained_fit: ZaffTorsionFourierFit | None = None,
    maximum_curvature_relative_error: float = 0.35,
    maximum_gradient_absolute_error: float = 0.02,
    maximum_fit_rmse_kcal_mol: float = 0.25,
    minimum_barrier_kcal_mol: float = 0.01,
) -> ZaffTorsionPrescanControl:
    """Decide whether a cheap scan can supply the global Fourier shape."""

    energies = np.asarray(energies_hartree, dtype=float)
    denominator = max(abs(float(reference_quadratic)), 1.0e-12)
    curvature_error = abs(fit.local_quadratic - reference_quadratic) / denominator
    gradient_error = abs(fit.local_gradient)
    rmse = fit.rmse_hartree * HARTREE_TO_KCAL_MOL
    constrained_rmse = (
        None if constrained_fit is None else constrained_fit.rmse_hartree * HARTREE_TO_KCAL_MOL
    )
    barrier = float(np.ptp(energies) * HARTREE_TO_KCAL_MOL)
    reasons = []
    if fit.local_quadratic * reference_quadratic <= 0.0:
        reasons.append("CURVATURE_SIGN_MISMATCH")
    if curvature_error > maximum_curvature_relative_error:
        reasons.append("CURVATURE_MISMATCH")
    if gradient_error > maximum_gradient_absolute_error:
        reasons.append("REFERENCE_GRADIENT_MISMATCH")
    if rmse > maximum_fit_rmse_kcal_mol:
        reasons.append("FOURIER_RESIDUAL_TOO_LARGE")
    if constrained_rmse is not None and constrained_rmse > maximum_fit_rmse_kcal_mol:
        reasons.append("LOCAL_DERIVATIVE_CONSTRAINT_RESIDUAL")
    if barrier < minimum_barrier_kcal_mol:
        reasons.append("SCAN_BARRIER_UNRESOLVED")
    return ZaffTorsionPrescanControl(
        passed=not reasons,
        reasons=tuple(reasons),
        curvature_relative_error=float(curvature_error),
        gradient_absolute_error=float(gradient_error),
        fit_rmse_kcal_mol=float(rmse),
        constrained_fit_rmse_kcal_mol=(
            None if constrained_rmse is None else float(constrained_rmse)
        ),
        barrier_kcal_mol=barrier,
    )


def _design_matrix(phase: np.ndarray, harmonics: tuple[int, ...]) -> np.ndarray:
    modes = np.asarray(harmonics, dtype=float)
    return np.column_stack(
        (
            np.ones(len(phase), dtype=float),
            np.cos(np.outer(phase, modes)),
            np.sin(np.outer(phase, modes)),
        )
    )


def _local_constraint_matrix(
    harmonics: tuple[int, ...],
    scale: float,
    derivatives: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    modes = np.asarray(harmonics, dtype=float)
    count = len(modes)
    rows = np.zeros((5, 1 + 2 * count), dtype=float)
    rows[0, 0] = 1.0
    rows[0, 1 : count + 1] = 1.0
    rows[1, count + 1 :] = modes / scale
    rows[2, 1 : count + 1] = -(modes**2) / scale**2
    rows[3, count + 1 :] = -(modes**3) / scale**3
    rows[4, 1 : count + 1] = modes**4 / scale**4
    quadratic, cubic, quartic = (float(value) for value in derivatives)
    return rows, np.asarray((0.0, 0.0, quadratic, cubic, quartic), dtype=float)


def _local_derivatives(
    harmonics: tuple[int, ...],
    cosine: np.ndarray,
    sine: np.ndarray,
    scale: float,
) -> tuple[float, float, float, float]:
    modes = np.asarray(harmonics, dtype=float)
    gradient = float(np.sum(modes * sine) / scale)
    quadratic = float(-np.sum(modes**2 * cosine) / scale**2)
    cubic = float(-np.sum(modes**3 * sine) / scale**3)
    quartic = float(np.sum(modes**4 * cosine) / scale**4)
    return gradient, quadratic, cubic, quartic


@dataclass(frozen=True)
class ZaffTorsionScanContext:
    """One restrained-backbone scan, with the preceding total field evaluated.

    Phases use one common atom ordering and angular origin in every context.
    Baseline energies include all existing local and nonbonded contributions.
    """

    label: str
    phase_offsets_radian: Sequence[float]
    qm_energies_hartree: Sequence[float]
    baseline_energies_hartree: Sequence[float]
    weight: float = 1.0
    qm_torques_hartree_per_radian: Sequence[float] | None = None
    baseline_torques_hartree_per_radian: Sequence[float] | None = None


@dataclass(frozen=True)
class ZaffMultiContextTorsionFit:
    correction: ZaffTorsionFourierFit
    context_offsets_hartree: dict[str, float]
    context_rmse_hartree: dict[str, float]
    retained_points: dict[str, int]
    excluded_points: dict[str, int]
    context_torque_rmse_hartree_per_radian: dict[str, float] = field(default_factory=dict)


def fit_zaff_multicontext_torsion_fourier(
    scans: Sequence[ZaffTorsionScanContext],
    *,
    coordinate_scale_dq_dphi: float,
    harmonics: Sequence[int] = (1, 2, 3),
    maximum_relative_qm_energy_hartree: float | None = None,
    torque_scale_radian: float = 1.0,
) -> ZaffMultiContextTorsionFit:
    """Fit a shared periodic correction to residuals in multiple environments.

    Each context has an independent energy zero. Its weight is a total weight,
    independent of the number of retained samples. The cutoff acts on QM energy
    above that context's minimum, before subtracting the preceding ZAFF field.
    Optional torques are angular energy derivatives (not their negatives). Their
    rows retain the absolute derivative zero; only energy rows are centered.
    The positive torque_scale_radian converts angular derivatives into energy
    residual units. This opt-in operation does not alter library parameters.
    """

    modes = tuple(int(value) for value in harmonics)
    scale = float(coordinate_scale_dq_dphi)
    if not modes or any(n <= 0 for n in modes) or len(set(modes)) != len(modes):
        raise ValueError("torsional Fourier harmonics must be unique positive integers")
    if not np.isfinite(scale) or abs(scale) < 1.0e-8:
        raise ValueError("torsional coordinate scale must be finite and nonzero")
    cutoff = maximum_relative_qm_energy_hartree
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff < 0.0):
        raise ValueError("relative QM energy cutoff must be finite and nonnegative")
    torque_scale = float(torque_scale_radian)
    if not np.isfinite(torque_scale) or torque_scale <= 0.0:
        raise ValueError("torque scale must be positive and finite")
    contexts = tuple(scans)
    if not contexts or len({scan.label for scan in contexts}) != len(contexts):
        raise ValueError("torsional contexts must be nonempty and uniquely labelled")
    records = []
    torque_records = []
    for scan in contexts:
        phase, qm, baseline = (
            np.asarray(value, dtype=float).reshape(-1)
            for value in (scan.phase_offsets_radian, scan.qm_energies_hartree,
                          scan.baseline_energies_hartree)
        )
        if not scan.label or not np.isfinite(scan.weight) or scan.weight <= 0.0:
            raise ValueError("torsional context needs a label and positive finite weight")
        if not phase.size or phase.shape != qm.shape or qm.shape != baseline.shape:
            raise ValueError("torsional context arrays must have matching nonzero lengths")
        if not all(np.all(np.isfinite(a)) for a in (phase, qm, baseline)):
            raise ValueError("torsional context values must be finite")
        mask = np.ones(qm.size, dtype=bool) if cutoff is None else qm - qm.min() <= cutoff
        if mask.sum() < 2:
            raise ValueError("torsional context has fewer than two retained points")
        design = _design_matrix(phase[mask], modes)[:, 1:]
        residual = (qm - baseline)[mask]
        mean_design, mean_residual = design.mean(axis=0), float(residual.mean())
        factor = np.sqrt(float(scan.weight) / mask.sum())
        records.append((scan.label, design, residual, mean_design, mean_residual,
                        factor, int((~mask).sum())))
        qt, bt = scan.qm_torques_hartree_per_radian, scan.baseline_torques_hartree_per_radian
        if (qt is None) != (bt is None):
            raise ValueError("QM and baseline torques must be supplied together")
        if qt is not None:
            qt, bt = (np.asarray(v, dtype=float).reshape(-1) for v in (qt, bt))
            if qt.shape != phase.shape or bt.shape != phase.shape:
                raise ValueError("torque arrays must match phase lengths")
            if not np.all(np.isfinite(qt)) or not np.all(np.isfinite(bt)):
                raise ValueError("torques must be finite")
            angles = phase[mask, None] * np.asarray(modes)[None, :]
            derivative = np.hstack((-np.sin(angles) * modes, np.cos(angles) * modes))
            torque_records.append((scan.label, derivative, (qt-bt)[mask], factor))
    matrix = np.vstack([(d - md) * fac for _, d, _, md, _, fac, _ in records])
    target = np.concatenate([(r - mr) * fac for _, _, r, _, mr, fac, _ in records])
    if torque_records:
        matrix = np.vstack([matrix, *[d * fac * torque_scale for _, d, _, fac in torque_records]])
        target = np.concatenate([target, *[r * fac * torque_scale for _, _, r, fac in torque_records]])
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=1.0e-12)
    if rank != 2 * len(modes):
        raise ValueError("multicontext scan does not identify all Fourier coefficients")
    count = len(modes)
    cosine, sine = coefficients[:count], coefficients[count:]
    gradient, quadratic, cubic, quartic = _local_derivatives(modes, cosine, sine, scale)
    offsets, rmses, retained, excluded = {}, {}, {}, {}
    all_errors = []
    for label, design, residual, md, mr, _, omitted in records:
        offsets[label] = float(mr - md @ coefficients)
        errors = design @ coefficients + offsets[label] - residual
        rmses[label] = float(np.sqrt(np.mean(errors**2)))
        retained[label], excluded[label] = len(errors), omitted
        all_errors.extend(errors)
    errors = np.asarray(all_errors)
    correction = ZaffTorsionFourierFit(
        harmonics=modes, constant=0.0,
        cosine_coefficients=tuple(float(v) for v in cosine),
        sine_coefficients=tuple(float(v) for v in sine),
        coordinate_scale_dq_dphi=scale,
        rmse_hartree=float(np.sqrt(np.mean(errors**2))),
        maximum_residual_hartree=float(np.max(np.abs(errors))),
        local_gradient=gradient, local_quadratic=quadratic,
        local_cubic=cubic, local_quartic=quartic,
    )
    torque_rmses = {label: float(np.sqrt(np.mean((d @ coefficients-r)**2)))
                    for label, d, r, _ in torque_records}
    return ZaffMultiContextTorsionFit(correction, offsets, rmses, retained, excluded, torque_rmses)


@dataclass(frozen=True)
class ZaffTorsionPairObservability:
    """Identifiability of a two-angle energy-and-gradient acquisition."""

    parameter_count: int
    rank: int
    nullity: int
    prediction_null_components: tuple[float, ...]
    recommended_phase_radian: tuple[float, float] | None
    augmented_rank: int | None

    @property
    def prediction_identified(self) -> bool:
        return all(value <= 1.0e-9 for value in self.prediction_null_components)


def _torsion_pair_design(phases: np.ndarray, origin: np.ndarray,
                         harmonics: tuple[int, ...], coupling_harmonics: tuple[int, ...],
                         maximum_coupling_order: int | None = None,
                         axis_harmonics: tuple[tuple[int, ...], tuple[int, ...]] | None = None):
    """Constant, additive Fourier terms and complete specified pair products."""
    delta = phases-origin
    columns = [np.ones(len(phases))]
    derivatives = [np.zeros((len(phases), 2))]
    factors = []
    for axis in (0, 1):
        local = []
        for n in (harmonics if axis_harmonics is None else axis_harmonics[axis]):
            angle = n*delta[:, axis]
            for value, derivative in ((np.cos(angle)-1., -n*np.sin(angle)),
                                      (np.sin(angle), n*np.cos(angle))):
                gradient = np.zeros((len(phases), 2)); gradient[:, axis] = derivative
                columns.append(value); derivatives.append(gradient)
                if n in coupling_harmonics:
                    local.append((n, value, gradient))
        factors.append(local)
    for nl, left, dl in factors[0]:
        for nr, right, dr in factors[1]:
            if maximum_coupling_order is not None and nl+nr > maximum_coupling_order:
                continue
            columns.append(left*right)
            derivatives.append(dl*right[:, None]+dr*left[:, None])
    return np.column_stack(columns), np.stack(derivatives, axis=2)


def audit_zaff_torsion_pair_observability(
    training_phases_radian: Sequence[Sequence[float]],
    *,
    reference_phases_radian: Sequence[float],
    prediction_phases_radian: Sequence[Sequence[float]] = (),
    candidate_phases_radian: Sequence[Sequence[float]] = (),
    harmonics: Sequence[int] = (1, 2, 3),
    coupling_harmonics: Sequence[int] = (1,),
    maximum_coupling_order: int | None = None,
    torque_scale_radian: float = 1.,
    axis_harmonics: Sequence[Sequence[int]] | None = None,
) -> ZaffTorsionPairObservability:
    """Audit sampled response before fitting or promoting coupled torsions.

    Use energy plus both angular derivatives at every training geometry. All
    sine/cosine pair products of the requested coupling harmonics are retained
    in the audit: silently discarding an unobserved product would impose an
    unjustified physical constraint. Prediction geometry never enters the
    training matrix or the candidate selection. Candidate selection maximizes
    response in the missing coefficient subspace and starts no QM calculation.
    """
    origin = np.asarray(reference_phases_radian, dtype=float)
    raw_modes, raw_mixed = tuple(harmonics), tuple(coupling_harmonics)
    modes = tuple(int(n) for n in raw_modes)
    mixed = tuple(int(n) for n in raw_mixed)
    if modes != raw_modes or mixed != raw_mixed:
        raise ValueError('Fourier harmonics must be integer-valued')
    scale = float(torque_scale_radian)
    if maximum_coupling_order is not None and (
            not isinstance(maximum_coupling_order, (int, np.integer)) or maximum_coupling_order < 2):
        raise ValueError('maximum coupled harmonic order must be an integer of at least two')
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError('reference must contain two finite torsional phases')
    if (not modes or len(set(modes)) != len(modes) or any(n < 1 for n in modes)
            or len(set(mixed)) != len(mixed) or not set(mixed).issubset(modes)):
        raise ValueError('Fourier harmonics must be unique positive integers; couplings must be included')
    axes = None
    if axis_harmonics is not None:
        axes = tuple(tuple(axis) for axis in axis_harmonics)
        if len(axes) != 2 or any(
                not axis or len(set(axis)) != len(axis)
                or any(not isinstance(n, (int, np.integer)) or n < 1 for n in axis)
                or not set(mixed).issubset(axis) for axis in axes):
            raise ValueError('each axis needs positive integer harmonics including the coupled harmonics')
        if set(modes) != set(axes[0]) | set(axes[1]):
            raise ValueError('harmonics must be the union of the two axis harmonic sets')
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('torque scale must be positive and finite')
    def phases(values, required=False):
        a = np.asarray(values, dtype=float)
        if not a.size and not required: return np.empty((0, 2))
        if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.all(np.isfinite(a)):
            raise ValueError('torsional phases must have shape (points, 2) and finite values')
        return a
    def blocks(a):
        e, g = _torsion_pair_design(a, origin, modes, mixed, maximum_coupling_order, axes)
        return np.concatenate((e[:, None, :], g*scale), axis=1)
    train = blocks(phases(training_phases_radian, True))
    matrix = train.reshape((-1, train.shape[-1]))
    _, singular, vh = np.linalg.svd(matrix, full_matrices=True)
    tolerance = singular[0]*1.e-12
    rank = int(np.count_nonzero(singular > tolerance))
    null = vh[rank:].T
    predictions = phases(prediction_phases_radian)
    visibility = ()
    if len(predictions):
        b = blocks(predictions)
        numerator = np.linalg.norm(b @ null, axis=(1, 2))
        denominator = np.maximum(1., np.linalg.norm(b, axis=(1, 2)))
        visibility = tuple(float(v) for v in numerator/denominator)
    candidates = phases(candidate_phases_radian)
    recommendation = None; augmented_rank = None
    if null.shape[1] and len(candidates):
        b = blocks(candidates)
        scores = np.linalg.norm(b @ null, axis=(1, 2))
        index = int(np.argmax(scores))
        augmented = np.vstack((matrix, b[index]))
        values = np.linalg.svd(augmented, compute_uv=False)
        augmented_rank = int(np.count_nonzero(values > values[0]*1.e-12))
        if augmented_rank > rank:
            recommendation = tuple(float(v) for v in candidates[index])
    return ZaffTorsionPairObservability(matrix.shape[1], rank, matrix.shape[1]-rank,
        visibility, recommendation, augmented_rank)


@dataclass(frozen=True)
class ZaffTorsionPairFit:
    reference_phases_radian: tuple[float, float]
    harmonics: tuple[int, ...]
    coupling_harmonics: tuple[int, ...]
    coefficients_hartree: tuple[float, ...]
    energy_zero_hartree: float
    energy_rmse_hartree: float
    angular_gradient_rmse_hartree_per_radian: tuple[float, float]
    design_condition_number: float
    maximum_coupling_order: int | None = None
    axis_harmonics: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def energy_and_angular_gradient(self, phases_radian: Sequence[Sequence[float]]):
        phases = np.asarray(phases_radian, dtype=float)
        if phases.ndim != 2 or phases.shape[1] != 2 or not np.all(np.isfinite(phases)):
            raise ValueError('torsional phases must have shape (points, 2) and finite values')
        e, g = _torsion_pair_design(phases, np.asarray(self.reference_phases_radian),
                                   self.harmonics, self.coupling_harmonics, self.maximum_coupling_order,
                                   self.axis_harmonics)
        c = np.asarray(self.coefficients_hartree)
        return self.energy_zero_hartree+e @ c, g @ c


def fit_zaff_torsion_pair_residual(
    phases_radian: Sequence[Sequence[float]],
    qm_energies_hartree: Sequence[float],
    baseline_energies_hartree: Sequence[float],
    qm_angular_gradients_hartree_per_radian: Sequence[Sequence[float]],
    baseline_angular_gradients_hartree_per_radian: Sequence[Sequence[float]],
    *,
    reference_phases_radian: Sequence[float],
    harmonics: Sequence[int] = (1, 2, 3),
    coupling_harmonics: Sequence[int] = (1,),
    maximum_coupling_order: int | None = None,
    torque_scale_radian: float = 1.,
    regularization: float = 0.,
    axis_harmonics: Sequence[Sequence[int]] | None = None,
) -> ZaffTorsionPairFit:
    """Fit the complete declared coupled periodic residual to E and both dE/dchi.

    Subtract the preceding total field once, with one shared energy zero. Both
    angular derivatives at every geometry enter the same least-squares problem.
    Regularization cannot replace observations: rank deficiency is rejected
    before any optional coefficient penalty is added. No validation geometry
    or molecule-specific rule enters this operation.
    """
    phase = np.asarray(phases_radian, dtype=float)
    origin = np.asarray(reference_phases_radian, dtype=float)
    modes, mixed = tuple(harmonics), tuple(coupling_harmonics)
    audit = audit_zaff_torsion_pair_observability(phase,
        reference_phases_radian=origin, harmonics=modes,
        coupling_harmonics=mixed, maximum_coupling_order=maximum_coupling_order,
        torque_scale_radian=torque_scale_radian, axis_harmonics=axis_harmonics)
    if audit.nullity:
        raise ValueError(f'coupled torsional response is unidentified: rank {audit.rank}/{audit.parameter_count}')
    e_qm, e_base = (np.asarray(x, dtype=float) for x in (qm_energies_hartree, baseline_energies_hartree))
    g_qm, g_base = (np.asarray(x, dtype=float) for x in (
        qm_angular_gradients_hartree_per_radian, baseline_angular_gradients_hartree_per_radian))
    if e_qm.shape != (len(phase),) or e_base.shape != e_qm.shape:
        raise ValueError('energies must have one finite value per torsional geometry')
    if g_qm.shape != phase.shape or g_base.shape != phase.shape:
        raise ValueError('angular gradients must match the two-phase geometry array')
    if not all(np.all(np.isfinite(x)) for x in (e_qm,e_base,g_qm,g_base)):
        raise ValueError('energies and angular gradients must be finite')
    if not np.isfinite(regularization) or regularization < 0.:
        raise ValueError('regularization must be finite and nonnegative')
    axes = None if axis_harmonics is None else tuple(tuple(axis) for axis in axis_harmonics)
    e, g = _torsion_pair_design(phase, origin, modes, mixed, maximum_coupling_order, axes)
    difference = e_qm-e_base
    zero = float(difference[0])
    scale = float(torque_scale_radian)
    matrix = np.concatenate((e[:,None,:],g*scale),axis=1).reshape((-1,e.shape[1]))
    target = np.column_stack((difference-zero,(g_qm-g_base)*scale)).reshape(-1)
    singular = np.linalg.svd(matrix,compute_uv=False)
    condition = float(singular[0]/singular[-1])
    if regularization:
        penalty = np.eye(e.shape[1])*np.sqrt(regularization);penalty[0,0]=0.
        matrix = np.vstack((matrix,penalty));target = np.r_[target,np.zeros(e.shape[1])]
    coefficient = np.linalg.lstsq(matrix,target,rcond=1.e-12)[0]
    e_error = e @ coefficient-(difference-zero)
    g_error = g @ coefficient-(g_qm-g_base)
    return ZaffTorsionPairFit(tuple(float(x) for x in origin),modes,mixed,
        tuple(float(x) for x in coefficient),zero,float(np.sqrt(np.mean(e_error**2))),
        tuple(float(x) for x in np.sqrt(np.mean(g_error**2,axis=0))),condition,maximum_coupling_order,axes)


@dataclass(frozen=True)
class ZaffTorsionPairSamplingPlan:
    initial_rank: int
    final_rank: int
    parameter_count: int
    selected_phases_radian: tuple[tuple[float, float], ...]

    @property
    def complete(self) -> bool:
        return self.final_rank == self.parameter_count


def select_zaff_torsion_pair_training_phases(
    training_phases_radian: Sequence[Sequence[float]],
    candidate_phases_radian: Sequence[Sequence[float]],
    *,
    reference_phases_radian: Sequence[float],
    maximum_additional_points: int,
    minimum_additional_points: int = 0,
    harmonics: Sequence[int] = (1, 2, 3),
    coupling_harmonics: Sequence[int] = (1,),
    maximum_coupling_order: int | None = None,
    torque_scale_radian: float = 1.,
) -> ZaffTorsionPairSamplingPlan:
    """Select a budgeted rank-completing design, without any QM target values.

    Greedy priority is rank, then the log product of nonzero singular values.
    The declared basis and angular scale are shared with the audit and fitter.
    Periodically equivalent duplicates are skipped. The operation only proposes
    geometries; an incomplete result cannot silently enlarge the point budget.
    A declared minimum can retain additional information after rank closure.
    """
    if not isinstance(maximum_additional_points, (int, np.integer)) or maximum_additional_points < 0:
        raise ValueError('additional point budget must be a nonnegative integer')
    if (not isinstance(minimum_additional_points, (int, np.integer))
            or not 0 <= minimum_additional_points <= maximum_additional_points):
        raise ValueError('minimum additional points must lie within the point budget')
    train = np.asarray(training_phases_radian, dtype=float)
    candidates = np.asarray(candidate_phases_radian, dtype=float)
    if candidates.size == 0: candidates = np.empty((0, 2))
    if candidates.ndim != 2 or candidates.shape[1] != 2 or not np.all(np.isfinite(candidates)):
        raise ValueError('candidate phases must have shape (points, 2) and finite values')
    report = audit_zaff_torsion_pair_observability(train,
        reference_phases_radian=reference_phases_radian, harmonics=harmonics,
        coupling_harmonics=coupling_harmonics, maximum_coupling_order=maximum_coupling_order,
        torque_scale_radian=torque_scale_radian)
    modes, mixed = tuple(harmonics), tuple(coupling_harmonics)
    origin = np.asarray(reference_phases_radian, dtype=float)
    def design(a):
        e, g = _torsion_pair_design(a, origin, modes, mixed, maximum_coupling_order)
        return np.concatenate((e[:,None,:],g*torque_scale_radian),axis=1)
    matrix = design(train).reshape((-1,report.parameter_count))
    selected = []; rank = report.rank
    remaining = []
    for candidate in candidates:
        previous = list(train)+remaining
        if any(np.linalg.norm(np.arctan2(np.sin(candidate-p),np.cos(candidate-p))) < 1.e-8 for p in previous):
            continue
        remaining.append(candidate)
    for _ in range(maximum_additional_points):
        if not remaining or (rank == report.parameter_count and len(selected) >= minimum_additional_points): break
        blocks = design(np.asarray(remaining))
        scores = []
        for block in blocks:
            values = np.linalg.svd(np.vstack((matrix,block)),compute_uv=False)
            positive = values > values[0]*1.e-12
            scores.append((int(positive.sum()),float(np.log(values[positive]).sum())))
        index = max(range(len(scores)),key=lambda i:scores[i])
        matrix = np.vstack((matrix,blocks[index]));rank = scores[index][0]
        selected.append(tuple(float(v) for v in remaining.pop(index)))
    return ZaffTorsionPairSamplingPlan(report.rank,rank,report.parameter_count,tuple(selected))


@dataclass(frozen=True)
class ZaffTorsionPairSelection:
    """Training-only selection; independent validation is still required."""
    fit: ZaffTorsionPairFit
    cross_validation_rmse_hartree: float
    candidates: tuple[dict, ...]
    selection_rule: str = 'fewest_coefficients_within_one_standard_error'


def select_zaff_torsion_pair_residual(
    phases_radian, qm_energies_hartree, baseline_energies_hartree,
    qm_angular_gradients_hartree_per_radian,
    baseline_angular_gradients_hartree_per_radian, *,
    reference_phases_radian,
    harmonic_candidates=((1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)),
    coupling_candidates=((), (1,)),
    torque_scale_radian=1., maximum_condition_number=1.e8,
    independent_axis_harmonics=True,
) -> ZaffTorsionPairSelection:
    """Reduce complete Fourier blocks using leave-one-geometry-out errors.

    Energies and both angular derivatives of a geometry stay in the same fold.
    Every fold must identify the entire candidate basis without a ridge penalty.
    Errors use the fitter's declared angular scale. Among models within one
    standard error of the best mean squared error, retain the fewest coefficients.
    No validation geometries or properties are accepted by this interface.
    Apply the physical energy window before calling this function.
    Independent-axis selection allows chemically distinct rotors to retain
    different harmonic supports, with the same rank and grouped-fold checks.
    """
    if not np.isfinite(maximum_condition_number) or maximum_condition_number < 1.:
        raise ValueError('maximum condition number must be finite and at least one')
    phase = np.asarray(phases_radian, dtype=float)
    eq, eb, gq, gb = (np.asarray(x, dtype=float) for x in (
        qm_energies_hartree, baseline_energies_hartree,
        qm_angular_gradients_hartree_per_radian,
        baseline_angular_gradients_hartree_per_radian))
    if len(phase) < 3:
        raise ValueError('at least three training geometries are required')
    reports = []; fitted = []
    harmonic_candidates = tuple(tuple(mode) for mode in harmonic_candidates)
    axes_candidates = [(mode, mode) for mode in harmonic_candidates]
    if independent_axis_harmonics:
        axes_candidates.extend((left, right) for left in harmonic_candidates
                               for right in harmonic_candidates if left != right)
    for axes in axes_candidates:
        modes = tuple(sorted(set(axes[0]) | set(axes[1])))
        for mixed in coupling_candidates:
            if not all(set(mixed).issubset(axis) for axis in axes):
                continue
            report = dict(harmonics=tuple(modes), coupling_harmonics=tuple(mixed),
                          axis_harmonics=axes)
            kwargs = dict(reference_phases_radian=reference_phases_radian,
                harmonics=modes, coupling_harmonics=mixed,
                torque_scale_radian=torque_scale_radian,
                axis_harmonics=axes if independent_axis_harmonics else None)
            losses = []; fold_errors = []
            try:
                full = fit_zaff_torsion_pair_residual(phase,eq,eb,gq,gb,**kwargs)
                conditions = [full.design_condition_number]
                for j in range(len(phase)):
                    mask = np.arange(len(phase)) != j
                    fit = fit_zaff_torsion_pair_residual(
                        phase[mask],eq[mask],eb[mask],gq[mask],gb[mask],**kwargs)
                    conditions.append(fit.design_condition_number)
                    e,g = fit.energy_and_angular_gradient(phase[j:j+1])
                    residual = np.r_[e[0]-(eq[j]-eb[j]),
                        (g[0]-(gq[j]-gb[j]))*torque_scale_radian]
                    fold_errors.append(residual)
                    losses.append(float(np.mean(residual**2)))
                if max(conditions) > maximum_condition_number:
                    raise ValueError('candidate exceeds maximum condition number')
            except ValueError as exc:
                report.update(eligible=False,reason=str(exc))
                reports.append(report)
                continue
            mean = float(np.mean(losses))
            se = float(np.std(losses,ddof=1)/np.sqrt(len(losses)))
            report.update(eligible=True,parameter_count=len(full.coefficients_hartree),
                cross_validation_mse_hartree_squared=mean,
                standard_error_mse_hartree_squared=se,
                maximum_fold_condition_number=max(conditions),
                cross_validation_energy_rmse_hartree=float(np.sqrt(np.mean(np.asarray(fold_errors)[:,0]**2))),
                cross_validation_angular_gradient_rmse_hartree_per_radian=tuple(
                    float(x) for x in np.sqrt(np.mean(np.asarray(fold_errors)[:,1:]**2,axis=0))/torque_scale_radian))
            reports.append(report); fitted.append((report,full))
    if not fitted:
        raise ValueError('no Fourier candidate is identifiable in every training fold')
    best,_ = min(fitted,key=lambda x:x[0]['cross_validation_mse_hartree_squared'])
    # Exactly representable data leave roundoff-sized residuals. Their relative
    # ordering must not force extra Fourier terms into an otherwise exact fit.
    response_scale = max(float(np.max(np.abs((eq-eb)-(eq-eb)[0]))),
                         float(np.max(np.abs(gq-gb)))*torque_scale_radian,
                         np.finfo(float).tiny)
    roundoff_mse = (64.*np.finfo(float).eps*response_scale)**2
    threshold = (best['cross_validation_mse_hartree_squared']
                 + best['standard_error_mse_hartree_squared'] + roundoff_mse)
    eligible = [x for x in fitted if x[0]['cross_validation_mse_hartree_squared'] <= threshold]
    chosen,fit = min(eligible,key=lambda x:(x[0]['parameter_count'],x[0]['cross_validation_mse_hartree_squared']))
    chosen['selected'] = True
    return ZaffTorsionPairSelection(fit,
        float(np.sqrt(chosen['cross_validation_mse_hartree_squared'])),tuple(reports))
