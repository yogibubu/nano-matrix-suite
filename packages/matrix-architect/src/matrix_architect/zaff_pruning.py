"""Chemistry-first pruning with posterior spectral and holdout certification."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

import numpy as np

from matrix_qm.surface_fit import (
    ArchitectLinearFitProblem,
    ArchitectLinearFitResult,
    fit_architect_linear_surface,
)


ZAFF_PRUNING_SCHEMA = "matrix.architect.zaff_pruning.v1"
ZAFF_SPECTROSCOPIC_PRUNING_SCHEMA = (
    "matrix.architect.zaff_spectroscopic_pruning.v1"
)
ZAFF_SPECTROSCOPIC_COVERAGE_SCHEMA = (
    "matrix.architect.zaff_spectroscopic_coverage.v1"
)


@dataclass(frozen=True)
class ZaffPruningPolicy:
    maximum_stiffness_ratio: float = 25.0
    minimum_x_matrix_impact_cm: float = 0.05
    posterior_rescue_x_matrix_impact_cm: float = 0.20
    maximum_holdout_energy_rmse_kj_mol: float = 0.10
    maximum_holdout_frequency_error_cm: float = 1.0
    maximum_holdout_intensity_relative_error: float = 0.02


@dataclass(frozen=True)
class ZaffPruningCandidate:
    identifier: str
    catalog_allowed: bool
    stiffness_ratio: float
    x_matrix_impact_cm: float
    holdout_energy_delta_kj_mol: Sequence[float] = ()
    holdout_frequency_delta_cm: Sequence[float] = ()
    holdout_intensity_relative_delta: Sequence[float] = ()
    mandatory: bool = False
    metadata: Mapping[str, object] | None = None


@dataclass(frozen=True)
class ZaffPruningReport:
    retained: tuple[str, ...]
    rejected: tuple[str, ...]
    rescued_by_spectrum: tuple[str, ...]
    metrics: Mapping[str, float]
    passed: bool
    policy: ZaffPruningPolicy
    schema: str = ZAFF_PRUNING_SCHEMA

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "retained": list(self.retained),
            "rejected": list(self.rejected),
            "rescued_by_spectrum": list(self.rescued_by_spectrum),
            "metrics": dict(self.metrics),
            "passed": self.passed,
            "policy": self.policy.__dict__,
        }


@dataclass(frozen=True)
class ZaffPrunedFitResult:
    """Operational ZAFF fit after certified coefficient pruning."""

    fit: ArchitectLinearFitResult
    pruning_report: ZaffPruningReport

    def to_dict(self) -> dict[str, object]:
        return {
            "fit": self.fit.to_dict(),
            "pruning_report": self.pruning_report.to_dict(),
        }


@dataclass(frozen=True)
class ZaffSpectroscopicPruningPolicy:
    """General sparse-QFF selection followed by an observable gate.

    The score is the largest isolated contribution of one term to a
    fundamental or an element of the VPT2 ``x`` matrix.  Exact resonance
    records supplied by the vibrational solver override the numerical
    threshold.  The policy deliberately separates selection from validation:
    the retained field is promoted only after its complete fundamentals have
    been compared with the unpruned field.
    """

    minimum_cubic_impact_cm: float = 0.005
    minimum_quartic_impact_cm: float = 0.5
    maximum_stiffness_ratio: float = 25.0
    maximum_fundamental_change_cm: float = 1.0
    maximum_rms_fundamental_change_cm: float = 0.5


@dataclass(frozen=True)
class ZaffSpectroscopicTerm:
    identifier: str
    order: int
    mode_indices: tuple[int, ...]
    isolated_impact_cm: float
    diagonal: bool = False
    active_resonance: bool = False
    targeted_rescue: bool = False
    catalog_allowed: bool = True
    stiffness_ratio: float = 1.0


@dataclass(frozen=True)
class ZaffSpectroscopicPruningReport:
    retained: tuple[str, ...]
    rejected: tuple[str, ...]
    protected_resonances: tuple[str, ...]
    targeted_rescues: tuple[str, ...]
    rejected_by_prior: tuple[str, ...]
    maximum_fundamental_change_cm: float
    rms_fundamental_change_cm: float
    passed: bool
    policy: ZaffSpectroscopicPruningPolicy
    schema: str = ZAFF_SPECTROSCOPIC_PRUNING_SCHEMA

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "retained": list(self.retained),
            "rejected": list(self.rejected),
            "protected_resonances": list(self.protected_resonances),
            "targeted_rescues": list(self.targeted_rescues),
            "rejected_by_prior": list(self.rejected_by_prior),
            "maximum_fundamental_change_cm": self.maximum_fundamental_change_cm,
            "rms_fundamental_change_cm": self.rms_fundamental_change_cm,
            "passed": self.passed,
            "policy": self.policy.__dict__,
        }


@dataclass(frozen=True)
class ZaffSpectroscopicCoverageReport:
    """Fail-closed derivative coverage required by spectroscopic ZAFF3."""

    mode_count: int
    expected_cubic_count: int
    observed_cubic_count: int
    expected_semidiagonal_quartic_count: int
    observed_semidiagonal_quartic_count: int
    parameter_count: int
    fit_rank: int
    missing_cubic: tuple[tuple[int, int, int], ...]
    missing_semidiagonal_quartic: tuple[tuple[int, int, int, int], ...]
    passed: bool
    schema: str = ZAFF_SPECTROSCOPIC_COVERAGE_SCHEMA
    quartic_convention: str = "two_mode_legacy"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "mode_count": self.mode_count,
            "expected_cubic_count": self.expected_cubic_count,
            "observed_cubic_count": self.observed_cubic_count,
            "quartic_convention": self.quartic_convention,
            "expected_semidiagonal_quartic_count": self.expected_semidiagonal_quartic_count,
            "observed_semidiagonal_quartic_count": self.observed_semidiagonal_quartic_count,
            "parameter_count": self.parameter_count,
            "fit_rank": self.fit_rank,
            "missing_cubic": [list(item) for item in self.missing_cubic],
            "missing_semidiagonal_quartic": [
                list(item) for item in self.missing_semidiagonal_quartic
            ],
            "passed": self.passed,
        }


def certify_zaff3_spectroscopic_coverage(
    mode_count: int,
    *,
    cubic_indices: Sequence[Sequence[int]],
    quartic_indices: Sequence[Sequence[int]],
    fit_rank: int | None = None,
    parameter_count: int | None = None,
    quartic_convention: str = "two_mode_legacy",
) -> ZaffSpectroscopicCoverageReport:
    """Require complete F3 and semidiagonal F4 before ZAFF3 promotion.

    Cubics contain every canonical ``i <= j <= k`` derivative.  The Gaussian
    and TRINITY semidiagonal quartic convention contains every canonical
    four-index derivative involving one or two distinct modes: ``iiii``,
    ``iiij``/``ijjj`` and ``iijj``.  A rank-deficient fitted representation
    fails even when its serialized index lists are complete.  The supplied
    ``quartic_convention='displaced_hessian_iijk'`` instead requires all
    quartics with a repeated index, including three distinct indices as
    supplied by full Hessians displaced along every axis. It emits schema v2.
    The legacy default remains explicit for existing immutable protocols.
    Neither convention counts primitive factors; indices belong to the
    declared derivative coordinate space. The supplied
    index lists describe acquisition coverage, so analytically or
    symmetry-zero coefficients must be included explicitly rather than
    omitted as they would be in a sparse numerical tensor.
    """

    if quartic_convention not in {'two_mode_legacy','displaced_hessian_iijk'}:
        raise ValueError('Explicit recognized quartic coverage convention required')
    n = int(mode_count)
    if n < 1:
        raise ValueError("spectroscopic coverage requires a positive mode count")

    def canonical(values: Sequence[int], order: int) -> tuple[int, ...]:
        item = tuple(sorted(int(value) for value in values))
        if len(item) != order or any(value < 0 or value >= n for value in item):
            raise ValueError("spectroscopic derivative index is outside the mode space")
        return item

    observed_cubic = {canonical(item, 3) for item in cubic_indices}
    observed_quartic = {canonical(item, 4) for item in quartic_indices}
    expected_cubic = {
        (i, j, k) for i in range(n) for j in range(i, n) for k in range(j, n)
    }
    expected_quartic = {
        (i, j, k, l)
        for i in range(n)
        for j in range(i, n)
        for k in range(j, n)
        for l in range(k, n)
        if len({i, j, k, l}) <= (2 if quartic_convention=="two_mode_legacy" else 3)
    }
    unexpected_quartic = observed_quartic - {
        (i, j, k, l)
        for i in range(n)
        for j in range(i, n)
        for k in range(j, n)
        for l in range(k, n)
    }
    if unexpected_quartic:
        raise ValueError("invalid quartic derivative indices")
    parameters = int(
        parameter_count
        if parameter_count is not None
        else len(expected_cubic) + len(expected_quartic)
    )
    rank = parameters if fit_rank is None else int(fit_rank)
    if parameters < 1 or rank < 0 or rank > parameters:
        raise ValueError("spectroscopic coverage rank is invalid")
    missing_cubic = tuple(sorted(expected_cubic - observed_cubic))
    missing_quartic = tuple(sorted(expected_quartic - observed_quartic))
    passed = not missing_cubic and not missing_quartic and rank == parameters
    return ZaffSpectroscopicCoverageReport(
        mode_count=n,
        expected_cubic_count=len(expected_cubic),
        observed_cubic_count=len(observed_cubic & expected_cubic),
        expected_semidiagonal_quartic_count=len(expected_quartic),
        observed_semidiagonal_quartic_count=len(observed_quartic & expected_quartic),
        parameter_count=parameters,
        fit_rank=rank,
        missing_cubic=missing_cubic,
        missing_semidiagonal_quartic=missing_quartic,
        quartic_convention=quartic_convention,
        schema=(ZAFF_SPECTROSCOPIC_COVERAGE_SCHEMA if quartic_convention=="two_mode_legacy" else "matrix.architect.zaff_spectroscopic_coverage.v2"),
        passed=passed,
    )


def prune_zaff_spectroscopic_terms(
    terms: Sequence[ZaffSpectroscopicTerm],
    *,
    fundamental_changes_cm: Sequence[float],
    policy: ZaffSpectroscopicPruningPolicy | None = None,
) -> ZaffSpectroscopicPruningReport:
    """Select cubic/quartic terms and certify the complete reduced spectrum.

    ``fundamental_changes_cm`` must come from one evaluation of the complete
    retained field against the unpruned field.  Isolated scores are used only
    for proposing sparsity; they are never substituted for this final coupled
    observable check.
    """

    limits = policy or ZaffSpectroscopicPruningPolicy()
    changes = np.asarray(fundamental_changes_cm, dtype=float)
    if changes.ndim != 1 or np.any(~np.isfinite(changes)):
        raise ValueError("fundamental changes must be one finite vector")
    identifiers: set[str] = set()
    retained: list[str] = []
    rejected: list[str] = []
    resonances: list[str] = []
    rescues: list[str] = []
    prior_rejected: list[str] = []
    for term in terms:
        if not term.identifier or term.identifier in identifiers:
            raise ValueError("spectroscopic pruning terms require unique identifiers")
        identifiers.add(term.identifier)
        if term.order not in {3, 4} or len(term.mode_indices) != term.order:
            raise ValueError("spectroscopic terms must be cubic or quartic")
        if (
            not math.isfinite(float(term.isolated_impact_cm))
            or float(term.isolated_impact_cm) < 0.0
            or not math.isfinite(float(term.stiffness_ratio))
            or float(term.stiffness_ratio) < 1.0
        ):
            raise ValueError("spectroscopic impact and stiffness ratio are invalid")
        threshold = (
            limits.minimum_cubic_impact_cm
            if term.order == 3
            else limits.minimum_quartic_impact_cm
        )
        prior_allowed = (
            term.catalog_allowed
            and term.stiffness_ratio <= limits.maximum_stiffness_ratio
        )
        protected = (
            term.diagonal
            or term.active_resonance
            or term.targeted_rescue
        )
        keep = protected or (prior_allowed and term.isolated_impact_cm >= threshold)
        (retained if keep else rejected).append(term.identifier)
        if not prior_allowed and not protected:
            prior_rejected.append(term.identifier)
        if term.active_resonance:
            resonances.append(term.identifier)
        if term.targeted_rescue:
            rescues.append(term.identifier)
    maximum = _max_abs(changes)
    rms = _rmse(changes)
    passed = (
        maximum <= limits.maximum_fundamental_change_cm
        and rms <= limits.maximum_rms_fundamental_change_cm
    )
    return ZaffSpectroscopicPruningReport(
        retained=tuple(retained),
        rejected=tuple(rejected),
        protected_resonances=tuple(resonances),
        targeted_rescues=tuple(rescues),
        rejected_by_prior=tuple(prior_rejected),
        maximum_fundamental_change_cm=maximum,
        rms_fundamental_change_cm=rms,
        passed=passed,
        policy=limits,
    )


def prune_zaff_terms(
    candidates: Sequence[ZaffPruningCandidate],
    *,
    policy: ZaffPruningPolicy | None = None,
) -> ZaffPruningReport:
    """Apply the chemical catalog, spectral impact, then independent holdouts.

    Catalog-forbidden or strongly scale-separated terms are rejected a priori,
    unless their posterior contribution to the VPT2 ``x`` matrix exceeds the
    explicit rescue threshold.  The sum of every rejected term is then tested
    on independent energies, frequencies, and intensities.
    """

    limits = policy or ZaffPruningPolicy()
    retained: list[str] = []
    rejected: list[str] = []
    rescued: list[str] = []
    rejected_candidates: list[ZaffPruningCandidate] = []
    identifiers: set[str] = set()
    for candidate in candidates:
        if not candidate.identifier or candidate.identifier in identifiers:
            raise ValueError("ZAFF pruning candidates require unique identifiers")
        identifiers.add(candidate.identifier)
        values = (candidate.stiffness_ratio, candidate.x_matrix_impact_cm)
        if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in values):
            raise ValueError("ZAFF pruning scores must be finite and non-negative")
        prior_allowed = (
            candidate.catalog_allowed
            and candidate.stiffness_ratio <= limits.maximum_stiffness_ratio
        )
        posterior_required = (
            candidate.x_matrix_impact_cm >= limits.minimum_x_matrix_impact_cm
        )
        rescue = (
            not prior_allowed
            and candidate.x_matrix_impact_cm
            >= limits.posterior_rescue_x_matrix_impact_cm
        )
        if candidate.mandatory or (prior_allowed and posterior_required) or rescue:
            retained.append(candidate.identifier)
            if rescue:
                rescued.append(candidate.identifier)
        else:
            rejected.append(candidate.identifier)
            rejected_candidates.append(candidate)

    energy = _sum_effects(rejected_candidates, "holdout_energy_delta_kj_mol")
    frequency = _sum_effects(rejected_candidates, "holdout_frequency_delta_cm")
    intensity = _sum_effects(
        rejected_candidates, "holdout_intensity_relative_delta"
    )
    metrics = {
        "holdout_energy_rmse_kj_mol": _rmse(energy),
        "holdout_frequency_max_abs_cm": _max_abs(frequency),
        "holdout_intensity_max_relative_error": _max_abs(intensity),
    }
    passed = (
        metrics["holdout_energy_rmse_kj_mol"]
        <= limits.maximum_holdout_energy_rmse_kj_mol
        and metrics["holdout_frequency_max_abs_cm"]
        <= limits.maximum_holdout_frequency_error_cm
        and metrics["holdout_intensity_max_relative_error"]
        <= limits.maximum_holdout_intensity_relative_error
    )
    return ZaffPruningReport(
        tuple(retained), tuple(rejected), tuple(rescued), metrics, passed, limits
    )


def fit_pruned_zaff_surface(
    problem: ArchitectLinearFitProblem,
    candidates: Sequence[ZaffPruningCandidate],
    *,
    policy: ZaffPruningPolicy | None = None,
) -> ZaffPrunedFitResult:
    """Prune named ZAFF coefficients, refit, and serialize the same report.

    Every variable coefficient must have one pruning candidate.  Rejected
    coefficients are fixed to zero in the original constrained problem, so the
    operational fit and the promotion evidence cannot diverge.  A failed
    independent holdout audit aborts before a reduced field is produced.
    """

    report = prune_zaff_terms(candidates, policy=policy)
    if not report.passed:
        raise ValueError("ZAFF pruning failed the independent holdout gate")
    by_identifier = {item.identifier: item for item in candidates}
    variable = set(problem.coefficient_labels) - set(problem.fixed_coefficients)
    if set(by_identifier) != variable:
        missing = sorted(variable - set(by_identifier))
        extra = sorted(set(by_identifier) - variable)
        raise ValueError(
            f"ZAFF pruning evidence must cover every variable coefficient; "
            f"missing={missing}, extra={extra}"
        )
    fixed = dict(problem.fixed_coefficients)
    fixed.update({identifier: 0.0 for identifier in report.rejected})
    metadata = dict(problem.metadata)
    metadata["zaff_pruning"] = report.to_dict()
    reduced = replace(problem, fixed_coefficients=fixed, metadata=metadata)
    fitted = fit_architect_linear_surface(reduced)
    fitted = replace(fitted, metadata={**dict(fitted.metadata), "zaff_pruning": report.to_dict()})
    return ZaffPrunedFitResult(fitted, report)


def _sum_effects(
    candidates: Sequence[ZaffPruningCandidate], attribute: str
) -> np.ndarray:
    arrays = [np.asarray(getattr(item, attribute), dtype=float) for item in candidates]
    nonempty = [array for array in arrays if array.size]
    if not nonempty:
        return np.zeros(0)
    shape = nonempty[0].shape
    if any(array.shape != shape or np.any(~np.isfinite(array)) for array in nonempty):
        raise ValueError("ZAFF pruning holdout arrays must be finite and shape-compatible")
    return np.sum(nonempty, axis=0)


def _rmse(values: np.ndarray) -> float:
    return 0.0 if not values.size else float(np.sqrt(np.mean(values * values)))


def _max_abs(values: np.ndarray) -> float:
    return 0.0 if not values.size else float(np.max(np.abs(values)))


__all__ = [
    "ZAFF_PRUNING_SCHEMA",
    "ZAFF_SPECTROSCOPIC_PRUNING_SCHEMA",
    "ZAFF_SPECTROSCOPIC_COVERAGE_SCHEMA",
    "ZaffPruningCandidate",
    "ZaffPruningPolicy",
    "ZaffPruningReport",
    "ZaffPrunedFitResult",
    "ZaffSpectroscopicPruningPolicy",
    "ZaffSpectroscopicPruningReport",
    "ZaffSpectroscopicCoverageReport",
    "ZaffSpectroscopicTerm",
    "fit_pruned_zaff_surface",
    "certify_zaff3_spectroscopic_coverage",
    "prune_zaff_terms",
    "prune_zaff_spectroscopic_terms",
]
