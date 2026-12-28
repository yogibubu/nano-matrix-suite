"""Versioned, fail-closed certification of ZAFF level promotions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

from .protocol import ZaffFieldLevel


ZAFF_PROMOTION_CERTIFICATION_SCHEMA = "matrix.architect.zaff_promotion_certification.v1"


@dataclass(frozen=True)
class ZaffPromotionThresholds:
    stationarity_max_hartree_per_bohr: float = 1.0e-8
    zaff1_frequency_rms_cm: float = 25.0
    zaff1_minimum_mode_overlap: float = 0.80
    zaff2_hessian_relative_error: float = 1.0e-8
    zaff2_frequency_rms_cm: float = 0.10
    zaff2_minimum_mode_overlap: float = 0.999
    maximum_condition_number: float = 1.0e12
    minimum_independent_validation_points: int = 1


@dataclass(frozen=True)
class ZaffPromotionCertificate:
    source_level: ZaffFieldLevel
    target_level: ZaffFieldLevel
    passed: bool
    diagnostics: Mapping[str, Any]
    thresholds: ZaffPromotionThresholds
    failures: tuple[str, ...]
    schema: str = ZAFF_PROMOTION_CERTIFICATION_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_level": self.source_level.value,
            "target_level": self.target_level.value,
            "passed": self.passed,
            "diagnostics": dict(self.diagnostics),
            "thresholds": asdict(self.thresholds),
            "failures": list(self.failures),
        }


def certify_zaff_promotion(
    source_level: ZaffFieldLevel | str,
    target_level: ZaffFieldLevel | str,
    diagnostics: Mapping[str, Any],
    *,
    thresholds: ZaffPromotionThresholds | None = None,
    observable_certificate: Mapping[str, Any] | None = None,
) -> ZaffPromotionCertificate:
    """Certify exactly one adjacent ZAFF promotion from explicit diagnostics."""

    source = _level(source_level)
    target = _level(target_level)
    levels = tuple(ZaffFieldLevel)
    if levels.index(target) != levels.index(source) + 1:
        raise ValueError("ZAFF certification requires one adjacent level promotion")
    limits = thresholds or ZaffPromotionThresholds()
    values = dict(diagnostics)
    failures: list[str] = []

    _require_true(values, "asymptotically_correct", failures)
    _require_true(values, "compact_support_c4", failures)
    condition = _finite(values, "condition_number", failures)
    if condition is not None and condition > limits.maximum_condition_number:
        failures.append("condition_number")

    if target is not ZaffFieldLevel.ZERO:
        gradient = _finite(values, "gradient_max_hartree_per_bohr", failures)
        if gradient is not None and gradient > limits.stationarity_max_hartree_per_bohr:
            failures.append("gradient_max_hartree_per_bohr")

    if target is ZaffFieldLevel.ONE:
        _upper(values, "frequency_rms_cm", limits.zaff1_frequency_rms_cm, failures)
        _lower(values, "minimum_mode_overlap", limits.zaff1_minimum_mode_overlap, failures)
        _require_true(values, "pareto_selected", failures)
    elif target is ZaffFieldLevel.TWO:
        _upper(values, "hessian_relative_error", limits.zaff2_hessian_relative_error, failures)
        _upper(values, "frequency_rms_cm", limits.zaff2_frequency_rms_cm, failures)
        _lower(values, "minimum_mode_overlap", limits.zaff2_minimum_mode_overlap, failures)
        _require_zero(values, "imaginary_mode_mismatch_count", failures)
        _require_pruning_report(values, failures)
    elif target is ZaffFieldLevel.THREE:
        _require_true(values, "zaff2_parent_immutable", failures)
        _require_true(values, "lam_valleys_complete", failures)
        _minimum_count(values, "independent_validation_points", limits, failures)
        _require_pruning_report(values, failures)
        _require_spectroscopic_coverage(values, failures)
        _require_observable_certificate(observable_certificate, values, failures)
    elif target is ZaffFieldLevel.FOUR:
        _require_true(values, "zaff3_parent_immutable", failures)
        _require_true(values, "observed_rank_complete", failures)
        _minimum_count(values, "independent_validation_points", limits, failures)
        _require_pruning_report(values, failures)
        _require_observable_certificate(observable_certificate, values, failures)

    return ZaffPromotionCertificate(
        source, target, not failures, values, limits, tuple(dict.fromkeys(failures))
    )


def require_zaff_promotion(certificate: ZaffPromotionCertificate) -> None:
    """Reject use of an uncertified promoted field."""

    if not certificate.passed:
        raise ValueError(
            f"{certificate.target_level.value} promotion failed: "
            + ", ".join(certificate.failures)
        )


def _level(value: ZaffFieldLevel | str) -> ZaffFieldLevel:
    if isinstance(value, ZaffFieldLevel):
        return value
    text = str(value).strip().upper().replace("ZAFF-FAST", "ZAFF0").replace("FAST", "ZAFF0")
    if text.startswith("Z") and not text.startswith("ZAFF"):
        text = "ZAFF" + text[1:]
    return ZaffFieldLevel(text)


def _finite(values: Mapping[str, Any], key: str, failures: list[str]) -> float | None:
    try:
        value = float(values[key])
    except (KeyError, TypeError, ValueError):
        failures.append(key)
        return None
    if not math.isfinite(value):
        failures.append(key)
        return None
    return value


def _upper(values, key, limit, failures):
    value = _finite(values, key, failures)
    if value is not None and value > limit:
        failures.append(key)


def _lower(values, key, limit, failures):
    value = _finite(values, key, failures)
    if value is not None and value < limit:
        failures.append(key)


def _require_true(values, key, failures):
    if values.get(key) is not True:
        failures.append(key)


def _require_zero(values, key, failures):
    value = _finite(values, key, failures)
    if value is not None and value != 0.0:
        failures.append(key)


def _minimum_count(values, key, limits, failures):
    value = _finite(values, key, failures)
    if value is not None and value < limits.minimum_independent_validation_points:
        failures.append(key)


def _require_pruning_report(values, failures):
    report = values.get("pruning_report")
    if (
        not isinstance(report, Mapping)
        or report.get("schema") != "matrix.architect.zaff_pruning.v1"
        or report.get("passed") is not True
    ):
        failures.append("pruning_report")


def _require_spectroscopic_coverage(values, failures):
    report = values.get("spectroscopic_coverage")
    if (
        not isinstance(report, Mapping)
        or report.get("schema")
        not in {"matrix.architect.zaff_spectroscopic_coverage.v1", "matrix.architect.zaff_spectroscopic_coverage.v2"}
        or (report.get("schema").endswith(".v2") and report.get("quartic_convention")!="displaced_hessian_iijk")
        or report.get("passed") is not True
    ):
        failures.append("spectroscopic_coverage")


def _require_observable_certificate(certificate, values, failures):
    if (
        not isinstance(certificate, Mapping)
        or certificate.get("schema")
        != "matrix.architect.zaff_observable_certificate.v1"
        or certificate.get("passed") is not True
    ):
        failures.append("observable_certificate")
        return
    values["observable_certificate"] = dict(certificate)


__all__ = [
    "ZAFF_PROMOTION_CERTIFICATION_SCHEMA",
    "ZaffPromotionCertificate",
    "ZaffPromotionThresholds",
    "certify_zaff_promotion",
    "require_zaff_promotion",
]
