"""Certification of ZAFF fields against the observables they are built to predict."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import numpy as np


ZAFF_OBSERVABLE_CERTIFICATE_SCHEMA = (
    "matrix.architect.zaff_observable_certificate.v1"
)


@dataclass(frozen=True)
class ZaffObservableThresholds:
    geometry_rms_angstrom: float = 0.003
    geometry_max_angstrom: float = 0.010
    frequency_rms_cm: float = 3.0
    frequency_max_cm: float = 10.0
    minimum_mode_subspace_overlap: float = 0.80
    x_matrix_rms_cm: float = 1.0
    fundamental_rms_cm: float = 5.0
    fundamental_max_cm: float | None = None
    barrier_error_kj_mol: float = 1.0
    path_curvature_relative_rmse: float = 0.05


@dataclass(frozen=True)
class ZaffObservableCertificate:
    purpose: str
    metrics: Mapping[str, float]
    thresholds: ZaffObservableThresholds
    required_metrics: tuple[str, ...]
    failures: tuple[str, ...]
    passed: bool
    schema: str = ZAFF_OBSERVABLE_CERTIFICATE_SCHEMA
    protocol_id: str = ""
    protocol_sha256: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "purpose": self.purpose,
            "protocol_id": self.protocol_id,
            "protocol_sha256": self.protocol_sha256,
            "metrics": dict(self.metrics),
            "thresholds": asdict(self.thresholds),
            "required_metrics": list(self.required_metrics),
            "failures": list(self.failures),
            "passed": self.passed,
        }


_PURPOSE_METRICS = {
    "geometry": ("geometry_rms_angstrom", "geometry_max_angstrom"),
    "harmonic": (
        "geometry_rms_angstrom",
        "frequency_rms_cm",
        "frequency_max_cm",
        "minimum_mode_subspace_overlap",
    ),
    "spectroscopy": (
        "geometry_rms_angstrom",
        "frequency_rms_cm",
        "minimum_mode_subspace_overlap",
        "x_matrix_rms_cm",
        "fundamental_rms_cm",
    ),
    "kinetics": (
        "geometry_rms_angstrom",
        "frequency_rms_cm",
        "minimum_mode_subspace_overlap",
        "barrier_error_kj_mol",
        "path_curvature_relative_rmse",
    ),
}


def certify_zaff_observables(
    *,
    purpose: str,
    reference_geometry_angstrom=None,
    predicted_geometry_angstrom=None,
    reference_frequencies_cm=None,
    predicted_frequencies_cm=None,
    reference_modes=None,
    predicted_modes=None,
    mode_subspaces: Sequence[Sequence[int]] | None = None,
    reference_x_matrix_cm=None,
    predicted_x_matrix_cm=None,
    reference_fundamentals_cm=None,
    predicted_fundamentals_cm=None,
    reference_barrier_kj_mol: float | None = None,
    predicted_barrier_kj_mol: float | None = None,
    reference_path_curvatures=None,
    predicted_path_curvatures=None,
    thresholds: ZaffObservableThresholds | None = None,
    protocol_id: str | None = None,
) -> ZaffObservableCertificate:
    """Certify a field in the observable space relevant to its intended use.

    Frequencies and modes must already use the same physical state assignment.
    Degenerate or resonantly transported modes are compared as subspaces through
    singular values, making the result invariant to rotations inside each block.
    """

    kind = str(purpose).strip().lower()
    if kind not in _PURPOSE_METRICS:
        raise ValueError(f"unsupported ZAFF certification purpose: {purpose!r}")
    protocol_hash=''
    if protocol_id is not None:
        if thresholds is not None:raise ValueError('Specify one threshold authority, not both a protocol and thresholds')
        from .primitive_acquisition import load_primitive_spectroscopy_protocol
        record=load_primitive_spectroscopy_protocol(version=2)
        if record['protocol']['id']!=protocol_id or kind!='spectroscopy':raise ValueError('Unsupported reconstruction protocol/purpose')
        profile=record['protocol']['threshold_policy']['reconstruction_profile']
        thresholds=ZaffObservableThresholds(fundamental_rms_cm=profile['fundamental_rms_cm'],
            fundamental_max_cm=profile['fundamental_max_cm'],x_matrix_rms_cm=profile['x_matrix_rms_cm'])
        protocol_hash=record['sha256']
    limits = thresholds or ZaffObservableThresholds()
    metrics: dict[str, float] = {}

    if reference_geometry_angstrom is not None or predicted_geometry_angstrom is not None:
        delta = _paired_difference(
            predicted_geometry_angstrom, reference_geometry_angstrom, "geometry"
        )
        atom_norms = np.linalg.norm(delta.reshape(-1, 3), axis=1)
        metrics["geometry_rms_angstrom"] = float(np.sqrt(np.mean(atom_norms**2)))
        metrics["geometry_max_angstrom"] = float(np.max(atom_norms))

    if reference_frequencies_cm is not None or predicted_frequencies_cm is not None:
        delta = _paired_difference(
            predicted_frequencies_cm, reference_frequencies_cm, "frequencies"
        ).reshape(-1)
        metrics["frequency_rms_cm"] = float(np.sqrt(np.mean(delta**2)))
        metrics["frequency_max_cm"] = float(np.max(np.abs(delta)))

    if reference_modes is not None or predicted_modes is not None:
        reference = _finite_array(reference_modes, "reference modes")
        predicted = _finite_array(predicted_modes, "predicted modes")
        if reference.shape != predicted.shape or reference.ndim != 2:
            raise ValueError("reference and predicted mode matrices must have equal rank-2 shape")
        blocks = _mode_blocks(reference.shape[1], mode_subspaces)
        overlaps = []
        for block in blocks:
            first = _orthonormal_columns(reference[:, block])
            second = _orthonormal_columns(predicted[:, block])
            overlaps.append(float(np.min(np.linalg.svd(first.T @ second, compute_uv=False))))
        metrics["minimum_mode_subspace_overlap"] = min(overlaps)

    if reference_x_matrix_cm is not None or predicted_x_matrix_cm is not None:
        delta = _paired_difference(
            predicted_x_matrix_cm, reference_x_matrix_cm, "x matrix"
        )
        metrics["x_matrix_rms_cm"] = float(np.sqrt(np.mean(delta**2)))

    if reference_fundamentals_cm is not None or predicted_fundamentals_cm is not None:
        delta = _paired_difference(
            predicted_fundamentals_cm, reference_fundamentals_cm, "fundamentals"
        )
        metrics["fundamental_rms_cm"] = float(np.sqrt(np.mean(delta**2)))
        metrics["fundamental_max_cm"] = float(np.max(np.abs(delta)))

    if reference_barrier_kj_mol is not None or predicted_barrier_kj_mol is not None:
        first = _finite_scalar(reference_barrier_kj_mol, "reference barrier")
        second = _finite_scalar(predicted_barrier_kj_mol, "predicted barrier")
        metrics["barrier_error_kj_mol"] = abs(second - first)

    if reference_path_curvatures is not None or predicted_path_curvatures is not None:
        reference = _finite_array(reference_path_curvatures, "reference path curvatures")
        delta = _paired_difference(
            predicted_path_curvatures, reference, "path curvatures"
        )
        scale = max(float(np.sqrt(np.mean(reference**2))), np.finfo(float).eps)
        metrics["path_curvature_relative_rmse"] = float(
            np.sqrt(np.mean(delta**2)) / scale
        )

    required = _PURPOSE_METRICS[kind]
    if limits.fundamental_max_cm is not None and kind=="spectroscopy":
        if not math.isfinite(limits.fundamental_max_cm) or limits.fundamental_max_cm<=0:raise ValueError("Positive finite maximum fundamental tolerance required")
        required=(*required,"fundamental_max_cm")
    failures = []
    for name in required:
        value = metrics.get(name)
        if value is None or not math.isfinite(value):
            failures.append(name)
            continue
        limit = getattr(limits, name)
        if name == "minimum_mode_subspace_overlap":
            if value < limit:
                failures.append(name)
        elif value > limit:
            failures.append(name)
    return ZaffObservableCertificate(
        kind, metrics, limits, required, tuple(failures), not failures,
        protocol_id=protocol_id or "",protocol_sha256=protocol_hash
    )


def _paired_difference(first, second, label: str) -> np.ndarray:
    left = _finite_array(first, f"predicted {label}")
    right = _finite_array(second, f"reference {label}")
    if left.shape != right.shape or not left.size:
        raise ValueError(f"predicted and reference {label} must have equal nonempty shape")
    return left - right


def _finite_array(value, label: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"{label} is required")
    array = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{label} must be finite")
    return array


def _finite_scalar(value, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _mode_blocks(count: int, blocks) -> tuple[tuple[int, ...], ...]:
    if blocks is None:
        return tuple((index,) for index in range(count))
    result = tuple(tuple(int(index) for index in block) for block in blocks)
    flattened = tuple(index for block in result for index in block)
    if (
        not result
        or any(not block for block in result)
        or sorted(flattened) != list(range(count))
        or len(set(flattened)) != count
    ):
        raise ValueError("mode subspaces must partition every mode exactly once")
    return result


def _orthonormal_columns(matrix: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(matrix)
    if np.min(np.abs(np.diag(r))) <= np.finfo(float).eps * max(matrix.shape):
        raise ValueError("mode subspace is rank deficient")
    return q


__all__ = [
    "ZAFF_OBSERVABLE_CERTIFICATE_SCHEMA",
    "ZaffObservableCertificate",
    "ZaffObservableThresholds",
    "certify_zaff_observables",
]
