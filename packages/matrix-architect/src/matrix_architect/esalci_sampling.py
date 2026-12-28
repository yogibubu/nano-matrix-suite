"""Adaptive point selection in one immutable ESALC-I coordinate space."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

import numpy as np


ZAFF_ESALCI_ACQUISITION_SCHEMA = "matrix.architect.zaff_esalci_acquisition.v1"


@dataclass(frozen=True)
class EsalciSamplingCandidate:
    point_id: str
    displacement: Sequence[float]
    predictive_std_kj_mol: float
    leverage: float
    physical_risk: float = 0.0
    coordinate_family: str = "SAM"
    symmetry_label: str = "A"
    orbit_id: str = ""
    is_lam_scan_anchor: bool = False
    metadata: Mapping[str, object] = field(default_factory=dict)


def select_esalci_acquisition_points(
    candidates: Sequence[EsalciSamplingCandidate],
    *,
    maximum_points: int,
    esalci_contract_hash: str,
    metric=None,
    uncertainty_weight: float = 1.0,
    leverage_weight: float = 1.0,
    physical_risk_weight: float = 1.0,
    diversity_weight: float = 0.25,
) -> tuple[Mapping[str, object], ...]:
    """Greedily select informative ESALC-I points with symmetry and LAM closure.

    Only one representative of a symmetry orbit is selected.  Every declared
    LAM scan family contributes an anchor before ordinary SAM candidates are
    considered.  Diversity is evaluated in the supplied ESALC-I metric.
    """

    if maximum_points < 1:
        raise ValueError("maximum_points must be positive")
    contract = str(esalci_contract_hash).strip()
    if not contract:
        raise ValueError("an immutable ESALC-I contract hash is required")
    items = tuple(candidates)
    if not items:
        return ()
    vectors = [_vector(item.displacement) for item in items]
    dimension = vectors[0].size
    if any(vector.size != dimension for vector in vectors):
        raise ValueError("all ESALC-I displacements must have the same dimension")
    g = np.eye(dimension) if metric is None else np.asarray(metric, dtype=float)
    if (
        g.shape != (dimension, dimension)
        or np.any(~np.isfinite(g))
        or not np.allclose(g, g.T, atol=1.0e-12, rtol=0.0)
        or np.linalg.eigvalsh(g).min() <= 0.0
    ):
        raise ValueError("ESALC-I acquisition metric must be finite symmetric positive definite")

    seen_ids: set[str] = set()
    representatives: list[tuple[EsalciSamplingCandidate, np.ndarray]] = []
    seen_orbits: set[str] = set()
    for item, vector in zip(items, vectors, strict=True):
        if not item.point_id or item.point_id in seen_ids:
            raise ValueError("ESALC-I candidates require unique point identifiers")
        seen_ids.add(item.point_id)
        _scores(item)
        orbit = item.orbit_id.strip() or item.point_id
        if orbit in seen_orbits:
            continue
        seen_orbits.add(orbit)
        representatives.append((item, vector))
    if maximum_points < len({x.coordinate_family for x, _ in representatives if x.is_lam_scan_anchor}):
        raise ValueError("maximum_points cannot cover every mandatory LAM scan family")

    selected: list[tuple[EsalciSamplingCandidate, np.ndarray, float, str]] = []
    remaining = list(representatives)
    lam_families = sorted({x.coordinate_family for x, _ in remaining if x.is_lam_scan_anchor})
    for family in lam_families:
        eligible = [(x, v) for x, v in remaining if x.is_lam_scan_anchor and x.coordinate_family == family]
        choice = max(eligible, key=lambda pair: (_base_score(pair[0], uncertainty_weight, leverage_weight, physical_risk_weight), pair[0].point_id))
        score = _base_score(choice[0], uncertainty_weight, leverage_weight, physical_risk_weight)
        selected.append((*choice, score, "LAM_SCAN_ANCHOR"))
        remaining.remove(choice)

    while remaining and len(selected) < maximum_points:
        ranked = []
        for remaining_index, (item, vector) in enumerate(remaining):
            base = _base_score(item, uncertainty_weight, leverage_weight, physical_risk_weight)
            diversity = 1.0 if not selected else min(
                _metric_direction_distance(vector, other, g) for _, other, _, _ in selected
            )
            ranked.append(
                (
                    base + diversity_weight * diversity,
                    item.point_id,
                    remaining_index,
                    item,
                    vector,
                )
            )
        score, _, remaining_index, item, vector = max(
            ranked, key=lambda row: (row[0], row[1])
        )
        selected.append((item, vector, score, "ADAPTIVE"))
        remaining.pop(remaining_index)

    return tuple(
        {
            "schema": ZAFF_ESALCI_ACQUISITION_SCHEMA,
            "point_id": item.point_id,
            "esalci_contract_hash": contract,
            "displacement": vector.tolist(),
            "score": float(score),
            "selection_reason": reason,
            "coordinate_family": item.coordinate_family,
            "symmetry_label": item.symmetry_label,
            "orbit_id": item.orbit_id or item.point_id,
            "is_lam_scan_anchor": item.is_lam_scan_anchor,
            "predictive_std_kj_mol": float(item.predictive_std_kj_mol),
            "leverage": float(item.leverage),
            "physical_risk": float(item.physical_risk),
            "metadata": dict(item.metadata),
        }
        for item, vector, score, reason in selected
    )


def _vector(value) -> np.ndarray:
    result = np.asarray(value, dtype=float).reshape(-1)
    if not result.size or np.any(~np.isfinite(result)):
        raise ValueError("ESALC-I displacement must be finite and nonempty")
    return result


def _scores(item: EsalciSamplingCandidate) -> None:
    values = (item.predictive_std_kj_mol, item.leverage, item.physical_risk)
    if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in values):
        raise ValueError("ESALC-I acquisition scores must be finite and non-negative")
    if not item.coordinate_family.strip() or not item.symmetry_label.strip():
        raise ValueError("ESALC-I candidates require coordinate family and symmetry")


def _base_score(item, uncertainty_weight, leverage_weight, physical_risk_weight) -> float:
    return float(
        uncertainty_weight * item.predictive_std_kj_mol
        + leverage_weight * item.leverage
        + physical_risk_weight * item.physical_risk
    )


def _metric_direction_distance(first: np.ndarray, second: np.ndarray, metric: np.ndarray) -> float:
    first_norm = math.sqrt(float(first @ metric @ first))
    second_norm = math.sqrt(float(second @ metric @ second))
    if first_norm <= np.finfo(float).eps or second_norm <= np.finfo(float).eps:
        return 0.0 if np.allclose(first, second) else 1.0
    cosine = abs(float(first @ metric @ second) / (first_norm * second_norm))
    return max(0.0, 1.0 - min(1.0, cosine))


__all__ = [
    "ZAFF_ESALCI_ACQUISITION_SCHEMA",
    "EsalciSamplingCandidate",
    "select_esalci_acquisition_points",
]
