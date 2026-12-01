"""Structured analysis of a LOCK local-channel spectral-fit artifact."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from fit_cdms import _line_rows, _source


def _metrics(rows: list[dict]) -> dict:
    residual = np.asarray([row["residual_MHz"] for row in rows], dtype=float)
    standardized = np.asarray([row["standardized_residual"] for row in rows], dtype=float)
    return {
        "count": len(rows),
        "bias_MHz": float(np.mean(residual)),
        "rms_MHz": float(np.sqrt(np.mean(residual**2))),
        "mean_absolute_residual_MHz": float(np.mean(np.abs(residual))),
        "maximum_absolute_residual_MHz": float(np.max(np.abs(residual))),
        "weighted_rms": float(np.sqrt(np.mean(standardized**2))),
    }


def _level(level) -> dict:
    return {"J": level.J, "Ka": level.Ka, "Kc": level.Kc, "parent": level.parent}


def _octic_signature(level) -> np.ndarray:
    x = float(level.J * (level.J + 1))
    z = float(level.Ka**2)
    return np.asarray((x**4, x**3 * z, x**2 * z**2, x * z**3, z**4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_result", type=Path)
    parser.add_argument("--line-list", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fit = json.loads(args.fit_result.read_text())
    selection = fit["selection"]
    payload, source = _source(args.line_list)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != fit["source"]["sha256"]:
        raise ValueError("line-list digest differs from the fitted source")
    observations = {
        row.label: row for row in _line_rows(
            payload, selection["fit_J_max"], selection["validation_J_max"],
        )
    }

    rows = []
    signatures = []
    for comparison in fit["comparisons"]:
        if comparison["dataset"] != "J_extrapolation":
            continue
        observation = observations[comparison["label"]]
        weights = np.asarray([component.weight for component in observation.components], dtype=float)
        weights /= weights.sum()
        parent_pairs = {
            (component.upper.parent, component.lower.parent)
            for component in observation.components
        }
        if any(upper != lower for upper, lower in parent_pairs):
            parent_family = "tunneling-changing"
        elif parent_pairs == {(0, 0)}:
            parent_family = "state-0"
        elif parent_pairs == {(1, 1)}:
            parent_family = "state-1"
        else:
            parent_family = "mixed-blend"

        def average(function) -> float:
            return float(sum(
                weight * function(component)
                for weight, component in zip(weights, observation.components, strict=True)
            ))

        j_max = max(
            max(component.upper.J, component.lower.J)
            for component in observation.components
        )
        dJ = int(round(average(lambda item: item.upper.J - item.lower.J)))
        dKa = int(round(average(lambda item: abs(item.upper.Ka - item.lower.Ka))))
        transition_branch = {-1: "P", 0: "Q", 1: "R"}.get(dJ, f"delta-J-{dJ}")
        ka_max = average(lambda item: max(item.upper.Ka, item.lower.Ka))
        ka_bin = next(
            label for upper, label in (
                (3.0, "00-02"), (6.0, "03-05"), (9.0, "06-08"),
                (12.0, "09-11"), (15.0, "12-14"), (math.inf, "15-plus"),
            ) if ka_max < upper
        )
        rows.append({
            "label": comparison["label"],
            "observed_MHz": comparison["observed_MHz"],
            "residual_MHz": comparison["calculated_minus_observed_MHz"],
            "standardized_residual": comparison["standardized_residual"],
            "J_max": j_max,
            "Ka_max_weighted": ka_max,
            "Ka_bin": ka_bin,
            "Kc_max_weighted": average(
                lambda item: max(item.upper.Kc, item.lower.Kc)
            ),
            "branch": transition_branch,
            "absolute_delta_Ka": dKa,
            "parent_family": parent_family,
            "blend": len(observation.components) > 1,
            "components": [
                {"weight": component.weight, "upper": _level(component.upper),
                 "lower": _level(component.lower)}
                for component in observation.components
            ],
        })
        signature = np.zeros(10)
        for weight, component in zip(weights, observation.components, strict=True):
            upper = 5 * component.upper.parent
            lower = 5 * component.lower.parent
            signature[upper:upper + 5] += weight * _octic_signature(component.upper)
            signature[lower:lower + 5] -= weight * _octic_signature(component.lower)
        signatures.append(signature)

    groups = {}
    if not rows:
        raise ValueError("fit result contains no J_extrapolation observations")
    for field in (
        "J_max", "parent_family", "branch", "absolute_delta_Ka", "Ka_bin", "blend",
    ):
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row[field]).lower()].append(row)
        groups[field] = {key: _metrics(value) for key, value in sorted(grouped.items())}
    joint = defaultdict(list)
    for row in rows:
        joint[f'{row["parent_family"]}|Ka={row["Ka_bin"]}'].append(row)
    groups["parent_family_by_Ka_bin"] = {
        key: _metrics(value) for key, value in sorted(joint.items())
    }

    residual = np.asarray([row["residual_MHz"] for row in rows])
    design = np.asarray(signatures)
    scales = np.max(np.abs(design), axis=0)
    scales[scales == 0.0] = 1.0
    design /= scales
    coefficient, *_ = np.linalg.lstsq(design, residual, rcond=1e-10)
    in_sample = design @ coefficient
    j_values = np.asarray([row["J_max"] for row in rows])
    cross_validated = np.empty_like(residual)
    per_j = {}
    for J in sorted(set(j_values)):
        training = j_values != J
        validation = ~training
        local, *_ = np.linalg.lstsq(design[training], residual[training], rcond=1e-10)
        cross_validated[validation] = design[validation] @ local
        per_j[str(J)] = {
            "count": int(np.count_nonzero(validation)),
            "baseline_rms_MHz": float(np.sqrt(np.mean(residual[validation] ** 2))),
            "diagnostic_rms_MHz": float(np.sqrt(np.mean(
                (residual[validation] - cross_validated[validation]) ** 2
            ))),
        }

    correlations = {}
    for field in ("J_max", "Ka_max_weighted", "Kc_max_weighted", "observed_MHz"):
        values = np.asarray([row[field] for row in rows], dtype=float)
        correlations[field] = float(np.corrcoef(values, residual)[0, 1])

    result = {
        "schema": "matrix.lock.residual_analysis.v1",
        "fit_result": str(args.fit_result),
        "line_list": source,
        "line_list_sha256": digest,
        "selection": "J_extrapolation only; no row was used in the fit",
        "overall": _metrics(rows),
        "groups": groups,
        "residual_correlations": correlations,
        "octic_diagonal_signature_diagnostic": {
            "description": (
                "Post-fit linear diagnostic using state-specific X^4, X^3 Z, X^2 Z^2, "
                "X Z^3, Z^4 signatures, with X=J(J+1) and Z=Ka^2. These monomials "
                "diagnose an octic-scale trend; they are not fitted LOCK parameters."
            ),
            "rank": int(np.linalg.matrix_rank(design)),
            "parameter_count": design.shape[1],
            "baseline_rms_MHz": float(np.sqrt(np.mean(residual**2))),
            "in_sample_diagnostic_rms_MHz": float(np.sqrt(np.mean(
                (residual - in_sample) ** 2
            ))),
            "leave_one_J_out_rms_MHz": float(np.sqrt(np.mean(
                (residual - cross_validated) ** 2
            ))),
            "per_held_out_J": per_j,
        },
        "worst_residuals": sorted(
            rows, key=lambda row: abs(row["residual_MHz"]), reverse=True,
        )[:20],
    }
    if not all(math.isfinite(value) for value in correlations.values()):
        raise ValueError("residual analysis produced a non-finite correlation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "overall": result["overall"],
        "by_parent_family": groups["parent_family"],
        "by_J": groups["J_max"],
        "octic_diagnostic": result["octic_diagonal_signature_diagnostic"],
    }, indent=2))


if __name__ == "__main__":
    main()
