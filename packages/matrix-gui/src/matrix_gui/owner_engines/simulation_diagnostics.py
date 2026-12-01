"""Sampler-aware convergence diagnostics for KEYMAKER ensemble archives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matrix_sentinel import effective_sample_size, integrated_autocorrelation_time


DIAGNOSTICS_SCHEMA = "matrix.keymaker.convergence_diagnostics.v1"


def analyze_convergence(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        sampler = (
            str(archive["sampler"].item())
            if "sampler" in archive.files
            else "GENETIC_ALGORITHM"
        )
        energy_key = next(
            (
                key
                for key in (
                    "energy_hartree",
                    "energy_kcal_per_mol",
                    "sample_energy_kcal_per_mol",
                    "generation_energy_kcal_per_mol",
                )
                if key in archive.files
            ),
            None,
        )
        if energy_key is None:
            raise ValueError("convergence diagnostics require an energy series")
        energy = np.asarray(archive[energy_key], dtype=float).reshape(-1)
        values = np.asarray(
            archive[
                "active_variable_values"
                if "active_variable_values" in archive.files
                else "variable_values"
            ],
            dtype=float,
        )
        violation = (
            np.asarray(archive["constraint_violation"], dtype=float).reshape(-1)
            if "constraint_violation" in archive.files
            else np.zeros(len(energy), dtype=float)
        )
    if (
        len(violation) != len(energy)
        or np.any(~np.isfinite(violation))
        or np.any(violation < 0.0)
    ):
        raise ValueError("convergence constraint violations are inconsistent")
    original_sample_count = len(energy)
    feasible = violation <= 0.0
    energy = energy[feasible]
    values = values[feasible]
    if len(energy) != len(values) or len(energy) < 2 or np.any(~np.isfinite(energy)):
        raise ValueError("convergence energy and sample arrays are inconsistent")
    slope = float(np.polyfit(np.arange(len(energy), dtype=float), energy, 1)[0])
    scale = max(float(np.std(energy)), 1.0e-12)
    normalized_drift = slope * len(energy) / scale
    metrics: dict[str, Any] = {
        "sample_count": len(energy),
        "produced_sample_count": original_sample_count,
        "constraint_rejected_sample_count": int(np.count_nonzero(~feasible)),
        "energy_field": energy_key,
        "energy_mean": float(np.mean(energy)),
        "energy_standard_deviation": float(np.std(energy)),
        "normalized_end_to_end_drift": normalized_drift,
    }
    warnings: list[str] = []
    recommendations: list[str] = []
    if len(energy) < 8:
        verdict = "insufficient-data"
        warnings.append("meno di 8 campioni: nessuna conclusione di convergenza")
    elif sampler == "GENETIC_ALGORITHM":
        best = np.minimum.accumulate(energy)
        tail = max(2, len(best) // 5)
        improvement = float(best[-tail] - best[-1])
        span = max(float(np.ptp(energy)), 1.0e-12)
        diversity = float(
            np.mean(np.std(values[-tail:], axis=0))
            if values.ndim == 2 and values.shape[1]
            else 0.0
        )
        metrics.update(
            {
                "tail_best_improvement_fraction": improvement / span,
                "tail_descriptor_diversity": diversity,
            }
        )
        converged = improvement / span < 1.0e-3
        verdict = "convergence-supported" if converged else "not-converged"
        if not converged:
            recommendations.append(
                "aumentare le generazioni o verificare migrazione e diversità delle isole"
            )
    else:
        tau = float(integrated_autocorrelation_time(energy))
        ess = float(effective_sample_size(energy))
        metrics.update(
            {
                "integrated_autocorrelation_time": tau,
                "effective_sample_size": ess,
                "effective_fraction": ess / len(energy),
            }
        )
        minimum_ess = min(50.0, max(8.0, 0.1 * len(energy)))
        stable = abs(normalized_drift) <= 0.5
        enough = ess >= minimum_ess
        verdict = "convergence-supported" if stable and enough else "not-converged"
        if not stable:
            warnings.append("deriva energetica rilevabile tra inizio e fine")
            recommendations.append("estendere equilibration e produzione")
        if not enough:
            warnings.append("dimensione campionaria efficace insufficiente")
            recommendations.append("aumentare la traiettoria o ridurre autocorrelazione")
        if sampler == "MOLECULAR_DYNAMICS":
            recommendations.append(
                "controllare separatamente conservazione NVE o stazionarietà termica NVT"
            )
    return {
        "schema": DIAGNOSTICS_SCHEMA,
        "sampler": sampler,
        "verdict": verdict,
        "metrics": metrics,
        "warnings": warnings,
        "recommendations": recommendations,
        "interpretation": (
            "diagnostica statistica, non prova matematica di convergenza; "
            "va letta insieme alla stabilità dei cluster e al protocollo fisico"
        ),
    }


__all__ = ["DIAGNOSTICS_SCHEMA", "analyze_convergence"]
