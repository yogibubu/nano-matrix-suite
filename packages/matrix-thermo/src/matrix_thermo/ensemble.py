"""Conformational-ensemble thermodynamics owned by MATRIX THERMO."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from .models import ThermoContribution


R_J_MOL_K = 8.31446261815324
ENSEMBLE_THERMO_SCHEMA = "matrix.thermo.conformer_ensemble.v1"


@dataclass(frozen=True)
class ConformerThermo:
    conformer_id: str
    electronic_energy_kj_mol: float
    contribution: ThermoContribution
    degeneracy: int = 1
    provenance: Mapping[str, object] | None = None


@dataclass(frozen=True)
class EnsembleThermoResult:
    temperature_K: float
    contribution: ThermoContribution
    populations: tuple[float, ...]
    conformer_ids: tuple[str, ...]
    relative_free_energies_kj_mol: tuple[float, ...]
    schema: str = ENSEMBLE_THERMO_SCHEMA


def conformer_ensemble_thermo(
    conformers: list[ConformerThermo] | tuple[ConformerThermo, ...],
    *,
    temperature_K: float,
) -> EnsembleThermoResult:
    """Combine validated conformers with degeneracy and Boltzmann populations."""

    items = tuple(conformers)
    temperature = float(temperature_K)
    if not items or temperature <= 0.0:
        raise ValueError("ensemble thermodynamics requires conformers and positive temperature")
    if any(item.degeneracy < 1 for item in items):
        raise ValueError("conformer degeneracies must be positive")
    if any(
        not item.contribution.available or item.contribution.Q_dimless is None
        for item in items
    ):
        raise ValueError("every conformer requires an available molecular partition function")

    energies_j = np.asarray(
        [float(item.electronic_energy_kj_mol) * 1000.0 for item in items],
        dtype=float,
    )
    minimum = float(np.min(energies_j))
    q_internal = np.asarray(
        [float(item.contribution.Q_dimless) for item in items], dtype=float
    )
    degeneracies = np.asarray([item.degeneracy for item in items], dtype=float)
    log_weights = (
        np.log(degeneracies)
        + np.log(q_internal)
        - (energies_j - minimum) / (R_J_MOL_K * temperature)
    )
    shift = float(np.max(log_weights))
    weights = np.exp(log_weights - shift)
    populations = weights / float(np.sum(weights))
    log_q = shift + math.log(float(np.sum(weights)))
    q_ensemble = math.exp(log_q) if log_q < 700.0 else math.inf

    enthalpies_j = np.asarray(
        [
            energies_j[index]
            + 1000.0 * float(item.contribution.H_kJmol or 0.0)
            for index, item in enumerate(items)
        ]
    )
    internal_j = np.asarray(
        [
            energies_j[index]
            + 1000.0 * float(item.contribution.U_kJmol or 0.0)
            for index, item in enumerate(items)
        ]
    )
    mean_h = float(populations @ enthalpies_j)
    mean_u = float(populations @ internal_j)
    free_energy_j = minimum - R_J_MOL_K * temperature * log_q
    entropy = (mean_h - free_energy_j) / temperature
    base_cp = float(
        populations
        @ np.asarray([float(item.contribution.Cp_JmolK or 0.0) for item in items])
    )
    base_cv = float(
        populations
        @ np.asarray([float(item.contribution.Cv_JmolK or 0.0) for item in items])
    )
    fluctuation = float(populations @ ((enthalpies_j - mean_h) ** 2))
    mixing_cp = fluctuation / (R_J_MOL_K * temperature * temperature)
    contribution = ThermoContribution(
        Q_dimless=q_ensemble,
        U_kJmol=mean_u / 1000.0,
        H_kJmol=mean_h / 1000.0,
        S_JmolK=entropy,
        Cv_JmolK=base_cv + mixing_cp,
        Cp_JmolK=base_cp + mixing_cp,
        diagnostics={
            "schema": ENSEMBLE_THERMO_SCHEMA,
            "population_sum": float(np.sum(populations)),
            "electronic_energy_reference_kj_mol": minimum / 1000.0,
            "conformer_count": len(items),
            "mixing_heat_capacity_JmolK": mixing_cp,
            "provenance": [dict(item.provenance or {}) for item in items],
        },
    )
    free = np.asarray(
        [
            energies_j[index]
            - R_J_MOL_K
            * temperature
            * math.log(float(degeneracies[index] * q_internal[index]))
            for index in range(len(items))
        ]
    )
    free -= float(np.min(free))
    return EnsembleThermoResult(
        temperature_K=temperature,
        contribution=contribution,
        populations=tuple(float(value) for value in populations),
        conformer_ids=tuple(item.conformer_id for item in items),
        relative_free_energies_kj_mol=tuple(float(value / 1000.0) for value in free),
    )


__all__ = [
    "ConformerThermo",
    "ENSEMBLE_THERMO_SCHEMA",
    "EnsembleThermoResult",
    "conformer_ensemble_thermo",
]
