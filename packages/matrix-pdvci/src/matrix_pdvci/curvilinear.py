"""Curvilinear kinetic-energy terms truncated at the molecular metric G''."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import ContractedModeBasis
from .operators import ProductTerm


@dataclass(frozen=True)
class CurvilinearMetricExpansion:
    """Metric expansion for ordinary-amplitude internal coordinates.

    Large-amplitude coordinates are represented by tabulated DVR operators
    and therefore must not occur as derivative indices of ``first`` or
    ``second``.  This keeps the Taylor treatment of every remaining mode at
    no more than G''.
    """

    equilibrium: np.ndarray
    first: np.ndarray
    second: np.ndarray
    large_amplitude_modes: tuple[int, ...] = ()

    def validate(self, mode_count: int) -> None:
        if np.asarray(self.equilibrium).shape != (mode_count, mode_count):
            raise ValueError("G has the wrong mode dimensions")
        if np.asarray(self.first).shape != (mode_count, mode_count, mode_count):
            raise ValueError("G' has the wrong mode dimensions")
        if np.asarray(self.second).shape != (mode_count,) * 4:
            raise ValueError("G'' has the wrong mode dimensions")
        if any(mode < 0 or mode >= mode_count for mode in self.large_amplitude_modes):
            raise ValueError("large-amplitude mode index is out of range")
        for values, name in (
            (self.equilibrium, "G"), (self.first, "G'"), (self.second, "G''"),
        ):
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values")
        for mode in self.large_amplitude_modes:
            if np.max(abs(np.take(self.first, mode, axis=2))) > 1e-14:
                raise ValueError("large-amplitude metric dependence must use a DVR operator")
            if (np.max(abs(np.take(self.second, mode, axis=2))) > 1e-14
                    or np.max(abs(np.take(self.second, mode, axis=3))) > 1e-14):
                raise ValueError("large-amplitude G'' dependence must use a DVR operator")


def _factor_words(sequence: tuple[tuple[int, str], ...]) -> tuple[tuple[int, str], ...]:
    words: dict[int, list[str]] = {}
    for mode, symbol in sequence:
        words.setdefault(mode, []).append(symbol)
    return tuple((mode, "_".join(words[mode])) for mode in sorted(words))


def curvilinear_metric_terms(
    modes: tuple[ContractedModeBasis, ...],
    metric: CurvilinearMetricExpansion,
    *,
    threshold: float = 0.0,
    residual_only: bool = True,
) -> tuple[ProductTerm, ...]:
    """Construct 1/2 p_i G_ij(q) p_j through G'' in product form.

    With ``residual_only=True``, purely one-mode terms are omitted because the
    contracted one-dimensional Hamiltonians already contain them.
    """
    if threshold < 0.0:
        raise ValueError("metric threshold must be nonnegative")
    n = len(modes)
    metric.validate(n)
    g0 = np.asarray(metric.equilibrium)
    g1 = np.asarray(metric.first)
    g2 = np.asarray(metric.second)
    terms: list[ProductTerm] = []

    def append(coefficient: complex, sequence: tuple[tuple[int, str], ...]) -> None:
        if abs(coefficient) <= threshold:
            return
        factors = _factor_words(sequence)
        if residual_only and len(factors) == 1:
            return
        for mode, name in factors:
            if name not in modes[mode].operators:
                raise ValueError(
                    f"mode {mode} lacks ordered integral {name!r} required by G expansion"
                )
        terms.append(ProductTerm(coefficient, factors))

    for i in range(n):
        for j in range(n):
            append(0.5 * g0[i, j], ((i, "p"), (j, "p")))
            for k in range(n):
                append(0.5 * g1[i, j, k], ((i, "p"), (k, "q"), (j, "p")))
                for l in range(n):
                    append(
                        0.25 * g2[i, j, k, l],
                        ((i, "p"), (k, "q"), (l, "q"), (j, "p")),
                    )
    return tuple(terms)
