"""Occupation-aware energy/coefficient tests inspired by Yang--Bloino (2022).

The Yang--Bloino protocol uses Martin and Hamiltonian thresholds with
wavefunction coefficients. The intensity policy uses two-state energy
shifts with the same directed coefficient framework.
"""

from dataclasses import asdict, dataclass
from typing import Callable, Mapping

import numpy as np


PROFILE_ID = "vp2td-intensity-v1"
YANG_BLOINO_PROFILE_ID = "yang-bloino-2022"
COEFFICIENT_POLICIES = frozenset({"intensity", "yang_bloino"})
State = tuple[int, ...]
AUTOMATIC_GVPT2 = frozenset({"auto", "gdv"})


def automatic_dd_selected(gap_cm: float, matrix_element_cm: float, *,
                          window_cm: float, threshold_cm: float) -> bool:
    """Apply the same tests to normalized DD elements in either coordinate system."""
    return abs(gap_cm) < window_cm and abs(matrix_element_cm) > threshold_cm


def martin_selected(gap_cm: float, reduced_coupling_cm: float, *,
                    window_cm: float, threshold_cm: float) -> bool:
    """Apply Martin's test to a Fermi channel before spectator excitation."""
    gap = abs(gap_cm)
    if gap >= window_cm or reduced_coupling_cm == 0:
        return False
    return gap == 0 or reduced_coupling_cm**4 > threshold_cm * gap**3


@dataclass(frozen=True)
class IntensityResonanceCriteria:
    energy_tolerance_cm: float = 1.0
    first_order_limit: float = 0.1
    second_order_limit: float = 0.3

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("resonance criteria must be positive and finite")

    @classmethod
    def from_options(cls, options: Mapping[str, float] | None):
        try:
            return cls(**({} if options is None else dict(options)))
        except TypeError as exc:
            raise ValueError("unknown intensity resonance criterion") from exc


def pair_decision(
    *, kind: str, gap_cm: float, coupling_cm: float,
    numerators_cm: tuple[complex, complex] | None,
    criteria: IntensityResonanceCriteria,
    denominator_tolerance_cm: float, numerical_zero_cm: float,
    policy: str = "intensity", martin_threshold_cm: float = 1.,
    dd_coupling_threshold_cm: float = 10., dd22_coupling_threshold_cm: float = 20.,
) -> dict[str, object]:
    """Evaluate the energy and directed-wavefunction tests for one pair."""
    gap, v = abs(float(gap_cm)), abs(float(coupling_cm))
    shift = 0.0 if v == 0 else v * (2 * v / (np.hypot(gap, 2 * v) + gap))
    pole = gap <= denominator_tolerance_cm
    if kind == "1-2":
        numerators = (complex(coupling_cm), complex(coupling_cm))
        limit = criteria.first_order_limit
        # s^2/delta is exactly |W|^2/delta - s, without cancellation.
        score = (np.inf if v > numerical_zero_cm else 0.0) if pole else shift * (shift / gap)
    else:
        if numerators_cm is None:
            raise ValueError("Darling--Dennison screening requires directed numerators")
        numerators = numerators_cm
        limit = criteria.second_order_limit
        score = shift
    energy_limit = criteria.energy_tolerance_cm
    coefficient_enabled = True
    if policy == "yang_bloino":
        if kind == "1-2":
            score = (np.inf if v > numerical_zero_cm else 0.) if pole else v * (v / gap)**3
            energy_limit = martin_threshold_cm
        else:
            score = v
            energy_limit = dd22_coupling_threshold_cm if kind == "2-2" else dd_coupling_threshold_cm
            coefficient_enabled = kind != "2-2"
    numerator_max = max(abs(value) for value in numerators)
    coefficient_pole = pole and numerator_max > numerical_zero_cm
    coefficient = (np.inf if coefficient_pole else 0.0) if pole else numerator_max / gap
    active = max(v, numerator_max) > numerical_zero_cm
    energy_active = v > numerical_zero_cm if policy == "yang_bloino" else active
    energy_pass = bool(energy_active and score >= energy_limit)
    coefficient_pass = bool(coefficient_enabled and active and coefficient >= limit)
    return {
        "screening_profile": YANG_BLOINO_PROFILE_ID if policy == "yang_bloino" else PROFILE_ID,
        "pair_shift_cm": float(shift),
        "energy_score_cm": None if not np.isfinite(score) else float(score),
        "energy_score_pole": bool(not np.isfinite(score)),
        "coefficient_abs_forward": None if coefficient_pole else (0.0 if pole else float(abs(numerators[0]) / gap)),
        "coefficient_abs_reverse": None if coefficient_pole else (0.0 if pole else float(abs(numerators[1]) / gap)),
        "coefficient_max": None if coefficient_pole else float(coefficient),
        "coefficient_pole": coefficient_pole,
        "coefficient_threshold": limit,
        "energy_threshold_cm": energy_limit,
        "energy_selected": energy_pass,
        "coefficient_selected": coefficient_pass,
        "decision": "accepted" if energy_pass or coefficient_pass else "energy and coefficient tests",
    }



def hybrid_dd_term(product: complex, gap_cm: float) -> complex:
    """Yang--Bloino SI Eq. 5 for a signed cubic product in wavenumber units."""
    magnitude = abs(product)
    if not magnitude or gap_cm == 0.:
        return 0j
    half_gap = abs(gap_cm) / 2
    amplitude = np.sqrt(magnitude)
    phase = product / magnitude
    corrected = phase * np.copysign(
        magnitude / (np.hypot(half_gap, amplitude) + half_gap), gap_cm,
    )
    # alpha = 1 cm² and beta = 10^5 cm^-2, as in the published prescription.
    weight = (1 + np.tanh(amplitude * half_gap - 1e5)) / 2
    return weight * (product / gap_cm) + (1 - weight) * corrected


def _is_fermi_link(a: State, b: State) -> bool:
    difference = tuple(i - j for i, j in zip(a, b, strict=True))
    return {sum(max(i, 0) for i in difference), sum(max(-i, 0) for i in difference)} == {1, 2}


def directed_cubic_numerators(
    source: State, target: State, frequencies: np.ndarray,
    source_connections: Mapping[State, complex],
    target_connections: Mapping[State, complex],
    is_fermi: Callable[[State, State, complex], bool],
    *, denominator_tolerance_cm: float, regularize_fermi: bool = False,
) -> tuple[complex, complex]:
    """Cubic part of both directed C2 numerators, including -A H1_PP.

    Use sparse operator connections already built by the solver. Shared
    component membership never removes a direct channel. Both accepted
    Fermi channels are omitted; with only one accepted channel, the folded
    term uses the other, nonresonant denominator.
    """
    forward = reverse = 0j
    ea, eb = (float(np.dot(frequencies, state)) for state in (source, target))
    for intermediate in sorted(source_connections.keys() & target_connections.keys()):
        product = np.conjugate(target_connections[intermediate]) * source_connections[intermediate]
        if product == 0:
            continue
        ra = is_fermi(source, intermediate, source_connections[intermediate])
        rb = is_fermi(target, intermediate, target_connections[intermediate])
        if ra and rb:
            continue
        et = float(np.dot(frequencies, intermediate))
        da, db = ea - et, eb - et
        forward_den = db if ra else da
        reverse_den = da if rb else db
        def term(value, denominator, endpoint):
            if regularize_fermi and _is_fermi_link(endpoint, intermediate):
                return hybrid_dd_term(value, denominator)
            if abs(denominator) <= denominator_tolerance_cm:
                raise ValueError("unresolved external denominator in second-order resonance coefficient")
            return value / denominator

        forward += term(product, forward_den, target if ra else source)
        reverse += term(np.conjugate(product), reverse_den, source if rb else target)
    return forward, reverse
