"""Independent state-sum verifier for the final diagonal-property reduction."""

from itertools import combinations_with_replacement
from math import factorial

import numpy as np

from matrix_trinity.curvilinear_vpt2 import (
    _apply, _canonical_cubic_terms, _canonical_quartic_terms,
    _cubic_couplings, _quartic_couplings,
)


def _coordinate_property_couplings(
    state: tuple[int, ...], tensor: np.ndarray,
) -> dict[tuple[int, ...], np.ndarray]:
    """Apply one symmetric coordinate-property tensor without a basis cutoff."""
    values = np.asarray(tensor, dtype=float)
    components = values.shape[0]
    rank = values.ndim - 1
    n = len(state)
    if rank < 1 or values.shape != (components,) + (n,) * rank:
        raise ValueError("coordinate-property tensor has invalid shape")
    output: dict[tuple[int, ...], np.ndarray] = {}
    for indices in combinations_with_replacement(range(n), rank):
        coefficient = values[(slice(None), *indices)]
        if not np.any(coefficient):
            continue
        multiplicity = factorial(rank)
        for mode in set(indices):
            multiplicity //= factorial(indices.count(mode))
        coefficient = coefficient * multiplicity / factorial(rank)
        for target, amplitude in _apply(
            state, tuple(("q", mode) for mode in indices),
        ).items():
            output[target] = output.get(target, np.zeros(components, complex)) + coefficient * amplitude
    return output


def _reference_next_nonzero_coordinate_expectation_qff(
    frequencies: np.ndarray, f3: np.ndarray, f4: np.ndarray,
    g1: np.ndarray, g2: np.ndarray, first: np.ndarray, second: np.ndarray,
    third: np.ndarray, fourth: np.ndarray, occupation: tuple[int, ...],
    *, quintic_from_state: dict[tuple[int, ...], complex] | None = None,
    denominator_tolerance_cm: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the leading and next nonzero diagonal corrections.

    The recursion is Rayleigh--Schrodinger perturbation theory with the cubic
    operator as H1 and the quartic operator as H2.  All Fock states reachable
    by those finite-rank operators are retained. ``quintic_from_state`` may
    supply ``<m|H3|n>``; without it the second value is complete for the
    explicitly truncated quartic Hamiltonian.
    """
    omega = np.asarray(frequencies, dtype=float)
    state = tuple(int(value) for value in occupation)
    n = len(omega)
    components = np.asarray(first).shape[0]
    if len(state) != n or any(value < 0 for value in state):
        raise ValueError("occupation must contain one nonnegative integer per mode")
    cubic_terms = _canonical_cubic_terms(f3, g1, 0.0)
    quartic_terms = _canonical_quartic_terms(f4, g2)

    def energy(vector: tuple[int, ...]) -> float:
        return float(np.dot(omega, vector))

    def divide(target: tuple[int, ...], value: complex) -> complex:
        gap = energy(state) - energy(target)
        if abs(gap) <= denominator_tolerance_cm:
            raise ValueError(f"unresolved diagonal-property denominator for {state}, {target}")
        return value / gap

    def accumulate(
        destination: dict[tuple[int, ...], complex], source: tuple[int, ...],
        amplitude: complex, *, quartic: bool,
    ) -> None:
        couplings = (_quartic_couplings(source, f4, g2, terms=quartic_terms)
                     if quartic else _cubic_couplings(source, f3, g1, 0.0, terms=cubic_terms))
        for target, value in couplings.items():
            destination[target] = destination.get(target, 0j) + value * amplitude

    h1n = _cubic_couplings(state, f3, g1, 0.0, terms=cubic_terms)
    a = {target: divide(target, value) for target, value in h1n.items()
         if target != state and value}
    b_numerator: dict[tuple[int, ...], complex] = {}
    accumulate(b_numerator, state, 1.0, quartic=True)
    for source, amplitude in a.items():
        accumulate(b_numerator, source, amplitude, quartic=False)
    b = {target: divide(target, value) for target, value in b_numerator.items()
         if target != state and value}
    h2nn = _quartic_couplings(state, f4, g2, terms=quartic_terms).get(state, 0j)
    e2 = h2nn + sum(np.conjugate(value) * a.get(target, 0j)
                    for target, value in h1n.items())
    c_numerator: dict[tuple[int, ...], complex] = {}
    for source, amplitude in b.items():
        accumulate(c_numerator, source, amplitude, quartic=False)
    for source, amplitude in a.items():
        accumulate(c_numerator, source, amplitude, quartic=True)
        c_numerator[source] = c_numerator.get(source, 0j) - e2 * amplitude
    if quintic_from_state is not None:
        for target, value in quintic_from_state.items():
            c_numerator[target] = c_numerator.get(target, 0j) + complex(value)
    c = {target: divide(target, value) for target, value in c_numerator.items()
         if target != state and value}

    p1 = _coordinate_property_couplings(state, first)
    p2 = _coordinate_property_couplings(state, second)
    p3 = _coordinate_property_couplings(state, third)
    p4 = _coordinate_property_couplings(state, fourth)
    direct2 = p2.get(state, np.zeros(components, complex))
    leading = direct2 + 2 * sum(
        (np.conjugate(amplitude) * p1.get(target, np.zeros(components, complex))
         for target, amplitude in a.items()), np.zeros(components, complex),
    )
    next_value = p4.get(state, np.zeros(components, complex)).copy()
    next_value += 2 * sum(
        (np.conjugate(amplitude) * p3.get(target, np.zeros(components, complex))
         for target, amplitude in a.items()), np.zeros(components, complex),
    )
    next_value += 2 * sum(
        (np.conjugate(amplitude) * p2.get(target, np.zeros(components, complex))
         for target, amplitude in b.items()), np.zeros(components, complex),
    )
    for right, right_amplitude in a.items():
        matrix = _coordinate_property_couplings(right, second)
        next_value += sum(
            (np.conjugate(left_amplitude) * matrix.get(left, np.zeros(components, complex))
             * right_amplitude for left, left_amplitude in a.items()),
            np.zeros(components, complex),
        )
    next_value += 2 * sum(
        (np.conjugate(amplitude) * p1.get(target, np.zeros(components, complex))
         for target, amplitude in c.items()), np.zeros(components, complex),
    )
    for right, right_amplitude in b.items():
        matrix = _coordinate_property_couplings(right, first)
        next_value += 2 * sum(
            (np.conjugate(left_amplitude) * matrix.get(left, np.zeros(components, complex))
             * right_amplitude for left, left_amplitude in a.items()),
            np.zeros(components, complex),
        )
    norm_a = float(sum(abs(value) ** 2 for value in a.values()))
    next_value -= norm_a * leading
    if np.max(np.abs(leading.imag)) > 1e-8 or np.max(np.abs(next_value.imag)) > 1e-8:
        raise ValueError("diagonal coordinate-property expectation is unexpectedly complex")
    return leading.real, next_value.real


