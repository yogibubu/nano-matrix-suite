"""Centrifugal response in ordered angular products for isolated vibrational levels.

The ordered output can be converted by the cylindrical normal ordering
and rotational contact reduction used by Krasnoshchekov et al., J. Chem. Phys. 161, 234105 (2024),
doi:10.1063/5.0239949. Reported word lengths count explicit factors and
must not be identified with Watson A/S coefficients. Rotational
commutators can move contributions between angular degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ordered_downfold import OrderedEffectiveHamiltonian, downfold_ordered_operators
from .ram import CM1_TO_MHZ


@dataclass(frozen=True)
class CentrifugalResponse:
    reference: OrderedEffectiveHamiltonian
    excited: dict[int, OrderedEffectiveHamiltonian]

    def watson_a_difference(self, state: int, *, representation="Ir", tolerance=1e-10):
        """Return signed Watson A distortion differences in MHz."""
        return self.watson_difference(
            state, reduction="A", representation=representation, tolerance=tolerance,
        )

    def watson_difference(self, state: int, *, reduction="A", representation="Ir", tolerance=1e-10):
        """Return signed A or S operator-coefficient differences in MHz.

        Quartic, sextic and octic tuples appear in that order when available.
        The conventional Watson quartic D constants are the negatives of the
        native quartic multipliers; the sextic and octic signs are unchanged.
        """
        excited = self.excited[state]
        if excited.maximum_order != self.reference.maximum_order:
            raise ValueError("both vibrational states must use the same maximum order")
        target = excited.watson(reduction=reduction, representation=representation, tolerance=tolerance)
        origin = self.reference.watson(reduction=reduction, representation=representation, tolerance=tolerance)
        difference = target.coefficients() - origin.coefficients()
        counts = {4: (9,), 6: (9, 16), 8: (9, 16, 25)}[self.reference.maximum_order]
        return tuple(tuple(difference[start:stop]) for start, stop in zip((4, 9, 16), counts))

    def coefficient_difference(self, state: int, degree: int = 4) -> dict:
        """Return the excited-minus-reference ordered coefficients in MHz.

        Keys are (angular word, source labels). A quartic difference between
        the ground state and an isolated fundamental is the quantity to
        compare with a leading H24 prediction after matching the rotational
        contact convention.
        """
        target = self.excited[state]
        if degree not in (4, 6, 8) or degree > target.maximum_order:
            raise ValueError("an available quartic, sextic or octic word length is required")
        lower = self.reference.coefficients
        upper = target.coefficients
        difference = {}
        for key in sorted(lower.keys() | upper.keys()):
            if len(key[0]) == degree:
                a = upper[key][0, 0] if key in upper else 0j
                b = lower[key][0, 0] if key in lower else 0j
                if a != b:
                    difference[key] = complex(a - b)
        return difference


def centrifugal_response_from_normal_operators(
    operators, occupations, vibrational_energies_cm, vibrational_vectors, *,
    reference_state=0, excited_states=(), maximum_order=8,
    isolation_gap_cm=.01, maximum_terms=100_000, memory_budget_bytes=256*1024**2,
):
    """Contract TRINITY rotational vertices and compute isolated-state responses.

    The columns of vibrational_vectors are supplied orthonormal reference
    states in the given oscillator occupations. Energies and vectors must
    already include the chosen vibrational treatment consistently. This
    function does not diagonalize an anharmonic oscillator Hamiltonian or
    generate an oscillator basis. Only the bare rotational vertices are
    contracted. The caller must qualify the vibrational reference, Taylor
    input order and external-space completeness before using the response
    as a molecular prediction.
    """
    from matrix_trinity.normal_rovib import NormalRovibOperators, contract_normal_operators

    if not isinstance(operators, NormalRovibOperators):
        raise TypeError("TRINITY normal-coordinate operators required")
    energies = np.asarray(vibrational_energies_cm, dtype=float)
    vectors = np.asarray(vibrational_vectors, dtype=complex)
    if (energies.ndim != 1 or not energies.size or not np.all(np.isfinite(energies))
            or np.any(np.diff(energies) < 0) or vectors.shape != (len(occupations), energies.size)
            or not np.all(np.isfinite(vectors))
            or not np.allclose(vectors.conj().T @ vectors, np.eye(energies.size), atol=1e-10)):
        raise ValueError("sorted finite energies and matching orthonormal vibrational vectors required")
    if (not isinstance(maximum_order, (int, np.integer)) or maximum_order not in (4, 6, 8)
            or not np.isfinite(isolation_gap_cm) or isolation_gap_cm <= 0):
        raise ValueError("maximum order 4, 6 or 8 and positive isolation gap required")
    requested = (reference_state, *excited_states)
    if (any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            or not 0 <= i < energies.size for i in requested) or len(set(requested)) != len(requested)):
        raise ValueError("distinct reference and excited vibrational state indices required")
    gap = max(isolation_gap_cm, 128*np.finfo(float).eps*max(1., np.max(np.abs(energies))))
    for i in requested:
        if np.count_nonzero(np.abs(energies - energies[i]) <= gap) != 1:
            raise ValueError(f"vibrational state {i} needs a coupled polyad")

    linear_words = tuple((a,) for a in range(3))
    quadratic_words = tuple((a, b) for a in range(3) for b in range(3))
    families = [
        ("H21", linear_words, operators.c21),
        ("H31", linear_words, operators.c31_bare),
        *[(name, quadratic_words, polynomials) for name, polynomials in
          zip(("H02", "H12", "H22"), operators.rotational_orders, strict=True)],
    ]
    terms = []
    for name, words, polynomials in families:
        matrices = contract_normal_operators(polynomials, occupations, maximum_bytes=memory_budget_bytes)
        for word, matrix in zip(words, matrices, strict=True):
            projected = CM1_TO_MHZ * (vectors.conj().T @ matrix @ vectors)
            if np.any(projected):
                terms.append(dict(rotation_word=word, matrix_MHz=projected, source=name))

    h0 = np.diag(CM1_TO_MHZ * energies)
    results = {}
    for i in requested:
        results[i] = downfold_ordered_operators(
            h0, terms, (i,), maximum_order=maximum_order,
            include_gap_MHz=CM1_TO_MHZ * isolation_gap_cm,
            maximum_terms=maximum_terms, memory_budget_bytes=memory_budget_bytes,
        )
    return CentrifugalResponse(results.pop(reference_state), results)
