"""FMM evaluator for all cross-fragment GFN2 softened-gamma interactions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Sequence

import numpy as np

from .model import FragmentNDOError, FragmentSpec, FragmentXTBReference, validate_partition
from .provider import fragment_shell_state, frozen_shell_ndo_pair


def _partition_signature(fragments: Sequence[FragmentSpec]) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple((fragment.identifier, tuple(fragment.atom_indices)) for fragment in fragments)


@dataclass(frozen=True)
class FragmentPairExactCorrection:
    """Additive exact-minus-FMM term for one fragment pair."""

    fragment_a: int
    fragment_b: int
    partition_signature: tuple[tuple[str, tuple[int, ...]], ...]
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    exact_pair_energy_hartree: float
    fmm_pair_energy_hartree: float


@dataclass(frozen=True)
class FragmentFMMResult:
    """Global cross-fragment electrostatic term evaluated with FMM."""

    approximate_energy_hartree: float
    approximate_gradient_hartree_per_bohr: np.ndarray
    hierarchical_correction_error_bound_hartree: float
    fmm_precision: float
    correction_cutoff_bohr: float
    accepted_cluster_pairs: int
    direct_shell_pairs: int
    partition_signature: tuple[tuple[str, tuple[int, ...]], ...]
    exact_pair_corrections: tuple[FragmentPairExactCorrection, ...] = ()

    @property
    def energy_hartree(self) -> float:
        return self.approximate_energy_hartree + sum(
            correction.energy_hartree for correction in self.exact_pair_corrections
        )

    @property
    def gradient_hartree_per_bohr(self) -> np.ndarray:
        return sum(
            (correction.gradient_hartree_per_bohr for correction in self.exact_pair_corrections),
            start=self.approximate_gradient_hartree_per_bohr.copy(),
        )

    def add_exact_pair_correction(
        self,
        correction: FragmentPairExactCorrection,
        fragments: Sequence[FragmentSpec],
    ) -> "FragmentFMMResult":
        """Refine one pair; reject stale corrections after changing fragments."""
        if _partition_signature(fragments) != self.partition_signature:
            raise FragmentNDOError("FMM correction belongs to a different fragment partition")
        if correction.partition_signature != self.partition_signature:
            raise FragmentNDOError("FMM correction belongs to a different fragment partition")
        pair = (correction.fragment_a, correction.fragment_b)
        if any((item.fragment_a, item.fragment_b) == pair for item in self.exact_pair_corrections):
            raise FragmentNDOError("fragment-pair correction was already applied")
        return replace(self, exact_pair_corrections=self.exact_pair_corrections + (correction,))


def evaluate_fmm_interfragment_ndo(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    fragments: Sequence[FragmentSpec],
    reference: FragmentXTBReference,
    *,
    response_states: Sequence[object] | None = None,
    precision: float = 1.0e-11,
    correction_cutoff_bohr: float = 16.0,
    correction_opening_angle: float = 0.20,
    correction_leaf_size: int = 8,
    exact_refinement_pairs: Sequence[tuple[int, int]] = (),
    total_charge: int = 0,
) -> FragmentFMMResult:
    """Evaluate cross-fragment gamma energy/gradient without a distance cutoff.

    The existing GFN2 ``FMMShellInteraction`` applies the Coulomb far field and
    a hierarchical ``gamma - 1/r`` correction. Intra-fragment self terms are
    removed exactly, leaving only the fragment-dependent interfragment term.
    Fragment shell-charge response is contracted with the FMM potential.
    """
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
    from matrix_gfn2.hierarchical_scc import FMMShellInteraction

    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates must be a finite atom_count by 3 array")
    validate_partition(len(symbols), fragments, total_charge=total_charge)
    if len(reference.fragment_orbital_states) != len(fragments):
        raise FragmentNDOError("fragment reference states do not match the partition")
    if response_states is None:
        from .response import analytic_fragment_responses

        response_states = analytic_fragment_responses(reference, fragments, len(symbols))
    if len(response_states) != len(fragments):
        raise FragmentNDOError("fragment response states do not match the partition")

    coords = coordinates * ANGSTROM_TO_BOHR
    shell_states = tuple(
        fragment_shell_state(state, fragment.atom_indices)
        for state, fragment in zip(reference.fragment_orbital_states, fragments, strict=True)
    )
    shell_atoms: list[int] = []
    charges: list[float] = []
    hardness: list[float] = []
    charge_gradients: list[np.ndarray] = []
    fragment_shell_indices: list[np.ndarray] = []
    cursor = 0
    for fragment, state, response in zip(fragments, shell_states, response_states, strict=True):
        count = len(state.shell_charges_electron)
        indices = np.arange(cursor, cursor + count, dtype=np.intp)
        fragment_shell_indices.append(indices)
        cursor += count
        shell_atoms.extend(state.atom_indices[state.shell_atom_local].tolist())
        charges.extend(state.shell_charges_electron.tolist())
        hardness.extend(state.shell_hardness_hartree.tolist())
        fragment_dq = np.zeros((count, len(symbols), 3))
        for shell, local_atom in enumerate(response.shell_atom_local):
            fragment_dq[shell] = response.shell_charge_gradient_electron_per_bohr[shell]
            # Response atom indices are local to the fragment; the returned
            # array is already scattered globally by analytic_fragment_responses.
        charge_gradients.extend(fragment_dq)

    q = np.asarray(charges, dtype=float)
    dq = np.asarray(charge_gradients, dtype=float)
    shell_atom_array = np.asarray(shell_atoms, dtype=np.intp)
    hardness_array = np.asarray(hardness, dtype=float)
    operator = FMMShellInteraction(
        coords,
        tuple(int(x) for x in shell_atom_array),
        tuple(float(x) for x in hardness_array),
        precision=precision,
        correction_cutoff_bohr=correction_cutoff_bohr,
        correction_opening_angle=correction_opening_angle,
        correction_leaf_size=correction_leaf_size,
    )
    total = operator.evaluate(q, compute_gradient=True, allow_linear_reuse=False)
    self_energy = 0.0
    self_gradient = np.zeros_like(coords)
    self_potential = np.zeros_like(q)
    for indices in fragment_shell_indices:
        for offset, shell_i in enumerate(indices):
            atom_i = shell_atom_array[shell_i]
            qi = q[shell_i]
            eta_i = hardness_array[shell_i]
            self_energy += 0.5 * eta_i * qi * qi
            self_potential[shell_i] += eta_i * qi
            for shell_j in indices[:offset]:
                atom_j = shell_atom_array[shell_j]
                qj = q[shell_j]
                eta_j = hardness_array[shell_j]
                average = 0.5 * (eta_i + eta_j)
                if atom_i == atom_j:
                    gamma = average
                else:
                    displacement = coords[atom_i] - coords[atom_j]
                    distance2 = float(displacement @ displacement)
                    gamma = (distance2 + average**-2) ** -0.5
                    pair_gradient = -qi * qj * displacement * gamma**3
                    self_gradient[atom_i] += pair_gradient
                    self_gradient[atom_j] -= pair_gradient
                pair_energy = qi * qj * gamma
                self_energy += pair_energy
                self_potential[shell_i] += qj * gamma
                self_potential[shell_j] += qi * gamma
    cross_potential = total.potential - self_potential
    response_gradient = np.einsum("s,sak->ak", cross_potential, dq, optimize=True)
    gradient = total.gradient_hartree_per_bohr - self_gradient + response_gradient
    gradient -= np.mean(gradient, axis=0, keepdims=True)
    result = FragmentFMMResult(
        approximate_energy_hartree=float(total.energy_hartree - self_energy),
        approximate_gradient_hartree_per_bohr=gradient,
        hierarchical_correction_error_bound_hartree=float(total.energy_error_bound_hartree),
        fmm_precision=float(precision),
        correction_cutoff_bohr=float(correction_cutoff_bohr),
        accepted_cluster_pairs=int(total.accepted_cluster_pairs),
        direct_shell_pairs=int(total.exact_shell_pairs),
        partition_signature=_partition_signature(fragments),
    )
    if not exact_refinement_pairs:
        return result

    requested = tuple((int(left), int(right)) for left, right in exact_refinement_pairs)
    valid_pairs = set(combinations(range(len(fragments)), 2))
    if any(pair not in valid_pairs for pair in requested):
        raise FragmentNDOError("exact FMM refinement pair must name two distinct ordered fragments")
    corrections = []
    for left, right in requested:
        indices_a = fragment_shell_indices[left]
        indices_b = fragment_shell_indices[right]
        q_a = np.zeros_like(q)
        q_b = np.zeros_like(q)
        q_a[indices_a] = q[indices_a]
        q_b[indices_b] = q[indices_b]
        both = operator.evaluate(q_a + q_b, compute_gradient=True, allow_linear_reuse=False)
        only_a = operator.evaluate(q_a, compute_gradient=True, allow_linear_reuse=False)
        only_b = operator.evaluate(q_b, compute_gradient=True, allow_linear_reuse=False)
        approximate_energy = both.energy_hartree - only_a.energy_hartree - only_b.energy_hartree
        approximate_gradient = (
            both.gradient_hartree_per_bohr
            - only_a.gradient_hartree_per_bohr
            - only_b.gradient_hartree_per_bohr
        )
        # Potential is linear in charges: the cross response on A is V(q_B),
        # and the cross response on B is V(q_A), not V(q_A+q_B)-V(q_A)-V(q_B).
        approximate_potential = np.zeros_like(q)
        approximate_potential[indices_a] = only_b.potential[indices_a]
        approximate_potential[indices_b] = only_a.potential[indices_b]
        approximate_gradient += np.einsum(
            "s,sak->ak", approximate_potential, dq, optimize=True
        )
        exact_energy, exact_gradient = frozen_shell_ndo_pair(
            coords,
            shell_atom_array[indices_a], q[indices_a], hardness_array[indices_a],
            shell_atom_array[indices_b], q[indices_b], hardness_array[indices_b],
            dq[indices_a], dq[indices_b],
        )
        correction = FragmentPairExactCorrection(
            fragment_a=left,
            fragment_b=right,
            partition_signature=result.partition_signature,
            energy_hartree=float(exact_energy - approximate_energy),
            gradient_hartree_per_bohr=exact_gradient - approximate_gradient,
            exact_pair_energy_hartree=float(exact_energy),
            fmm_pair_energy_hartree=float(approximate_energy),
        )
        result = result.add_exact_pair_correction(correction, fragments)
        corrections.append(correction)
    return result
