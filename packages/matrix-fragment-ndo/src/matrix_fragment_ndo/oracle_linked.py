"""ORACLE link-atom frames evaluated and differentiated in the parent frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .model import (
    FragmentNDOError,
    FragmentSpec,
    FragmentXTBReference,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
)
from .provider import build_short_range_single_ct_excitations


@dataclass(frozen=True)
class OracleLinkedFragmentSystem:
    """Disjoint synthetic QM frame plus ORACLE maps back to the parent atoms.

    The CT coordinate frame contains the capped fragment atoms, link
    hydrogens, and appended point-charge sites. The electronic basis contains
    only real and link atoms; embedding sites are coordinate-only centers.
    """

    parent_symbols: tuple[str, ...]
    parent_coordinates_angstrom: np.ndarray
    synthetic_symbols: tuple[str, ...]
    synthetic_coordinates_angstrom: np.ndarray
    coordinate_coordinates_angstrom: np.ndarray
    fragments: tuple[FragmentSpec, ...]
    topology_plan: object
    fragment_proposals: tuple[object, ...]
    frames: tuple[object, ...]
    reference: FragmentXTBReference

    def pullback_gradient(self, synthetic_gradient_hartree_per_bohr: np.ndarray) -> np.ndarray:
        """Pull a local-fragment gradient, including cap-H motion, to parent atoms."""
        from matrix_oracle.link_fragments import pullback_link_embedded_derivatives

        gradient = np.asarray(synthetic_gradient_hartree_per_bohr, dtype=float)
        if gradient.shape == (3 * len(self.coordinate_coordinates_angstrom),):
            gradient = gradient.reshape(-1, 3)
        if gradient.shape != self.coordinate_coordinates_angstrom.shape or not np.all(np.isfinite(gradient)):
            raise FragmentNDOError("synthetic gradient must be finite and match the linked fragment frame")
        parent_gradient = np.zeros_like(self.parent_coordinates_angstrom)
        offset = 0
        embedding_offset = len(self.synthetic_symbols)
        for frame in self.frames:
            nlocal_qm = len(frame.real_atoms) + len(frame.link_bonds)
            local_gradient = np.concatenate((
                gradient[offset:offset + nlocal_qm],
                gradient[embedding_offset:embedding_offset + len(frame.embedding_atoms)],
            ), axis=0)
            pulled = pullback_link_embedded_derivatives(
                frame, self.parent_coordinates_angstrom, local_gradient
            )
            parent_gradient[np.asarray(pulled.active_atoms, dtype=int)] += pulled.gradient
            offset += nlocal_qm
            embedding_offset += len(frame.embedding_atoms)
        if offset != len(self.synthetic_symbols):
            raise FragmentNDOError("linked-fragment coordinate map did not consume the expanded gradient")
        return parent_gradient

    def reference_gradient_hartree_per_bohr(self) -> np.ndarray:
        """Return the isolated capped-fragment reference gradient in parent coordinates."""
        return self.pullback_gradient(self.reference.gradient_hartree_per_bohr)


@dataclass(frozen=True)
class OracleLinkedCTResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray | None
    included_single_excitations: int
    synthetic_gradient_hartree_per_bohr: np.ndarray | None


@dataclass(frozen=True)
class OracleLinkedCTEvaluation:
    """Opt-in geometry-to-result entry point for ORACLE-linked fragment CT."""

    system: OracleLinkedFragmentSystem
    ct: OracleLinkedCTResult

    @property
    def energy_hartree(self) -> float:
        return self.system.reference.energy_hartree + self.ct.energy_hartree

    @property
    def gradient_hartree_per_bohr(self) -> np.ndarray:
        if self.ct.gradient_hartree_per_bohr is None:
            raise FragmentNDOError("gradient is unavailable for an energy-only CT evaluation")
        return self.system.reference_gradient_hartree_per_bohr() + self.ct.gradient_hartree_per_bohr


class _LocalizedOrbitalStateView:
    """Canonical fragment state with one coherent localized orbital frame."""

    def __init__(self, state: object, coefficients: np.ndarray, energies: np.ndarray) -> None:
        self._state = state
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.orbital_energies_hartree = np.asarray(energies, dtype=float)

    def __getattr__(self, name: str):
        return getattr(self._state, name)


def prepare_oracle_linked_fragment_reference(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    *,
    maximum_fragment_orbitals: int = 48,
    maximum_absolute_fragment_charge: float = 0.50,
    total_charge: int = 0,
    embedding_radius_angstrom: float = 0.10,
    plan: object | None = None,
    proposals: Sequence[object] | None = None,
) -> OracleLinkedFragmentSystem:
    """Perceive ORACLE cuts, cap them with H, and converge isolated fragments.

    Integer fragment charges use the nearest integer to the ORACLE estimated
    charge. Multiplicity follows the resulting GFN2 valence-electron parity.
    External point-charge environments are included in the fragment SCF and
    their analytic CPSCF response coordinates are appended to the CT frame.
    """
    from matrix_gfn2 import ELEMENT_SYMBOLS, GFN2Calculator
    from matrix_oracle import assemble_quasi_neutral_fragments, perceive_orbital_regions
    from matrix_oracle.link_fragments import prepare_link_embedded_fragments

    symbols = tuple(str(symbol) for symbol in atoms)
    parent_coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if (not symbols or parent_coordinates.shape != (len(symbols), 3)
            or not np.all(np.isfinite(parent_coordinates))):
        raise FragmentNDOError("parent geometry must be a finite atom_count by 3 array")
    parent_calculator = GFN2Calculator(symbols)
    if plan is None:
        plan = perceive_orbital_regions(
            parent_coordinates, parent_calculator._atomic_number_array
        )
    if tuple(int(value) for value in plan.atomic_numbers) != tuple(parent_calculator.atomic_numbers):
        raise FragmentNDOError("ORACLE topology plan does not match parent element identities")
    if proposals is None:
        proposals = assemble_quasi_neutral_fragments(
            plan,
            parent_calculator._basis_template.spherical_atom,
            maximum_fragment_orbitals=maximum_fragment_orbitals,
            maximum_absolute_charge=maximum_absolute_fragment_charge,
        )
    frames = prepare_link_embedded_fragments(
        plan, tuple(proposals), parent_coordinates,
        embedding_radius_angstrom=embedding_radius_angstrom,
    )

    synthetic_symbols: list[str] = []
    synthetic_coordinates: list[np.ndarray] = []
    fragments: list[FragmentSpec] = []
    cursor = 0
    for index, frame in enumerate(frames):
        local_symbols = tuple(ELEMENT_SYMBOLS[int(number) - 1] for number in frame.atomic_numbers)
        integer_charge = int(round(frame.estimated_fragment_charge))
        electron_probe = GFN2Calculator(local_symbols, charge=integer_charge)
        valence_electrons = float(np.sum(electron_probe._valence)) - integer_charge
        multiplicity = 1 if int(round(valence_electrons)) % 2 == 0 else 2
        stop = cursor + len(local_symbols)
        fragments.append(FragmentSpec(
            identifier=f"ORACLE-{index:04d}",
            atom_indices=tuple(range(cursor, stop)),
            charge=integer_charge,
            multiplicity=multiplicity,
        ))
        synthetic_symbols.extend(local_symbols)
        synthetic_coordinates.append(np.asarray(frame.coordinates_angstrom, dtype=float))
        cursor = stop
    if sum(fragment.charge for fragment in fragments) != int(total_charge):
        raise FragmentNDOError(
            "rounded ORACLE fragment charges do not conserve the requested total charge"
        )
    joined_coordinates = np.concatenate(synthetic_coordinates, axis=0)
    embedding_coordinates = tuple(np.asarray(frame.embedding_coordinates_angstrom, dtype=float) for frame in frames)
    embedding_charges = tuple(np.asarray(frame.embedding_charges_electron, dtype=float) for frame in frames)
    mapped_indices = []
    embedding_cursor = 0
    for frame in frames:
        indices = tuple(range(len(joined_coordinates) + embedding_cursor,
                              len(joined_coordinates) + embedding_cursor + len(frame.embedding_atoms)))
        mapped_indices.append(indices)
        embedding_cursor += len(frame.embedding_atoms)
    coordinate_coordinates = np.concatenate((joined_coordinates, *embedding_coordinates), axis=0)
    reference = evaluate_isolated_fragment_reference(
        tuple(synthetic_symbols), joined_coordinates, tuple(fragments),
        total_charge=total_charge,
        point_charge_coordinates_angstrom=embedding_coordinates,
        point_charges_electron=embedding_charges,
        point_charge_coordinate_indices=mapped_indices,
    )
    return OracleLinkedFragmentSystem(
        parent_symbols=symbols,
        parent_coordinates_angstrom=parent_coordinates.copy(),
        synthetic_symbols=tuple(synthetic_symbols),
        synthetic_coordinates_angstrom=joined_coordinates,
        coordinate_coordinates_angstrom=coordinate_coordinates,
        fragments=tuple(fragments),
        topology_plan=plan,
        fragment_proposals=tuple(proposals),
        frames=tuple(frames),
        reference=reference,
    )


def evaluate_oracle_linked_ct(
    system: OracleLinkedFragmentSystem,
    *,
    range_bohr: float,
    ct_cutoff_bohr: float,
    compute_gradient: bool = True,
    distance_kernel: str = "mataga_nishimoto",
    occupation_subspace_ct: bool = False,
    resolve_degenerate_ct_blocks: bool = True,
) -> OracleLinkedCTResult:
    """Evaluate short-range CT and optionally pull its analytic gradient.

    The energy-only mode skips CPSCF and returns ``None`` for both gradient
    fields; it is intended for finite-difference validation of the energy.
    ``occupation_subspace_ct`` opts into the broader complete occupation-block
    approximation. The default instead retains localized energy groups and
    resolves each group's full localized Fock block.
    """
    canonical_states = system.reference.fragment_orbital_states
    transforms = system.reference.localized_orbital_transforms
    if transforms is None or len(transforms) != len(canonical_states):
        raise FragmentNDOError("ORACLE-linked CT requires localized orbital transforms")
    localized_states = []
    for state, transform in zip(canonical_states, transforms, strict=True):
        rotation = np.asarray(transform, dtype=float)
        localized_coefficients = np.asarray(state.coefficients, dtype=float) @ rotation
        localized_energies = np.sum(
            np.asarray(state.orbital_energies_hartree)[:, None] * rotation**2,
            axis=0,
        )
        localized_states.append(
            _LocalizedOrbitalStateView(state, localized_coefficients, localized_energies)
        )
    localized_states = tuple(localized_states)
    if compute_gradient:
        from .response import analytic_fragment_responses

        responses = analytic_fragment_responses(
            system.reference, system.fragments, len(system.coordinate_coordinates_angstrom),
            point_charge_coordinate_indices=tuple(
                tuple(range(
                    len(system.synthetic_symbols) + sum(len(item.embedding_atoms) for item in system.frames[:index]),
                    len(system.synthetic_symbols) + sum(len(item.embedding_atoms) for item in system.frames[:index + 1]),
                ))
                for index in range(len(system.frames))
            ),
        )
        # Use one and the same localized frame for the value and its response.
        # The response routine differentiates its localized coefficients; mixing
        # those derivatives/centers with the separately stored reference frame
        # makes the CT derivative depend on two different orbital gauges.
        localized_states = tuple(
            _LocalizedOrbitalStateView(
                state,
                result.localized_orbital_coefficients,
                result.localized_orbital_energies_hartree,
            )
            for state, result in zip(canonical_states, responses, strict=True)
        )
        energy_gradients = tuple(
            result.localized_orbital_energy_gradient_hartree_per_bohr for result in responses
        )
        coefficient_gradients = tuple(
            result.localized_orbital_coefficient_gradient_per_bohr for result in responses
        )
        pair_centers = tuple(result.localized_orbital_centers_bohr for result in responses)
        pair_center_gradients = tuple(
            result.localized_orbital_center_gradient_per_bohr for result in responses
        )
        localized_focks = tuple(result.localized_orbital_fock_hartree for result in responses)
        localized_fock_gradients = tuple(
            result.localized_orbital_fock_gradient_hartree_per_bohr for result in responses
        )
    else:
        pair_centers = system.reference.localized_orbital_centers_bohr
        if pair_centers is None:
            raise FragmentNDOError("ORACLE-linked CT requires localized orbital centers")
        pair_center_gradients = None
        ncoordinate = 3 * len(system.coordinate_coordinates_angstrom)
        energy_gradients = tuple(
            np.zeros((len(state.orbital_energies_hartree), ncoordinate))
            for state in localized_states
        )
        coefficient_gradients = tuple(
            np.zeros((len(state.orbital_energies_hartree), state.nao, ncoordinate))
            for state in localized_states
        )
        localized_focks = tuple(
            np.asarray(transform, dtype=float).T
            @ (np.asarray(state.orbital_energies_hartree)[:, None]
               * np.asarray(transform, dtype=float))
            for state, transform in zip(canonical_states, transforms, strict=True)
        )
        localized_fock_gradients = tuple(
            np.zeros((state.nmo, state.nmo, ncoordinate)) for state in canonical_states
        )
    excitations = build_short_range_single_ct_excitations(
        system.fragments,
        localized_states,
        system.coordinate_coordinates_angstrom * 1.8897261246257702,
        range_bohr=range_bohr,
        cutoff_bohr=max(float(ct_cutoff_bohr), 1.0e-8),
        ct_cutoff_bohr=ct_cutoff_bohr,
        orbital_centers_bohr=pair_centers,
        orbital_energy_gradients=energy_gradients,
        orbital_coefficient_gradients=coefficient_gradients,
        orbital_pair_centers_bohr=pair_centers,
        orbital_pair_center_gradients_per_bohr=pair_center_gradients,
        localized_fock_matrices_hartree=(localized_focks if resolve_degenerate_ct_blocks else None),
        localized_fock_gradients_hartree_per_bohr=(
            localized_fock_gradients if resolve_degenerate_ct_blocks else None
        ),
        distance_kernel=distance_kernel,
        orbital_centroid_degeneracy_tolerance_hartree=1.0e-3,
        orbital_energy_degeneracy_tolerance_hartree=1.0e-3,
        occupation_subspace_ct=occupation_subspace_ct,
    )
    correction = evaluate_perturbative_correction(
        excitations,
        fragment_count=len(system.fragments),
        coordinate_count=system.coordinate_coordinates_angstrom.size,
    )
    if not compute_gradient:
        return OracleLinkedCTResult(
            energy_hartree=correction.energy_hartree,
            gradient_hartree_per_bohr=None,
            included_single_excitations=correction.included_single_excitations,
            synthetic_gradient_hartree_per_bohr=None,
        )
    synthetic_gradient = correction.gradient_hartree_per_bohr.reshape(-1, 3)
    return OracleLinkedCTResult(
        energy_hartree=correction.energy_hartree,
        gradient_hartree_per_bohr=system.pullback_gradient(synthetic_gradient),
        included_single_excitations=correction.included_single_excitations,
        synthetic_gradient_hartree_per_bohr=synthetic_gradient,
    )


def evaluate_oracle_linked_fragment_ct(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    *,
    range_bohr: float,
    ct_cutoff_bohr: float,
    distance_kernel: str = "mataga_nishimoto",
    maximum_fragment_orbitals: int = 48,
    maximum_absolute_fragment_charge: float = 0.50,
    total_charge: int = 0,
    embedding_radius_angstrom: float = 12.0,
    plan: object | None = None,
    proposals: Sequence[object] | None = None,
) -> OracleLinkedCTEvaluation:
    """Run ORACLE perception, link/embedding setup, fragment SCFs, and CT.

    This is an explicit experimental entry point. It does not alter or route
    the production GFN2 calculator.
    """
    system = prepare_oracle_linked_fragment_reference(
        atoms,
        coordinates_angstrom,
        maximum_fragment_orbitals=maximum_fragment_orbitals,
        maximum_absolute_fragment_charge=maximum_absolute_fragment_charge,
        total_charge=total_charge,
        embedding_radius_angstrom=embedding_radius_angstrom,
        plan=plan,
        proposals=proposals,
    )
    ct = evaluate_oracle_linked_ct(
        system, range_bohr=range_bohr, ct_cutoff_bohr=ct_cutoff_bohr,
        distance_kernel=distance_kernel,
    )
    return OracleLinkedCTEvaluation(system, ct)
