"""GFN2-parameterized frozen-charge interfragment NDO provider."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np

from .model import (
    FragmentNDOError,
    FragmentSpec,
    FragmentXTBReference,
    FrozenNDOInteraction,
    NDOExcitation,
    short_range_damped_single_excitation,
    validate_partition,
)


@dataclass(frozen=True)
class PairSparsityReport:
    atom_count: int
    possible_cross_fragment_pairs: int
    geometry_candidate_pairs: int
    active_cross_fragment_pairs: int
    active_fragment_pairs: int
    cutoff_bohr: float

    @property
    def cross_fragment_fill_fraction(self) -> float:
        return (
            self.active_cross_fragment_pairs / self.possible_cross_fragment_pairs
            if self.possible_cross_fragment_pairs else 0.0
        )


@dataclass(frozen=True)
class FragmentPairGraph:
    atom_pairs_by_fragment: dict[tuple[int, int], tuple[tuple[int, int], ...]]
    report: PairSparsityReport


@dataclass(frozen=True)
class CTIntegralWorkReport:
    """Number of full-local and rank-pruned contracted AO overlap integrals."""

    max_aos_per_orbital: int | None
    possible_local_ao_pairs: int
    evaluated_contracted_overlaps: int

    @property
    def integral_fraction(self) -> float:
        return (
            self.evaluated_contracted_overlaps / self.possible_local_ao_pairs
            if self.possible_local_ao_pairs else 0.0
        )


def build_fragment_pair_graph(
    coordinates_bohr: np.ndarray,
    fragments: Sequence[FragmentSpec],
    *,
    cutoff_bohr: float,
) -> FragmentPairGraph:
    """Build only cross-fragment atom pairs inside the explicit spatial cutoff."""
    from matrix_gfn2.kernels import sparse_pair_geometry

    coordinates = np.asarray(coordinates_bohr, dtype=float)
    cutoff = float(cutoff_bohr)
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise FragmentNDOError("pair cutoff must be positive and finite")
    fragment_of_atom = np.full(len(coordinates), -1, dtype=int)
    for index, fragment in enumerate(fragments):
        fragment_of_atom[np.asarray(fragment.atom_indices, dtype=int)] = index
    if np.any(fragment_of_atom < 0):
        raise FragmentNDOError("pair graph requires a complete fragment partition")
    spatial = sparse_pair_geometry(coordinates, cutoff_bohr=cutoff)
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = {}
    cross_count = 0
    possible_cross = sum(
        len(left.atom_indices) * len(right.atom_indices)
        for left, right in combinations(fragments, 2)
    )
    for a, b in zip(spatial.left, spatial.right, strict=True):
        fa, fb = int(fragment_of_atom[a]), int(fragment_of_atom[b])
        if fa == fb:
            continue
        cross_count += 1
        edge = (min(fa, fb), max(fa, fb))
        atom_pair = (int(a), int(b)) if fa < fb else (int(b), int(a))
        grouped.setdefault(edge, []).append(atom_pair)
    frozen = {key: tuple(value) for key, value in grouped.items()}
    return FragmentPairGraph(
        frozen,
        PairSparsityReport(
            atom_count=len(coordinates),
            possible_cross_fragment_pairs=possible_cross,
            geometry_candidate_pairs=len(spatial.left),
            active_cross_fragment_pairs=cross_count,
            active_fragment_pairs=len(frozen),
            cutoff_bohr=cutoff,
        ),
    )


def _cartesian_functions(state: object, atom_map: Sequence[int], coordinates_bohr: np.ndarray):
    from matrix_gfn2.basis import ContractedGaussian, GaussianPrimitive

    basis = state.basis
    powers = {
        1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 1, 0), 4: (0, 0, 1),
        5: (2, 0, 0), 6: (0, 2, 0), 7: (0, 0, 2), 8: (1, 1, 0),
        9: (1, 0, 1), 10: (0, 1, 1),
    }
    functions = []
    mapping = np.asarray(atom_map, dtype=int)
    for index, (atom, type_code) in enumerate(zip(basis.cartesian_atom, basis.cartesian_type, strict=True)):
        start, stop = basis.primitive_offsets[index:index + 2]
        primitives = tuple(
            GaussianPrimitive(float(alpha), float(coefficient))
            for alpha, coefficient in zip(
                basis.primitive_exponents[start:stop],
                basis.primitive_coefficients[start:stop], strict=True,
            )
        )
        angular = powers[int(type_code)]
        shell = f"{sum(angular) + 1}{'spd'[sum(angular)]}"
        functions.append(ContractedGaussian(
            center_bohr=tuple(coordinates_bohr[mapping[int(atom)]]),
            angular=angular,
            primitives=primitives,
            atom_index=int(atom),
            shell=shell,
            slater_exponent=1.0,
        ))
    return tuple(functions)


def _cross_overlap_and_derivative(
    state_a, state_b, atom_map_a, atom_map_b, coordinates_bohr, allowed_atom_pairs,
    support_a=None, support_b=None, coefficient_gradient_a=None,
    coefficient_gradient_b=None,
):
    from matrix_gfn2.basis import contracted_overlap, contracted_overlap_gradient

    atom_count = len(coordinates_bohr)
    cart_a = _cartesian_functions(state_a, atom_map_a, coordinates_bohr)
    cart_b = _cartesian_functions(state_b, atom_map_b, coordinates_bohr)
    transform_a = np.asarray(state_a.basis.spherical_to_cartesian, dtype=float)
    transform_b = np.asarray(state_b.basis.spherical_to_cartesian, dtype=float)
    map_a = np.asarray(atom_map_a, dtype=int)
    map_b = np.asarray(atom_map_b, dtype=int)
    allowed = set(allowed_atom_pairs)
    coefficients_a = transform_a @ np.asarray(state_a.coefficients, dtype=float)
    coefficients_b = transform_b @ np.asarray(state_b.coefficients, dtype=float)
    coordinate_count = 3 * atom_count
    derivative_a = np.zeros((coordinate_count, *coefficients_a.shape))
    derivative_b = np.zeros((coordinate_count, *coefficients_b.shape))
    if coefficient_gradient_a is not None:
        derivative_a = np.einsum(
            "cs,asp->pca", transform_a,
            np.asarray(coefficient_gradient_a, dtype=float), optimize=True,
        )
    if coefficient_gradient_b is not None:
        derivative_b = np.einsum(
            "cs,asp->pca", transform_b,
            np.asarray(coefficient_gradient_b, dtype=float), optimize=True,
        )
    mo_overlap = np.zeros((coefficients_a.shape[1], coefficients_b.shape[1]))
    mo_overlap_gradient = np.zeros((3 * atom_count, *mo_overlap.shape))
    integral_count = 0
    indices_a = np.arange(len(cart_a)) if support_a is None else np.flatnonzero(support_a)
    indices_b = np.arange(len(cart_b)) if support_b is None else np.flatnonzero(support_b)
    for i in indices_a:
        left = cart_a[int(i)]
        for j in indices_b:
            right = cart_b[int(j)]
            if (int(map_a[left.atom_index]), int(map_b[right.atom_index])) not in allowed:
                continue
            value = contracted_overlap(left, right)
            integral_count += 1
            dleft, dright = contracted_overlap_gradient(left, right)
            mo_weight = np.outer(coefficients_a[i], coefficients_b[j])
            mo_overlap += value * mo_weight
            mo_overlap_gradient += value * (
                np.einsum("pi,j->pij", derivative_a[:, i, :], coefficients_b[j])
                + np.einsum("i,pj->pij", coefficients_a[i], derivative_b[:, j, :])
            )
            atom_a = int(map_a[left.atom_index])
            atom_b = int(map_b[right.atom_index])
            rows_a = slice(3 * atom_a, 3 * atom_a + 3)
            rows_b = slice(3 * atom_b, 3 * atom_b + 3)
            mo_overlap_gradient[rows_a] += dleft[:, None, None] * mo_weight[None]
            mo_overlap_gradient[rows_b] += dright[:, None, None] * mo_weight[None]
    return mo_overlap, mo_overlap_gradient, integral_count


def _dominant_cartesian_support(state: object, *, max_aos_per_orbital: int | None) -> np.ndarray | None:
    if max_aos_per_orbital is None:
        return None
    transform = np.asarray(state.basis.spherical_to_cartesian, dtype=float)
    cartesian_coefficients = transform @ np.asarray(state.coefficients, dtype=float)
    support = np.zeros(cartesian_coefficients.shape[0], dtype=bool)
    keep = min(max_aos_per_orbital, cartesian_coefficients.shape[0])
    for orbital in range(cartesian_coefficients.shape[1]):
        selected = np.argsort(
            -np.abs(cartesian_coefficients[:, orbital]), kind="stable"
        )[:keep]
        support[selected] = True
    return support


def _possible_local_ao_pairs(state_a, state_b, atom_map_a, atom_map_b, atom_pairs) -> int:
    map_a = np.asarray(atom_map_a, dtype=int)
    map_b = np.asarray(atom_map_b, dtype=int)
    count_a = np.bincount(
        map_a[np.asarray(state_a.basis.cartesian_atom, dtype=int)], minlength=int(np.max(map_a)) + 1
    )
    count_b = np.bincount(
        map_b[np.asarray(state_b.basis.cartesian_atom, dtype=int)], minlength=int(np.max(map_b)) + 1
    )
    return sum(int(count_a[a] * count_b[b]) for a, b in atom_pairs)


def _orbital_energy_groups(indices: np.ndarray, energies: np.ndarray, tolerance: float) -> tuple[np.ndarray, ...]:
    """Cluster same-occupation orbitals whose energy splittings are unresolved."""
    ordered = sorted((int(index) for index in indices), key=lambda index: (energies[index], index))
    groups: list[list[int]] = []
    for index in ordered:
        if not groups or energies[index] - energies[groups[-1][-1]] > tolerance:
            groups.append([index])
        else:
            groups[-1].append(index)
    return tuple(np.asarray(group, dtype=int) for group in groups)


def _localized_block_ct_energy_gradient(
    donor_fock: np.ndarray,
    acceptor_fock: np.ndarray,
    overlap: np.ndarray,
    donor_fock_gradient: np.ndarray,
    acceptor_fock_gradient: np.ndarray,
    overlap_gradient: np.ndarray,
    *,
    minimum_gap_hartree: float = 1.0e-6,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Evaluate one localized donor/acceptor block without diagonal-gauge loss."""
    fd = np.asarray(donor_fock, dtype=float)
    fa = np.asarray(acceptor_fock, dtype=float)
    s = np.asarray(overlap, dtype=float)
    dfd = np.asarray(donor_fock_gradient, dtype=float)
    dfa = np.asarray(acceptor_fock_gradient, dtype=float)
    ds = np.asarray(overlap_gradient, dtype=float)
    nd, na = len(fd), len(fa)
    if fd.shape != (nd, nd) or fa.shape != (na, na) or s.shape != (nd, na):
        raise FragmentNDOError("localized CT Fock and overlap blocks have incompatible dimensions")
    if (dfd.ndim != 3 or dfd.shape[1:] != fd.shape or dfa.shape != (dfd.shape[0], na, na)
            or ds.shape != (dfd.shape[0], nd, na)):
        raise FragmentNDOError("localized CT block response arrays have incompatible dimensions")
    fd = 0.5 * (fd + fd.T)
    fa = 0.5 * (fa + fa.T)
    dfd = 0.5 * (dfd + np.swapaxes(dfd, 1, 2))
    dfa = 0.5 * (dfa + np.swapaxes(dfa, 1, 2))
    donor_energies, donor_vectors = np.linalg.eigh(fd)
    acceptor_energies, acceptor_vectors = np.linalg.eigh(fa)
    gaps = acceptor_energies[:, None] - donor_energies[None, :]
    if np.any(gaps <= minimum_gap_hartree):
        raise FragmentNDOError(
            "localized CT subspace contains a nonpositive or intruder-state orbital gap"
        )
    transfer = 0.5 * (fd @ s + s @ fa)
    transfer_eigen = donor_vectors.T @ transfer @ acceptor_vectors
    energy = -float(np.sum(transfer_eigen**2 / gaps.T))
    response_eigen = (transfer_eigen / gaps.T).T
    response = acceptor_vectors @ response_eigen @ donor_vectors.T
    gap = float(np.mean(acceptor_energies) - np.mean(donor_energies))
    if gap <= minimum_gap_hartree:
        raise FragmentNDOError("localized CT block has an intruder-state mean gap")
    gap_gradient = (
        np.trace(dfa, axis1=1, axis2=2) / na
        - np.trace(dfd, axis1=1, axis2=2) / nd
    )
    gradient = np.zeros(dfd.shape[0], dtype=float)
    for coordinate in range(len(gradient)):
        dtransfer = 0.5 * (
            dfd[coordinate] @ s
            + fd @ ds[coordinate]
            + ds[coordinate] @ fa
            + s @ dfa[coordinate]
        )
        gradient[coordinate] = (
            -2.0 * float(np.sum(response * dtransfer.T))
            + float(np.einsum("ad,ab,bd->", response, dfa[coordinate], response))
            - float(np.einsum("ad,ab,bd->", response, response, dfd[coordinate]))
        )
    return energy, gradient, gap, gap_gradient


def _merge_fock_coupled_groups(
    groups: tuple[np.ndarray, ...],
    fock: np.ndarray,
    mixing_tolerance: float,
) -> tuple[np.ndarray, ...]:
    """Merge localized energy groups whose omitted Fock mixing is material."""
    if len(groups) < 2:
        return groups
    adjacency = [set((index,)) for index in range(len(groups))]
    fock_matrix = np.asarray(fock, dtype=float)
    for left in range(len(groups)):
        for right in range(left + 1, len(groups)):
            block = fock_matrix[np.ix_(groups[left], groups[right])]
            left_energy = np.linalg.eigvalsh(
                fock_matrix[np.ix_(groups[left], groups[left])]
            )
            right_energy = np.linalg.eigvalsh(
                fock_matrix[np.ix_(groups[right], groups[right])]
            )
            separation = float(np.min(np.abs(left_energy[:, None] - right_energy[None, :])))
            mixing_ratio = float(np.linalg.norm(block)) / max(separation, 1.0e-6)
            if mixing_ratio >= mixing_tolerance:
                adjacency[left].add(right)
                adjacency[right].add(left)
    components: list[set[int]] = []
    unseen = set(range(len(groups)))
    while unseen:
        seed = unseen.pop()
        component = {seed}
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency[current] & unseen:
                unseen.remove(neighbor)
                component.add(neighbor)
                frontier.append(neighbor)
        components.append(component)
    return tuple(
        np.sort(np.concatenate([groups[index] for index in sorted(component)]))
        for component in components
    )


def build_short_range_single_ct_excitations(
    fragments: Sequence[FragmentSpec],
    orbital_states: Sequence[object],
    coordinates_bohr: np.ndarray,
    *,
    range_bohr: float,
    cutoff_bohr: float,
    ct_cutoff_bohr: float | None = None,
    orbital_centers_bohr: Sequence[np.ndarray] | None = None,
    fragment_reference: FragmentXTBReference | None = None,
    orbital_energy_gradients: Sequence[np.ndarray],
    orbital_coefficient_gradients: Sequence[np.ndarray] | None = None,
    orbital_pair_centers_bohr: Sequence[np.ndarray] | None = None,
    orbital_pair_center_gradients_per_bohr: Sequence[np.ndarray] | None = None,
    localized_fock_matrices_hartree: Sequence[np.ndarray] | None = None,
    localized_fock_gradients_hartree_per_bohr: Sequence[np.ndarray] | None = None,
    distance_kernel: str = "mataga_nishimoto",
    orbital_centroid_degeneracy_tolerance_hartree: float = 1.0e-7,
    orbital_energy_degeneracy_tolerance_hartree: float = 0.0,
    occupation_subspace_ct: bool = False,
    localized_fock_group_mixing_tolerance: float = 1.0e-2,
    max_aos_per_orbital: int | None = None,
    return_work_report: bool = False,
) -> tuple[NDOExcitation, ...] | tuple[tuple[NDOExcitation, ...], CTIntegralWorkReport]:
    """Build overlap-driven GFN2-fragment mono-CT terms and analytic gradients.

    The transfer matrix element is the first-order NDO/Hückel estimate
    ``(eps_i + eps_a) S_ia / 2`` between occupied donor and virtual acceptor
    fragment orbitals. Orbital-energy derivatives are explicit inputs with
    shape ``(nmo, 3 * natoms)``; this keeps the Hellmann--Feynman/response
    derivative visible at the interface rather than replacing it silently.
    Basis overlap derivatives and the short-range damping derivative are
    evaluated analytically here. Orbital channel screening is used only when
    explicit localized orbital centers are supplied. Without them, all
    interfragment occupied-to-virtual channels are retained.
    """
    coordinates = np.asarray(coordinates_bohr, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates_bohr must be a finite natoms by 3 array")
    if len(fragments) != len(orbital_states) or len(fragments) != len(orbital_energy_gradients):
        raise FragmentNDOError("fragment, orbital-state, and energy-gradient counts differ")
    if fragment_reference is not None:
        if orbital_centers_bohr is not None:
            raise FragmentNDOError("pass a fragment reference or explicit centers, not both")
        if (len(fragment_reference.fragment_orbital_states) != len(orbital_states)
                or any(a is not b for a, b in zip(
                    fragment_reference.fragment_orbital_states, orbital_states, strict=True
                ))):
            raise FragmentNDOError("fragment reference does not own the supplied orbital states")
        orbital_centers_bohr = fragment_reference.localized_orbital_centers_bohr
        if orbital_coefficient_gradients is None:
            from .response import analytic_fragment_responses

            responses = analytic_fragment_responses(
                fragment_reference, fragments, len(coordinates)
            )
            orbital_coefficient_gradients = tuple(
                response.orbital_coefficient_gradient_per_bohr
                for response in responses
            )
    if orbital_coefficient_gradients is not None and len(orbital_coefficient_gradients) != len(fragments):
        raise FragmentNDOError("MO coefficient-gradient arrays must match the fragment count")
    if (localized_fock_matrices_hartree is None) != (
        localized_fock_gradients_hartree_per_bohr is None
    ):
        raise FragmentNDOError("localized CT Fock matrices and gradients must be supplied together")
    if max_aos_per_orbital is not None:
        try:
            ao_rank = int(max_aos_per_orbital)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FragmentNDOError("max_aos_per_orbital must be a positive integer or None") from exc
        if ao_rank < 1 or ao_rank != max_aos_per_orbital:
            raise FragmentNDOError("max_aos_per_orbital must be a positive integer or None")
        max_aos_per_orbital = ao_rank
    coordinate_count = coordinates.size
    centroid_tolerance = float(orbital_centroid_degeneracy_tolerance_hartree)
    if not np.isfinite(centroid_tolerance) or centroid_tolerance < 0.0:
        raise FragmentNDOError("orbital-centroid degeneracy tolerance must be finite and nonnegative")
    energy_degeneracy_tolerance = float(orbital_energy_degeneracy_tolerance_hartree)
    if not np.isfinite(energy_degeneracy_tolerance) or energy_degeneracy_tolerance < 0.0:
        raise FragmentNDOError("orbital-energy degeneracy tolerance must be finite and nonnegative")
    fock_mixing_tolerance = float(localized_fock_group_mixing_tolerance)
    if not np.isfinite(fock_mixing_tolerance) or fock_mixing_tolerance <= 0.0:
        raise FragmentNDOError("localized-Fock mixing tolerance must be positive and finite")
    energies = []
    gradients = []
    coefficient_gradients = []
    coefficient_inputs = (
        (None,) * len(orbital_states)
        if orbital_coefficient_gradients is None else orbital_coefficient_gradients
    )
    pair_centers = None if orbital_pair_centers_bohr is None else tuple(
        np.asarray(value, dtype=float) for value in orbital_pair_centers_bohr
    )
    pair_center_gradients = (
        None if orbital_pair_center_gradients_per_bohr is None else tuple(
            np.asarray(value, dtype=float) for value in orbital_pair_center_gradients_per_bohr
        )
    )
    if pair_centers is not None:
        if len(pair_centers) != len(orbital_states) or any(
            value.shape != (len(state.orbital_energies_hartree), 3)
            or not np.all(np.isfinite(value))
            for state, value in zip(orbital_states, pair_centers, strict=True)
        ):
            raise FragmentNDOError("canonical donor/acceptor orbital centers have invalid dimensions")
    if pair_center_gradients is not None:
        if pair_centers is None or len(pair_center_gradients) != len(orbital_states) or any(
            value.shape != (len(state.orbital_energies_hartree), 3, coordinate_count)
            or not np.all(np.isfinite(value))
            for state, value in zip(orbital_states, pair_center_gradients, strict=True)
        ):
            raise FragmentNDOError("canonical orbital-center gradients have invalid dimensions")
    for state, derivative, coefficient_derivative in zip(
        orbital_states, orbital_energy_gradients, coefficient_inputs, strict=True
    ):
        energy = np.asarray(state.orbital_energies_hartree, dtype=float)
        gradient = np.asarray(derivative, dtype=float)
        if gradient.shape != (len(energy), coordinate_count) or not np.all(np.isfinite(gradient)):
            raise FragmentNDOError("each MO energy-gradient array must have shape nmo by 3*natoms")
        energies.append(energy)
        gradients.append(gradient)
        if coefficient_derivative is None:
            coefficient_gradients.append(None)
        else:
            coefficient_gradient = np.asarray(coefficient_derivative, dtype=float)
            if (coefficient_gradient.shape != (len(energy), state.nao, coordinate_count)
                    or not np.all(np.isfinite(coefficient_gradient))):
                raise FragmentNDOError(
                    "each MO coefficient-gradient array must have shape nmo by nao by 3*natoms"
                )
            coefficient_gradients.append(coefficient_gradient)
    localized_focks = None
    localized_fock_gradients = None
    if localized_fock_matrices_hartree is not None:
        if (len(localized_fock_matrices_hartree) != len(orbital_states)
                or len(localized_fock_gradients_hartree_per_bohr) != len(orbital_states)):
            raise FragmentNDOError("localized Fock data must match the fragment count")
        localized_focks = tuple(
            np.asarray(value, dtype=float) for value in localized_fock_matrices_hartree
        )
        localized_fock_gradients = tuple(
            np.asarray(value, dtype=float)
            for value in localized_fock_gradients_hartree_per_bohr
        )
        for state, fock, derivative in zip(
            orbital_states, localized_focks, localized_fock_gradients, strict=True
        ):
            nmo = len(state.orbital_energies_hartree)
            if (fock.shape != (nmo, nmo) or derivative.shape != (nmo, nmo, coordinate_count)
                    or not np.all(np.isfinite(fock)) or not np.all(np.isfinite(derivative))):
                raise FragmentNDOError("localized Fock data have invalid dimensions or values")
    ct_cutoff = min(float(cutoff_bohr), 3.0 * float(range_bohr))
    if ct_cutoff_bohr is not None:
        ct_cutoff = float(ct_cutoff_bohr)
    if not np.isfinite(ct_cutoff) or ct_cutoff <= 0.0:
        raise FragmentNDOError("CT pair cutoff must be positive and finite")
    centers = None
    if orbital_centers_bohr is not None:
        if len(orbital_centers_bohr) != len(fragments):
            raise FragmentNDOError("orbital-center arrays must match the fragment count")
        centers = tuple(np.asarray(value, dtype=float) for value in orbital_centers_bohr)
        for state, value in zip(orbital_states, centers, strict=True):
            if value.shape != (len(state.orbital_energies_hartree), 3) or not np.all(np.isfinite(value)):
                raise FragmentNDOError("each orbital-center array must have shape nmo by 3 and be finite")
    occupation_arrays = tuple(
        np.asarray(state.alpha_occupations, dtype=float)
        + np.asarray(state.beta_occupations, dtype=float)
        for state in orbital_states
    )
    occupied_indices = tuple(np.flatnonzero(value > 1.0e-8) for value in occupation_arrays)
    virtual_indices = tuple(np.flatnonzero(value < 2.0 - 1.0e-8) for value in occupation_arrays)
    group_centers: list[np.ndarray] = []
    group_fragments: list[int] = []
    group_kind: list[int] = []  # zero: occupied centroid; one: virtual centroid
    if centers is not None:
        for fragment_index, (orbital_centers, occ, virt) in enumerate(
            zip(centers, occupied_indices, virtual_indices, strict=True)
        ):
            if len(occ):
                group_centers.append(np.mean(orbital_centers[occ], axis=0))
                group_fragments.append(fragment_index)
                group_kind.append(0)
            if len(virt):
                group_centers.append(np.mean(orbital_centers[virt], axis=0))
                group_fragments.append(fragment_index)
                group_kind.append(1)
    edge_transitions: dict[tuple[int, int], dict[tuple[int, int], set[tuple[int, int]]]] = {}
    nearby_pairs = ()
    if centers is None:
        for left in range(len(fragments)):
            for right in range(left + 1, len(fragments)):
                edge_transitions[(left, right)] = {
                    (left, right): {
                        (int(i), int(a)) for i in occupied_indices[left]
                        for a in virtual_indices[right]
                    },
                    (right, left): {
                        (int(i), int(a)) for i in occupied_indices[right]
                        for a in virtual_indices[left]
                    },
                }
    else:
        center_coordinates = np.asarray(group_centers, dtype=float).reshape(-1, 3)
        from matrix_gfn2.kernels import sparse_pair_geometry
        nearby = sparse_pair_geometry(center_coordinates, cutoff_bohr=ct_cutoff)
        nearby_pairs = zip(nearby.left, nearby.right, strict=True)
    for row, column in nearby_pairs:
        fragment_a, fragment_b = group_fragments[row], group_fragments[column]
        if fragment_a == fragment_b:
            continue
        kind_a, kind_b = group_kind[row], group_kind[column]
        if kind_a == kind_b:
            continue
        edge = (min(fragment_a, fragment_b), max(fragment_a, fragment_b))
        directions = edge_transitions.setdefault(edge, {})
        if kind_a == 0 and kind_b == 1:
            directions.setdefault((fragment_a, fragment_b), set()).update(
                (int(i), int(a)) for i in occupied_indices[fragment_a]
                for a in virtual_indices[fragment_b]
            )
        elif kind_a == 1 and kind_b == 0:
            directions.setdefault((fragment_b, fragment_a), set()).update(
                (int(i), int(a)) for i in occupied_indices[fragment_b]
                for a in virtual_indices[fragment_a]
            )
    excitations: list[NDOExcitation] = []
    possible_integrals = 0
    evaluated_integrals = 0
    for donor_index, acceptor_index in edge_transitions:
        state_a, state_b = orbital_states[donor_index], orbital_states[acceptor_index]
        # Once an orbital-neighbor edge is selected, retain its full AO block.
        atom_pairs = tuple(
            (int(atom_a), int(atom_b))
            for atom_a in fragments[donor_index].atom_indices
            for atom_b in fragments[acceptor_index].atom_indices
        )
        support_a = _dominant_cartesian_support(
            state_a, max_aos_per_orbital=max_aos_per_orbital
        )
        support_b = _dominant_cartesian_support(
            state_b, max_aos_per_orbital=max_aos_per_orbital
        )
        possible_integrals += _possible_local_ao_pairs(
            state_a, state_b, fragments[donor_index].atom_indices,
            fragments[acceptor_index].atom_indices, atom_pairs,
        )
        mo_overlap, mo_overlap_gradient, integral_count = _cross_overlap_and_derivative(
            state_a, state_b, fragments[donor_index].atom_indices,
            fragments[acceptor_index].atom_indices, coordinates, atom_pairs,
            support_a, support_b,
            coefficient_gradients[donor_index],
            coefficient_gradients[acceptor_index],
        )
        evaluated_integrals += integral_count
        for donor, acceptor in ((donor_index, acceptor_index), (acceptor_index, donor_index)):
            selected_transitions = edge_transitions[(donor_index, acceptor_index)].get(
                (donor, acceptor), set()
            )
            if not selected_transitions:
                continue
            if donor == donor_index:
                overlap_mo = mo_overlap
                overlap_gradient_mo = mo_overlap_gradient
            else:
                overlap_mo = mo_overlap.T
                overlap_gradient_mo = np.transpose(mo_overlap_gradient, (0, 2, 1))
            # A localized occupied/virtual manifold is a subspace, not a
            # collection of individually meaningful eigenvectors.  In this
            # mode the CT norm and centroid are evaluated for the full
            # occupation block, making them invariant to rotations (including
            # rotations selected differently at an orbital degeneracy).
            donor_groups = (
                (occupied_indices[donor],) if occupation_subspace_ct else
                _orbital_energy_groups(
                    occupied_indices[donor], energies[donor], energy_degeneracy_tolerance
                )
            )
            acceptor_groups = (
                (virtual_indices[acceptor],) if occupation_subspace_ct else
                _orbital_energy_groups(
                    virtual_indices[acceptor], energies[acceptor], energy_degeneracy_tolerance
                )
            )
            if localized_focks is not None and not occupation_subspace_ct:
                donor_groups = _merge_fock_coupled_groups(
                    donor_groups, localized_focks[donor], fock_mixing_tolerance
                )
                acceptor_groups = _merge_fock_coupled_groups(
                    acceptor_groups, localized_focks[acceptor], fock_mixing_tolerance
                )
            for donor_group in donor_groups:
                for acceptor_group in acceptor_groups:
                    if not any((int(i), int(a)) in selected_transitions
                               for i in donor_group for a in acceptor_group):
                        continue
                    if pair_centers is not None:
                        donor_cluster = donor_group
                        acceptor_cluster = acceptor_group
                        donor_center = np.mean(pair_centers[donor][donor_cluster], axis=0)
                        acceptor_center = np.mean(pair_centers[acceptor][acceptor_cluster], axis=0)
                        center_delta = donor_center - acceptor_center
                        if pair_center_gradients is not None:
                            donor_center_gradient = np.mean(
                                pair_center_gradients[donor][donor_cluster], axis=0
                            )
                            acceptor_center_gradient = np.mean(
                                pair_center_gradients[acceptor][acceptor_cluster], axis=0
                            )
                        else:
                            donor_center_gradient = np.zeros((3, coordinate_count))
                            acceptor_center_gradient = np.zeros((3, coordinate_count))
                    else:
                        atoms_donor = np.asarray(fragments[donor].atom_indices, dtype=int)
                        atoms_acceptor = np.asarray(fragments[acceptor].atom_indices, dtype=int)
                        center_delta = coordinates[atoms_donor].mean(axis=0) - coordinates[atoms_acceptor].mean(axis=0)
                        donor_center_gradient = np.zeros((3, coordinate_count))
                        acceptor_center_gradient = np.zeros((3, coordinate_count))
                        for atom in atoms_donor:
                            donor_center_gradient[:, 3 * atom:3 * atom + 3] = np.eye(3) / len(atoms_donor)
                        for atom in atoms_acceptor:
                            acceptor_center_gradient[:, 3 * atom:3 * atom + 3] = np.eye(3) / len(atoms_acceptor)
                    distance = float(np.linalg.norm(center_delta))
                    if distance <= 1.0e-12:
                        raise FragmentNDOError("donor and acceptor orbital centroids cannot coincide")
                    distance_gradient = center_delta / distance @ (
                        donor_center_gradient - acceptor_center_gradient
                    )
                    overlap_block = overlap_mo[np.ix_(donor_group, acceptor_group)]
                    overlap_gradient_block = overlap_gradient_mo[:, donor_group[:, None], acceptor_group]
                    if localized_focks is None:
                        donor_energy = float(np.mean(energies[donor][donor_group]))
                        acceptor_energy = float(np.mean(energies[acceptor][acceptor_group]))
                        gap = acceptor_energy - donor_energy
                        if gap <= 1.0e-6:
                            continue
                        donor_energy_gradient = np.mean(gradients[donor][donor_group], axis=0)
                        acceptor_energy_gradient = np.mean(gradients[acceptor][acceptor_group], axis=0)
                        gap_gradient = acceptor_energy_gradient - donor_energy_gradient
                        coupling_prefactor = 0.5 * (donor_energy + acceptor_energy)
                        overlap_norm = float(np.linalg.norm(overlap_block))
                        if overlap_norm <= 1.0e-20:
                            continue
                        overlap_norm_gradient = np.einsum(
                            "ia,pia->p", overlap_block, overlap_gradient_block
                        ) / overlap_norm
                        coupling = coupling_prefactor * overlap_norm
                        coupling_gradient = (
                            0.5 * (donor_energy_gradient + acceptor_energy_gradient) * overlap_norm
                            + coupling_prefactor * overlap_norm_gradient
                        )
                    else:
                        donor_fock = localized_focks[donor][np.ix_(donor_group, donor_group)]
                        acceptor_fock = localized_focks[acceptor][np.ix_(
                            acceptor_group, acceptor_group
                        )]
                        donor_fock_gradient = np.transpose(
                            localized_fock_gradients[donor][
                                donor_group[:, None], donor_group[None, :], :
                            ], (2, 0, 1)
                        )
                        acceptor_fock_gradient = np.transpose(
                            localized_fock_gradients[acceptor][
                                acceptor_group[:, None], acceptor_group[None, :], :
                            ], (2, 0, 1)
                        )
                        block_energy, block_energy_gradient, gap, gap_gradient = (
                            _localized_block_ct_energy_gradient(
                                donor_fock,
                                acceptor_fock,
                                overlap_block,
                                donor_fock_gradient,
                                acceptor_fock_gradient,
                                np.transpose(overlap_gradient_block, (0, 1, 2)),
                            )
                        )
                        if block_energy >= -1.0e-30:
                            continue
                        coupling = float(np.sqrt(-block_energy * gap))
                        coupling_gradient = -(
                            gap * block_energy_gradient + block_energy * gap_gradient
                        ) / (2.0 * coupling)
                    raw = NDOExcitation(
                        identifier=(f"CT:{fragments[donor].identifier}:g{int(donor_group[0])}"
                                    f"->{fragments[acceptor].identifier}:g{int(acceptor_group[0])}"),
                        order=1,
                        donor_fragments=(donor,),
                        acceptor_fragments=(acceptor,),
                        coupling_hartree=coupling,
                        gap_hartree=gap,
                        coupling_gradient=coupling_gradient,
                        gap_gradient=gap_gradient,
                    )
                    excitations.append(short_range_damped_single_excitation(
                        raw, distance, distance_gradient, range_bohr,
                        kernel=distance_kernel,
                    ))
    excitation_result = tuple(excitations)
    if return_work_report:
        return excitation_result, CTIntegralWorkReport(
            max_aos_per_orbital=max_aos_per_orbital,
            possible_local_ao_pairs=possible_integrals,
            evaluated_contracted_overlaps=evaluated_integrals,
        )
    return excitation_result


@dataclass(frozen=True)
class ClassicalInterfragmentTerms:
    repulsion: tuple[FrozenNDOInteraction, ...]
    dispersion: tuple[FrozenNDOInteraction, ...]
    sparsity: PairSparsityReport
    d4_omitted_energy_bound_hartree: float
    coordination_omitted_bound: float
    global_gradient_hartree_per_bohr: np.ndarray | None = None
    d4_scale: float = 1.0

    @property
    def energy_hartree(self) -> float:
        return sum(x.energy_hartree for x in self.repulsion + self.dispersion)

    @property
    def gradient_hartree_per_bohr(self) -> np.ndarray:
        if self.repulsion:
            shape = self.repulsion[0].gradient_hartree_per_bohr.shape
        elif self.dispersion:
            shape = self.dispersion[0].gradient_hartree_per_bohr.shape
        elif self.global_gradient_hartree_per_bohr is not None:
            return self.global_gradient_hartree_per_bohr.copy()
        else:
            return np.zeros((0, 3))
        gradient = sum(
            (x.gradient_hartree_per_bohr for x in self.repulsion + self.dispersion),
            start=np.zeros(shape),
        )
        if self.global_gradient_hartree_per_bohr is not None:
            gradient += self.global_gradient_hartree_per_bohr
        return gradient


@dataclass(frozen=True)
class FragmentShellState:
    """Local shell monopoles and GFN2 hardnesses for one fragment."""

    atom_indices: np.ndarray
    shell_atom_local: np.ndarray
    shell_labels: tuple[str, ...]
    shell_charges_electron: np.ndarray
    shell_hardness_hartree: np.ndarray


def fragment_shell_state(orbital_state: object, atom_indices: Sequence[int]) -> FragmentShellState:
    """Extract Mulliken shell charges from a converged retained GFN2 state."""
    from matrix_gfn2.parameters import load_gfn2_parameters

    try:
        numbers = np.asarray(orbital_state.atomic_numbers, dtype=int)
        overlap = np.asarray(orbital_state.overlap, dtype=float)
        coefficients = np.asarray(orbital_state.coefficients, dtype=float)
        occupations = np.asarray(orbital_state.alpha_occupations, dtype=float) + np.asarray(
            orbital_state.beta_occupations, dtype=float
        )
        ao_atom = np.asarray(orbital_state.ao_atom, dtype=int)
        ao_shell = tuple(str(value) for value in orbital_state.ao_shell)
    except (AttributeError, TypeError, ValueError) as exc:
        raise FragmentNDOError("orbital state lacks GFN2 AO populations or labels") from exc
    if overlap.shape != (len(ao_atom), len(ao_atom)) or coefficients.shape[0] != len(ao_atom):
        raise FragmentNDOError("GFN2 state arrays have inconsistent AO dimensions")
    if occupations.shape != (coefficients.shape[1],) or len(ao_shell) != len(ao_atom):
        raise FragmentNDOError("GFN2 state occupations or shell labels are inconsistent")
    density = (coefficients * occupations[None, :]) @ coefficients.T
    parameters = load_gfn2_parameters()
    keys = tuple(dict.fromkeys((int(atom), ao_shell[i]) for i, atom in enumerate(ao_atom)))
    shell_atom = []
    labels = []
    charges = []
    hardness = []
    for atom, label in keys:
        element = parameters.elements[int(numbers[atom])]
        shell = next((item for item in element.shells if item.label == label), None)
        if shell is None:
            raise FragmentNDOError(f"missing GFN2 parameters for shell {label!r}")
        orbitals = np.flatnonzero((ao_atom == atom) & (np.asarray(ao_shell) == label))
        population = float(np.sum(density[orbitals, :] * overlap[orbitals, :]))
        shell_atom.append(atom)
        labels.append(label)
        charges.append(shell.reference_occupation - population)
        hardness.append(element.hubbard_hartree * shell.hubbard_scale)
    return FragmentShellState(
        atom_indices=np.asarray(atom_indices, dtype=int),
        shell_atom_local=np.asarray(shell_atom, dtype=int),
        shell_labels=tuple(labels),
        shell_charges_electron=np.asarray(charges, dtype=float),
        shell_hardness_hartree=np.asarray(hardness, dtype=float),
    )


def frozen_shell_ndo_pair(
    coordinates_bohr: np.ndarray,
    shell_atoms_a: np.ndarray,
    charges_a: np.ndarray,
    hardness_a: np.ndarray,
    shell_atoms_b: np.ndarray,
    charges_b: np.ndarray,
    hardness_b: np.ndarray,
    charge_gradient_a: np.ndarray | None = None,
    charge_gradient_b: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Evaluate cross-fragment GFN2 gamma electrostatics and its frozen-charge gradient.

    Shell indices refer to rows in ``coordinates_bohr``. Charges are held fixed,
    so this is the explicit nuclear derivative of the NDO pair term; it does
    not include the response of each fragment's SCF populations.
    """
    coordinates = np.asarray(coordinates_bohr, dtype=float)
    ia = np.asarray(shell_atoms_a, dtype=int)
    ib = np.asarray(shell_atoms_b, dtype=int)
    qa = np.asarray(charges_a, dtype=float)
    qb = np.asarray(charges_b, dtype=float)
    eta_a = np.asarray(hardness_a, dtype=float)
    eta_b = np.asarray(hardness_b, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates_bohr must be a finite natoms by 3 array")
    if ia.ndim != 1 or ib.ndim != 1 or qa.shape != ia.shape or eta_a.shape != ia.shape:
        raise FragmentNDOError("fragment A shell arrays do not conform")
    if qb.shape != ib.shape or eta_b.shape != ib.shape:
        raise FragmentNDOError("fragment B shell arrays do not conform")
    if np.any(ia < 0) or np.any(ib < 0) or np.any(ia >= len(coordinates)) or np.any(ib >= len(coordinates)):
        raise FragmentNDOError("shell atom index lies outside the coordinate frame")
    if np.any(eta_a <= 0.0) or np.any(eta_b <= 0.0):
        raise FragmentNDOError("GFN2 shell hardnesses must be positive")
    if not all(np.all(np.isfinite(x)) for x in (qa, qb, eta_a, eta_b)):
        raise FragmentNDOError("shell charges and hardnesses must be finite")
    dq_a = np.zeros((len(ia), len(coordinates), 3)) if charge_gradient_a is None else np.asarray(charge_gradient_a, dtype=float)
    dq_b = np.zeros((len(ib), len(coordinates), 3)) if charge_gradient_b is None else np.asarray(charge_gradient_b, dtype=float)
    if dq_a.shape != (len(ia), len(coordinates), 3) or dq_b.shape != (len(ib), len(coordinates), 3):
        raise FragmentNDOError("shell charge gradients must have shape nshell by natoms by 3")
    if not np.all(np.isfinite(dq_a)) or not np.all(np.isfinite(dq_b)):
        raise FragmentNDOError("shell charge gradients must be finite")
    gradient = np.zeros_like(coordinates)
    energy = 0.0
    for x, atom_a in enumerate(ia):
        for y, atom_b in enumerate(ib):
            displacement = coordinates[atom_a] - coordinates[atom_b]
            radius2 = float(displacement @ displacement)
            eta = 0.5 * (eta_a[x] + eta_b[y])
            softened2 = radius2 + eta**-2
            gamma = softened2**-0.5
            pair_charge = qa[x] * qb[y]
            energy += pair_charge * gamma
            force_gradient = -pair_charge * displacement * softened2**-1.5
            gradient[atom_a] += force_gradient
            gradient[atom_b] -= force_gradient
            gradient += gamma * (qb[y] * dq_a[x] + qa[x] * dq_b[y])
    return float(energy), gradient


def evaluate_frozen_interfragment_ndo(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    fragments: Sequence[FragmentSpec],
    reference: FragmentXTBReference,
    *,
    cutoff_bohr: float,
    response_states: Sequence[object] | None = None,
    total_charge: int = 0,
) -> tuple[FrozenNDOInteraction, ...]:
    """Build pairwise cross-fragment SCC monopole terms from GFN2 fragments."""
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates must be a finite atom_count by 3 array")
    validate_partition(len(symbols), fragments, total_charge=total_charge)
    if len(reference.fragment_orbital_states) != len(fragments):
        raise FragmentNDOError("fragment reference states do not match the partition")
    coordinates_bohr = coordinates * ANGSTROM_TO_BOHR
    states = tuple(
        fragment_shell_state(state, fragment.atom_indices)
        for state, fragment in zip(reference.fragment_orbital_states, fragments, strict=True)
    )
    from .response import analytic_fragment_responses

    if response_states is None:
        response_states = analytic_fragment_responses(reference, fragments, len(symbols))
    elif len(response_states) != len(fragments):
        raise FragmentNDOError("fragment response states do not match the partition")
    graph = build_fragment_pair_graph(
        coordinates_bohr, fragments, cutoff_bohr=cutoff_bohr
    )
    interactions = []
    for left, right in graph.atom_pairs_by_fragment:
        state_a, state_b = states[left], states[right]
        atoms_a = state_a.atom_indices[state_a.shell_atom_local]
        atoms_b = state_b.atom_indices[state_b.shell_atom_local]
        energy = 0.0
        gradient = np.zeros_like(coordinates_bohr)
        shell_charge_gradient_a = response_states[left].shell_charge_gradient_electron_per_bohr
        shell_charge_gradient_b = response_states[right].shell_charge_gradient_electron_per_bohr
        for atom_a, atom_b in graph.atom_pairs_by_fragment[(left, right)]:
            indices_a = np.flatnonzero(atoms_a == atom_a)
            indices_b = np.flatnonzero(atoms_b == atom_b)
            pair_energy, pair_gradient = frozen_shell_ndo_pair(
                coordinates_bohr,
                np.full(len(indices_a), atom_a),
                state_a.shell_charges_electron[indices_a],
                state_a.shell_hardness_hartree[indices_a],
                np.full(len(indices_b), atom_b),
                state_b.shell_charges_electron[indices_b],
                state_b.shell_hardness_hartree[indices_b],
                shell_charge_gradient_a[indices_a],
                shell_charge_gradient_b[indices_b],
            )
            energy += pair_energy
            gradient += pair_gradient
        interactions.append(
            FrozenNDOInteraction(
                identifier=f"GFN2-gamma:{fragments[left].identifier}:{fragments[right].identifier}",
                fragment_a=left,
                fragment_b=right,
                energy_hartree=energy,
                gradient_hartree_per_bohr=gradient,
            )
        )
    return tuple(interactions)


def evaluate_interfragment_classical_terms(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    fragments: Sequence[FragmentSpec],
    reference: FragmentXTBReference,
    *,
    cutoff_bohr: float,
    response_states: Sequence[object] | None = None,
    total_charge: int = 0,
    d4_scale: float = 1.0,
) -> ClassicalInterfragmentTerms:
    """Evaluate cross-fragment GFN2 repulsion and D4 energy/analytic gradients.

    Only cross-fragment atom pairs inside ``cutoff_bohr`` contribute. D4
    coordination numbers and their gradients use the same local pair graph;
    the omitted CN and D4 tails are returned as explicit bounds.
    """
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR, GFN2Calculator
    from matrix_gfn2.dispersion import d4_two_body_sparse, prepare_d4_geometry_sparse
    from matrix_gfn2.kernels import gfn2_coordination_sparse
    from .response import analytic_fragment_responses

    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates must be a finite atom_count by 3 array")
    validate_partition(len(symbols), fragments, total_charge=total_charge)
    d4_scale = float(d4_scale)
    if not np.isfinite(d4_scale) or d4_scale < 0.0:
        raise FragmentNDOError("method-specific D4 scale must be finite and nonnegative")
    if len(reference.fragment_orbital_states) != len(fragments):
        raise FragmentNDOError("fragment reference states do not match the partition")
    coords = coordinates * ANGSTROM_TO_BOHR
    graph = build_fragment_pair_graph(coords, fragments, cutoff_bohr=cutoff_bohr)
    parameter_source = GFN2Calculator(symbols)
    atom_parameters = parameter_source._atom_parameters
    numbers = np.asarray(parameter_source.atomic_numbers, dtype=int)
    fragment_states = tuple(
        fragment_shell_state(state, fragment.atom_indices)
        for state, fragment in zip(reference.fragment_orbital_states, fragments, strict=True)
    )
    if response_states is None:
        electronic_responses = analytic_fragment_responses(reference, fragments, len(symbols))
    else:
        if len(response_states) != len(fragments):
            raise FragmentNDOError("fragment response states do not match the partition")
        electronic_responses = tuple(response_states)
    atom_charges = np.zeros(len(symbols))
    atom_charge_gradients = np.zeros((len(symbols), len(symbols), 3))
    for fragment, state, response in zip(fragments, fragment_states, electronic_responses, strict=True):
        np.add.at(
            atom_charges,
            state.atom_indices[state.shell_atom_local],
            state.shell_charges_electron,
        )
        for shell_index, local_atom in enumerate(response.shell_atom_local):
            atom_charge_gradients[fragment.atom_indices[local_atom]] += (
                response.shell_charge_gradient_electron_per_bohr[shell_index]
            )
    radii = np.asarray([
        atom_parameters[number].covalent_radius_bohr for number in numbers
    ])
    coordination, cn_tail_bound = gfn2_coordination_sparse(
        coords, radii, cutoff_bohr=cutoff_bohr
    )
    d4_prepared = prepare_d4_geometry_sparse(
        coords, coordination, parameter_source._d4_models,
        parameter_source._d4_parameters, cutoff_bohr=cutoff_bohr,
    )
    d4 = d4_two_body_sparse(atom_charges, d4_prepared, parameter_source._d4_parameters)
    denominator = d4_prepared.effective + atom_charges
    numerator = d4_prepared.effective[:, None] + d4_prepared.reference_charges
    inner = 2.0 * d4_prepared.hardness[:, None] * (
        1.0 - numerator / denominator[:, None]
    )
    exponential = np.exp(inner)
    scale = np.exp(3.0 * (1.0 - exponential)) * d4_prepared.mask
    scale_charge_derivative = scale * (-3.0 * exponential) * (
        2.0 * d4_prepared.hardness[:, None] * numerator / denominator[:, None] ** 2
    )
    params = parameter_source._d4_parameters
    repulsion_terms: list[FrozenNDOInteraction] = []
    dispersion_terms: list[FrozenNDOInteraction] = []
    pair_position = {
        (min(int(a), int(b)), max(int(a), int(b))): index
        for index, (a, b) in enumerate(zip(d4.rows, d4.columns, strict=True))
    }
    # Reconstruct endpoint polarizabilities; atom arrays remain O(N).
    alpha_q = np.sum(
        (d4_prepared.weights * scale_charge_derivative)[:, :, None]
        * d4_prepared.references, axis=1
    )
    alpha = np.sum(
        (d4_prepared.weights * scale)[:, :, None] * d4_prepared.references, axis=1
    )
    from matrix_gfn2.kernels import sparse_pair_geometry
    all_pairs = sparse_pair_geometry(coords, cutoff_bohr=cutoff_bohr)
    # Flatten cross-fragment pairs once. Their owning edge is retained solely
    # for energy decomposition; geometry and endpoint derivatives are batched.
    edge_keys = tuple(graph.atom_pairs_by_fragment)
    edge_index = {edge: index for index, edge in enumerate(edge_keys)}
    cross_a, cross_b, owner = [], [], []
    for edge, atom_pairs in graph.atom_pairs_by_fragment.items():
        cross_a.extend(a for a, _ in atom_pairs)
        cross_b.extend(b for _, b in atom_pairs)
        owner.extend([edge_index[edge]] * len(atom_pairs))
    cross_a = np.asarray(cross_a, dtype=int)
    cross_b = np.asarray(cross_b, dtype=int)
    owner = np.asarray(owner, dtype=int)
    displacement = coords[cross_a] - coords[cross_b]
    distance = np.linalg.norm(displacement, axis=1)
    if np.any(distance <= 0.0):
        raise FragmentNDOError("distinct atoms cannot occupy the same point")
    atom_alpha = np.asarray([atom_parameters[int(z)].alpha for z in numbers])
    effective_z = np.asarray([atom_parameters[int(z)].effective_nuclear_charge for z in numbers])
    exponent = np.where((numbers[cross_a] <= 2) & (numbers[cross_b] <= 2), 1.0, 1.5)
    repulsion_alpha = np.sqrt(atom_alpha[cross_a] * atom_alpha[cross_b])
    rep_pair = (effective_z[cross_a] * effective_z[cross_b] / distance
                * np.exp(-repulsion_alpha * distance**exponent))
    rep_radial = rep_pair * (-1.0 / distance - repulsion_alpha * exponent * distance**(exponent - 1.0))
    rep_pair_gradient = rep_radial[:, None] * displacement / distance[:, None]
    repulsion_terms = [np.zeros((), dtype=float) for _ in edge_keys]
    repulsion_gradients = [np.zeros_like(coords) for _ in edge_keys]

    cross_d4_index = np.fromiter(
        (pair_position.get((min(int(a), int(b)), max(int(a), int(b))), -1)
         for a, b in zip(cross_a, cross_b, strict=True)), dtype=int, count=len(cross_a)
    )
    if np.any(cross_d4_index < 0):
        raise FragmentNDOError("D4 pair graph and provider pair graph disagree")
    ratio = d4_prepared.ratio[cross_d4_index]
    c6, c8 = d4.c6[cross_d4_index], d4.c8[cross_d4_index]
    damping = params.a1 * np.sqrt(np.maximum(ratio, 0.0)) + params.a2
    denominator6 = distance**6 + damping**6
    denominator8 = distance**8 + damping**8
    d4_pair_energy = d4_scale * (
        -params.s6 * c6 / denominator6 - params.s8 * c8 / denominator8
    )
    d4_radial = d4_scale * (
        params.s6 * c6 * 6.0 * distance**5 / denominator6**2
        + params.s8 * c8 * 8.0 * distance**7 / denominator8**2
    )
    d4_pair_gradient = d4_radial[:, None] * displacement / distance[:, None]
    d4_gradient_by_edge = [np.zeros_like(coords) for _ in edge_keys]
    cn_potential = np.zeros(len(symbols))
    charge_potential = np.zeros(len(symbols))
    coefficient_derivative = d4_scale * (
        -params.s6 / denominator6 - params.s8 * ratio / denominator8
    )
    rows = d4.rows[cross_d4_index]
    columns = d4.columns[cross_d4_index]
    np.add.at(cn_potential, rows, coefficient_derivative * d4.c6_coordination_left[cross_d4_index])
    np.add.at(cn_potential, columns, coefficient_derivative * d4.c6_coordination_right[cross_d4_index])
    charge_c6_row = (3.0 / np.pi) * np.sum(
        alpha_q[rows] * d4_prepared.frequency_weights * alpha[columns], axis=1
    )
    charge_c6_column = (3.0 / np.pi) * np.sum(
        alpha_q[columns] * d4_prepared.frequency_weights * alpha[rows], axis=1
    )
    np.add.at(charge_potential, rows, coefficient_derivative * charge_c6_row)
    np.add.at(charge_potential, columns, coefficient_derivative * charge_c6_column)
    for index, edge in enumerate(edge_keys):
        mask = owner == index
        left, right = edge
        np.add.at(repulsion_gradients[index], cross_a[mask], rep_pair_gradient[mask])
        np.add.at(repulsion_gradients[index], cross_b[mask], -rep_pair_gradient[mask])
        repulsion_terms[index] = FrozenNDOInteraction(
            f"GFN2-repulsion:{fragments[left].identifier}:{fragments[right].identifier}",
            left, right, float(np.sum(rep_pair[mask])), repulsion_gradients[index],
        )
        # Pairwise radial D4 derivatives are exact and remain assigned to the
        # owning fragment edge. CN and electronic charge response are global.
        edge_gradient = d4_gradient_by_edge[index]
        np.add.at(edge_gradient, cross_a[mask], d4_pair_gradient[mask])
        np.add.at(edge_gradient, cross_b[mask], -d4_pair_gradient[mask])
        dispersion_terms.append(FrozenNDOInteraction(
            f"GFN2-D4:{fragments[left].identifier}:{fragments[right].identifier}",
            left, right, float(np.sum(d4_pair_energy[mask])), edge_gradient,
        ))

    # The expensive many-to-many contraction is now performed once, rather
    # than once per fragment edge. It is mathematically additive over edges.
    a, b = all_pairs.left, all_pairs.right
    pair_displacement, pair_distance = all_pairs.displacement, all_pairs.distance
    radius_sum = radii[a] + radii[b]
    scale1 = 4.0 * radius_sum / 3.0
    scale2 = scale1 + 2.0
    first = 1.0 / (1.0 + np.exp(-10.0 * (scale1 / pair_distance - 1.0)))
    second = 1.0 / (1.0 + np.exp(-20.0 * (scale2 / pair_distance - 1.0)))
    radial_cn = (-10.0 * scale1 * first * (1.0 - first) * second
                 -20.0 * scale2 * second * (1.0 - second) * first) / pair_distance**2
    coupled_gradient = np.zeros_like(coords)
    pair_cn_gradient = ((cn_potential[a] + cn_potential[b]) * radial_cn)[:, None]
    pair_cn_gradient = pair_cn_gradient * pair_displacement / pair_distance[:, None]
    np.add.at(coupled_gradient, a, pair_cn_gradient)
    np.add.at(coupled_gradient, b, -pair_cn_gradient)
    coupled_gradient += np.einsum("a,akj->kj", charge_potential, atom_charge_gradients)
    return ClassicalInterfragmentTerms(
        tuple(repulsion_terms), tuple(dispersion_terms), graph.report,
        abs(d4_scale) * d4.omitted_energy_bound_hartree,
        cn_tail_bound,
        coupled_gradient,
        d4_scale,
    )
