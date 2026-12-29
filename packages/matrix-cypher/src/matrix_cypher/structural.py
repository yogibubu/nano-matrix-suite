"""Permutation-aware structural reduction for molecular ensembles.

The metric is continuous Cartesian RMSD after optimal rigid alignment.  Hard
hydrogen-bond classifications are deliberately not used as partitions:
hydrogen-bond coordination belongs in the continuous CYPHER descriptor and in
SENTINEL's Pareto objectives.  Equivalent terminal atoms and identical
molecular fragments are handled explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import factorial
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from matrix_chem import (
    Structure,
    inertia_tensor,
    kabsch_align,
    kabsch_rotation,
    principal_axis_orientation,
    read_xyz_atoms_coords,
)
from matrix_chem.topology.pipeline import build_topology_objects
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class StructuralEnsembleReduction:
    """Representatives and memberships of a Cartesian structural ensemble."""

    representative_indices: np.ndarray
    assignment: np.ndarray
    populations: np.ndarray
    rmsd_threshold_angstrom: float
    partition_signatures: np.ndarray | None = None


@dataclass(frozen=True)
class OptimizedRecordReduction:
    """CYPHER reduction of structures returned by an optimization stage."""

    records: tuple[dict[str, object], ...]
    original_count: int
    unique_count: int
    applied: bool
    rmsd_threshold_angstrom: float
    reason: str
    representative_indices: tuple[int, ...] = ()
    assignment: tuple[int, ...] = ()


FragmentContract = tuple[
    tuple[tuple[int, ...], tuple[tuple[int, int], ...]],
    tuple[int, ...],
    tuple[tuple[int, int], ...],
]


def conformer_rmsd(
    first: Mapping[str, object],
    second: Mapping[str, object],
    *,
    atom_indices: Sequence[int] | None = None,
    equivalent_atom_groups: Sequence[Sequence[int]] = (),
    equivalent_fragment_groups: Sequence[Sequence[Sequence[int]]] = (),
    enantiomer_equivalent: bool = True,
    index_base: int = 1,
) -> float:
    """Return principal-axis RMSD over declared atom/fragment permutations.

    Both complete systems are first centered at their mass-weighted centers
    and oriented along their principal inertia axes.  The final RMSD is
    evaluated in that common physical frame, after resolving axis-sign
    ambiguity and the explicitly declared equivalent atoms/fragments.
    Enantiomers belong to one family by default, so improper axis signs are
    included unless ``enantiomer_equivalent`` is false.  Kabsch rotations are
    used only to resolve degenerate or nearly degenerate cluster frames.
    Homogeneous atomic clusters infer their identical-atom equivalence; other
    molecular comparisons retain the explicitly declared groups.
    """

    first_coordinates = np.asarray(first["coordinates_angstrom"], dtype=float)
    second_coordinates = np.asarray(second["coordinates_angstrom"], dtype=float)
    if first_coordinates.shape != second_coordinates.shape:
        return float("inf")
    if (
        first_coordinates.ndim != 2
        or first_coordinates.shape[1:] != (3,)
        or not np.all(np.isfinite(first_coordinates))
        or not np.all(np.isfinite(second_coordinates))
    ):
        raise ValueError("archive RMSD coordinates must be finite Cartesian arrays")
    first_atoms = tuple(str(atom) for atom in first.get("atoms", ()))
    second_atoms = tuple(str(atom) for atom in second.get("atoms", ()))
    if (
        not equivalent_atom_groups and not equivalent_fragment_groups
        and len(first_atoms) == len(first_coordinates)
        and first_atoms == second_atoms and len(set(first_atoms)) == 1
    ):
        equivalent_atom_groups = (tuple(range(index_base, index_base + len(first_atoms))),)
    first_oriented, first_moments = _principal_axis_coordinates(
        first,
        first_coordinates,
    )
    second_oriented, second_moments = _principal_axis_coordinates(
        second,
        second_coordinates,
    )
    if atom_indices is None:
        atoms = tuple(str(atom) for atom in first.get("atoms", ()))
        selected = tuple(
            index for index, atom in enumerate(atoms) if atom.strip().upper() != "H"
        )
        if not selected:
            selected = tuple(range(len(first_coordinates)))
    else:
        selected = tuple(int(index) - index_base for index in atom_indices)
    if not selected or any(
        index < 0 or index >= len(first_coordinates) for index in selected
    ):
        raise ValueError("archive RMSD atom indices are invalid")

    normalized_fragment_groups = [
        tuple(
            tuple(int(index) - index_base for index in fragment)
            for fragment in group
        )
        for group in equivalent_fragment_groups
    ]
    for group in normalized_fragment_groups:
        if len(group) < 2 or len({len(fragment) for fragment in group}) != 1:
            raise ValueError("equivalent fragments must have a common non-zero size")
        if any(
            index < 0 or index >= len(first_coordinates)
            for fragment in group
            for index in fragment
        ):
            raise ValueError("equivalent fragment atom index is invalid")
    normalized_groups = [
        tuple(int(index) - index_base for index in group)
        for group in equivalent_atom_groups
    ]
    if any(
        index < 0 or index >= len(first_coordinates)
        for group in normalized_groups
        for index in group
    ):
        raise ValueError("equivalent atom index is invalid")
    mapping_count = _bounded_mapping_count(
        (*normalized_fragment_groups, *normalized_groups),
        limit=720,
    )
    if mapping_count > 720:
        mapping = _iterative_equivalent_mapping(
            first_oriented,
            second_oriented,
            selected,
            normalized_groups,
            normalized_fragment_groups,
        )
        candidates = [mapping]
        if not normalized_fragment_groups:
            # Highly symmetric or homoatomic systems can trap the alternating
            # assignment started from the input labels.
            anchored = _anchored_atom_mapping(
                first_oriented,
                second_oriented,
                selected,
                normalized_groups,
                enantiomer_equivalent=enantiomer_equivalent,
            )
            if anchored is not None:
                candidates.append(anchored)
        reference = first_oriented[list(selected)]
        best = float("inf")
        for candidate in candidates:
            moving = second_oriented[candidate][list(selected)]
            best = min(
                best,
                _permutation_frame_rmsd(
                    reference,
                    moving,
                    first_moments,
                    second_moments,
                    enantiomer_equivalent=enantiomer_equivalent,
                    resolve_cluster_frame=len(candidates) > 1,
                ),
            )
        return best

    mappings = [np.arange(len(first_coordinates), dtype=int)]
    for group in normalized_fragment_groups:
        expanded = []
        for base_mapping in mappings:
            for fragment_order in permutations(range(len(group))):
                mapping = base_mapping.copy()
                for target_fragment, source_fragment in enumerate(fragment_order):
                    mapping[list(group[target_fragment])] = group[source_fragment]
                expanded.append(mapping)
        mappings = expanded
    if normalized_groups:
        choices = [tuple(permutations(group)) for group in normalized_groups]
        expanded = []
        for base_mapping in mappings:
            for selected_permutations in product(*choices):
                mapping = base_mapping.copy()
                for group, permutation in zip(
                    normalized_groups, selected_permutations, strict=True
                ):
                    mapping[list(group)] = base_mapping[list(permutation)]
                expanded.append(mapping)
        mappings = expanded

    reference = first_oriented[list(selected)]
    interchangeable_cluster = (
        not normalized_fragment_groups and len(normalized_groups) == 1
        and set(normalized_groups[0]) == set(range(len(first_coordinates)))
    )
    best = float("inf")
    for mapping in mappings:
        moving = second_oriented[mapping][list(selected)]
        best = min(
            best,
            _permutation_frame_rmsd(
                reference,
                moving,
                first_moments,
                second_moments,
                enantiomer_equivalent=enantiomer_equivalent,
                resolve_cluster_frame=interchangeable_cluster,
            ),
        )
    return best


def _bounded_mapping_count(
    groups: Sequence[Sequence[object]],
    *,
    limit: int,
) -> int:
    """Return the exact count up to ``limit`` without huge factorial products."""

    count = 1
    for group in groups:
        count *= factorial(len(group))
        if count > limit:
            return limit + 1
    return count


def estimate_structural_rmsd_threshold(
    records: Sequence[Mapping[str, object]],
    molecules: Sequence[Mapping[str, object]],
    *,
    minimum_angstrom: float = 0.35,
    maximum_angstrom: float = 2.0,
    mad_multiplier: float = 2.5,
    maximum_sample_size: int = 256,
) -> float:
    """Estimate a reproducible structural-family RMSD cutoff.

    CYPHER estimates the cutoff from the nearest-neighbour RMSD distribution
    rather than assigning a molecule-specific value.  The median plus a
    robust MAD term separates local pose replicas from the next basin.  The
    numerical lower/upper bounds only prevent degenerate cutoffs for tiny or
    pathological archives and are recorded by the caller.
    """
    lower = float(minimum_angstrom)
    upper = float(maximum_angstrom)
    multiplier = float(mad_multiplier)
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0.0 < lower <= upper:
        raise ValueError("RMSD threshold bounds must be finite and ordered")
    if not np.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError("mad_multiplier must be finite and non-negative")
    geometries = [_record_geometry(record) for record in records]
    if len(geometries) < 3 or any(item is None for item in geometries):
        return lower
    typed = [item for item in geometries if item is not None]
    elements = typed[0][0]
    if any(item[0] != elements for item in typed):
        return lower
    if len(typed) > int(maximum_sample_size):
        indices = np.linspace(0, len(typed) - 1, int(maximum_sample_size), dtype=int)
        typed = [typed[int(index)] for index in indices]
    geometry_records = [
        {"atoms": tuple(atoms), "coordinates_angstrom": coordinates}
        for atoms, coordinates in typed
    ]
    fragments = _molecular_fragment_contract(molecules, len(elements)) if molecules else []
    equivalent_atoms = [
        [index + 1 for index in group]
        for group in _equivalent_terminal_atom_groups(fragments)
    ]
    equivalent_fragments = [
        [[index + 1 for index in fragment] for fragment in group]
        for group in _equivalent_molecular_fragment_groups(fragments)
    ]
    nearest = []
    for index, reference in enumerate(geometry_records):
        distances = [
            conformer_rmsd(
                reference,
                candidate,
                equivalent_atom_groups=equivalent_atoms,
                equivalent_fragment_groups=equivalent_fragments,
            )
            for candidate_index, candidate in enumerate(geometry_records)
            if candidate_index != index
        ]
        if distances:
            nearest.append(min(distances))
    if not nearest:
        return lower
    values = np.asarray(nearest, dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    estimate = median + multiplier * 1.4826 * mad
    return float(np.clip(estimate, lower, upper))


_PROPER_AXIS_SIGNS = np.asarray(
    (
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ),
    dtype=float,
)
_IMPROPER_AXIS_SIGNS = np.asarray(
    (
        (-1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (-1.0, -1.0, -1.0),
    ),
    dtype=float,
)


def _principal_axis_coordinates(
    record: Mapping[str, object],
    coordinates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient one complete archive geometry in its physical inertia frame."""

    atoms = tuple(str(atom) for atom in record.get("atoms", ()))
    if atoms and len(atoms) != len(coordinates):
        raise ValueError("archive RMSD atoms and coordinates are inconsistent")
    if atoms:
        structure = Structure(list(atoms), coordinates.tolist())
        weights = np.asarray(structure.mass_isotope, dtype=float)
        moments = np.linalg.eigvalsh(inertia_tensor(structure, isotopic=True))
    else:
        # Coordinate-only callers retain a deterministic geometric frame.
        weights = np.ones(len(coordinates), dtype=float)
        center = np.average(coordinates, axis=0, weights=weights)
        centered = coordinates - center
        tensor = np.zeros((3, 3), dtype=float)
        for weight, vector in zip(weights, centered, strict=True):
            tensor += weight * (
                np.dot(vector, vector) * np.eye(3, dtype=float)
                - np.outer(vector, vector)
            )
        moments = np.linalg.eigvalsh(tensor)
    return principal_axis_orientation(coordinates, weights), moments


def _principal_frame_rmsd(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_moments: np.ndarray,
    moving_moments: np.ndarray,
    *,
    enantiomer_equivalent: bool,
) -> float:
    """Resolve allowed principal-axis signs and degenerate inertia subspaces."""

    signs_to_test = (
        np.vstack((_PROPER_AXIS_SIGNS, _IMPROPER_AXIS_SIGNS))
        if enantiomer_equivalent
        else _PROPER_AXIS_SIGNS
    )
    best = min(
        float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (moving * signs - reference) ** 2,
                        axis=1,
                    )
                )
            )
        )
        for signs in signs_to_test
    )
    if _has_degenerate_principal_axes(reference_moments) or _has_degenerate_principal_axes(
        moving_moments
    ):
        # A linear, spherical, or exactly symmetric top has no unique frame
        # inside its degenerate eigenspace.  Both systems have already been
        # principal-axis oriented; the residual proper fit resolves only that
        # mathematically undefined subspace.
        aligned = kabsch_align(moving, reference)
        best = min(
            best,
            float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (aligned - reference) ** 2,
                            axis=1,
                        )
                    )
                )
            ),
        )
    return best


def _has_degenerate_principal_axes(moments: np.ndarray, *, tolerance: float = 1.0e-10) -> bool:
    ordered = np.sort(np.asarray(moments, dtype=float).reshape(3))
    scale = max(float(np.max(np.abs(ordered))), 1.0)
    return bool(np.any(np.diff(ordered) <= tolerance * scale))


def _permutation_frame_rmsd(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_moments: np.ndarray,
    moving_moments: np.ndarray,
    *,
    enantiomer_equivalent: bool,
    resolve_cluster_frame: bool,
) -> float:
    """Reuse the existing near-degenerate cluster rule at every cluster size."""
    best = _principal_frame_rmsd(
        reference, moving, reference_moments, moving_moments,
        enantiomer_equivalent=enantiomer_equivalent,
    )
    if resolve_cluster_frame and (
        _has_degenerate_principal_axes(reference_moments, tolerance=0.05)
        or _has_degenerate_principal_axes(moving_moments, tolerance=0.05)
    ):
        images = [moving]
        if enantiomer_equivalent:
            images.append(moving * np.array((1.0, 1.0, -1.0)))
        for image in images:
            difference = kabsch_align(image, reference) - reference
            best = min(best, float(np.sqrt(np.mean(np.sum(difference**2, axis=1)))))
    return best


def _iterative_equivalent_mapping(
    reference: np.ndarray,
    moving: np.ndarray,
    selected: Sequence[int],
    atom_groups: Sequence[Sequence[int]],
    fragment_groups: Sequence[Sequence[Sequence[int]]],
) -> np.ndarray:
    """Scale permutation matching with alternating Kabsch/Hungarian updates."""

    mapping = np.arange(len(reference), dtype=int)
    # Pairwise centroid-distance fingerprints are invariant to the global
    # rigid transform and provide a reliable starting assignment even when
    # the input labels are completely shuffled.
    for group in fragment_groups:
        reference_centers = np.asarray(
            [np.mean(reference[list(fragment)], axis=0) for fragment in group]
        )
        moving_centers = np.asarray(
            [np.mean(moving[list(fragment)], axis=0) for fragment in group]
        )
        reference_signature = np.sort(
            np.linalg.norm(
                reference_centers[:, None, :] - reference_centers[None, :, :],
                axis=2,
            ),
            axis=1,
        )
        moving_signature = np.sort(
            np.linalg.norm(
                moving_centers[:, None, :] - moving_centers[None, :, :],
                axis=2,
            ),
            axis=1,
        )
        cost = np.sum(
            (
                reference_signature[:, None, :]
                - moving_signature[None, :, :]
            )
            ** 2,
            axis=2,
        )
        rows, columns = linear_sum_assignment(cost)
        for target_index, source_index in zip(rows, columns, strict=True):
            mapping[list(group[int(target_index)])] = group[int(source_index)]
    selected_array = np.asarray(selected, dtype=int)
    reference_selected = reference[selected_array]
    for _iteration in range(20):
        mapped_selected = moving[mapping][selected_array]
        rotation = kabsch_rotation(mapped_selected, reference_selected)
        aligned = (
            (moving - np.mean(mapped_selected, axis=0)) @ rotation
            + np.mean(reference_selected, axis=0)
        )
        updated = mapping.copy()
        for group in fragment_groups:
            size = len(group)
            cost = np.empty((size, size), dtype=float)
            for target_index, target in enumerate(group):
                target_array = np.asarray(target, dtype=int)
                for source_index, source in enumerate(group):
                    source_array = np.asarray(source, dtype=int)
                    cost[target_index, source_index] = float(
                        np.sum(
                            (
                                reference[target_array]
                                - aligned[source_array]
                            )
                            ** 2
                        )
                    )
            rows, columns = linear_sum_assignment(cost)
            for target_index, source_index in zip(rows, columns, strict=True):
                updated[list(group[int(target_index)])] = group[int(source_index)]
        for group in atom_groups:
            target = np.asarray(group, dtype=int)
            source = updated[target].copy()
            cost = np.sum(
                (
                    reference[target, None, :]
                    - aligned[source[None, :], :]
                )
                ** 2,
                axis=2,
            )
            rows, columns = linear_sum_assignment(cost)
            updated[target[rows]] = source[columns]
        if np.array_equal(updated, mapping):
            break
        mapping = updated
    return mapping


def _anchored_atom_mapping(
    reference: np.ndarray,
    moving: np.ndarray,
    selected: Sequence[int],
    atom_groups: Sequence[Sequence[int]],
    *,
    enantiomer_equivalent: bool,
    anchor_tolerance: float = 0.5,
) -> np.ndarray | None:
    """Assign equivalent atoms from rotations fixed by two anchor atoms.

    Two reference atoms of equivalent groups define a frame about the centroid.
    Every pair of equivalent moving atoms with compatible radii and separation
    defines a trial rotation, followed by a Hungarian assignment per group and
    Kabsch updates.  The result is independent of the input atom order.
    """

    selected_array = np.asarray(selected, dtype=int)
    chosen = set(int(index) for index in selected_array)
    groups = [
        np.asarray([index for index in group if index in chosen], dtype=int)
        for group in atom_groups
    ]
    groups = [group for group in groups if len(group) > 1]
    if not groups:
        return None
    reference_c = reference - reference[selected_array].mean(axis=0)
    moving_c = moving - moving[selected_array].mean(axis=0)
    pool = np.concatenate(groups)
    owner = {int(index): number for number, group in enumerate(groups) for index in group}
    first = int(pool[np.argmax(np.linalg.norm(reference_c[pool], axis=1))])
    areas = np.linalg.norm(np.cross(reference_c[first], reference_c[pool]), axis=1)
    second = int(pool[np.argmax(areas)])
    if np.max(areas) < 1.0e-6:
        return None

    def frame(u: np.ndarray, v: np.ndarray, handedness: float) -> np.ndarray | None:
        e1 = u / np.linalg.norm(u)
        e2 = v - np.dot(v, e1) * e1
        norm = np.linalg.norm(e2)
        if norm < 1.0e-6:
            return None
        e2 = e2 / norm
        return np.stack((e1, e2, handedness * np.cross(e1, e2)))

    target = frame(reference_c[first], reference_c[second], 1.0)
    radii = np.linalg.norm(moving_c, axis=1)
    radius_first = np.linalg.norm(reference_c[first])
    radius_second = np.linalg.norm(reference_c[second])
    separation = np.linalg.norm(reference_c[first] - reference_c[second])
    handednesses = (1.0, -1.0) if enantiomer_equivalent else (1.0,)
    best_score, best_mapping = float("inf"), None
    for i in groups[owner[first]]:
        if radius_first <= 0 or abs(radii[i] - radius_first) > anchor_tolerance:
            continue
        for j in groups[owner[second]]:
            if (
                i == j
                or abs(radii[j] - radius_second) > anchor_tolerance
                or abs(np.linalg.norm(moving_c[i] - moving_c[j]) - separation)
                > anchor_tolerance
            ):
                continue
            for handedness in handednesses:
                source = frame(moving_c[i], moving_c[j], handedness)
                if source is None:
                    continue
                aligned = moving_c @ (source.T @ target)
                mapping = np.arange(len(reference), dtype=int)
                for _iteration in range(5):
                    updated = np.arange(len(reference), dtype=int)
                    for group in groups:
                        cost = np.sum(
                            (reference_c[group, None, :] - aligned[group][None, :, :]) ** 2,
                            axis=2,
                        )
                        rows, columns = linear_sum_assignment(cost)
                        updated[group[rows]] = group[columns]
                    if np.array_equal(updated, mapping) and _iteration:
                        break
                    mapping = updated
                    moved = moving_c[mapping][selected_array]
                    rotation = kabsch_rotation(moved, reference_c[selected_array])
                    proper = (moving_c - moved.mean(axis=0)) @ rotation
                    if handedness > 0:
                        aligned = proper
                    else:
                        mirrored = moving_c * np.array((1.0, 1.0, -1.0))
                        rotation = kabsch_rotation(
                            mirrored[mapping][selected_array], reference_c[selected_array]
                        )
                        aligned = (
                            mirrored - mirrored[mapping][selected_array].mean(axis=0)
                        ) @ rotation
                score = float(
                    np.sum((reference_c[selected_array] - aligned[mapping][selected_array]) ** 2)
                )
                if score < best_score:
                    best_score, best_mapping = score, mapping
    return best_mapping


def reduce_structural_ensemble(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    ranking_values: Sequence[float],
    *,
    partition_signatures: np.ndarray | None = None,
    atom_indices: Sequence[int] | None = None,
    equivalent_atom_groups: Sequence[Sequence[int]] = (),
    equivalent_fragment_groups: Sequence[Sequence[Sequence[int]]] = (),
    index_base: int = 1,
    rmsd_threshold_angstrom: float = 0.35,
) -> StructuralEnsembleReduction:
    """Deduplicate an ensemble at one explicit, scientifically auditable cutoff."""

    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    ranking = np.asarray(ranking_values, dtype=float).reshape(-1)
    symbols = tuple(str(atom) for atom in atoms)
    if (
        coordinates.ndim != 3
        or coordinates.shape[1:] != (len(symbols), 3)
        or len(coordinates) == 0
        or len(ranking) != len(coordinates)
        or np.any(~np.isfinite(coordinates))
        or np.any(~np.isfinite(ranking))
    ):
        raise ValueError("structural ensemble coordinates or ranking values are invalid")
    threshold = float(rmsd_threshold_angstrom)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("structural ensemble RMSD threshold must be positive")
    signatures = (
        np.zeros((len(coordinates), 0), dtype=int)
        if partition_signatures is None
        else np.asarray(partition_signatures)
    )
    if signatures.ndim == 1:
        signatures = signatures[:, None]
    if signatures.ndim != 2 or len(signatures) != len(coordinates):
        raise ValueError("structural ensemble partition signatures are inconsistent")

    records = [
        {"atoms": symbols, "coordinates_angstrom": frame} for frame in coordinates
    ]
    representatives: list[int] = []
    representatives_by_signature: dict[tuple[object, ...], list[int]] = {}
    assignment = np.empty(len(coordinates), dtype=int)
    for candidate in np.argsort(ranking, kind="stable"):
        signature_key = tuple(signatures[candidate].tolist())
        family = None
        for group in representatives_by_signature.get(signature_key, []):
            representative = representatives[group]
            if (
                conformer_rmsd(
                    records[representative],
                    records[candidate],
                    atom_indices=atom_indices,
                    equivalent_atom_groups=equivalent_atom_groups,
                    equivalent_fragment_groups=equivalent_fragment_groups,
                    index_base=index_base,
                )
                <= threshold
            ):
                family = group
                break
        if family is None:
            family = len(representatives)
            representatives.append(int(candidate))
            representatives_by_signature.setdefault(signature_key, []).append(family)
        assignment[candidate] = family
    representative_array = np.asarray(representatives, dtype=int)
    populations = np.bincount(
        assignment, minlength=len(representative_array)
    ).astype(int)
    return StructuralEnsembleReduction(
        representative_indices=representative_array,
        assignment=assignment,
        populations=populations,
        rmsd_threshold_angstrom=threshold,
        partition_signatures=signatures,
    )


def reduce_molecular_structural_ensemble(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    ranking_values: Sequence[float],
    molecules: Sequence[Mapping[str, object]],
    *,
    eligible_mask: Sequence[bool] | None = None,
    partition_signatures: np.ndarray | None = None,
    rmsd_threshold_angstrom: float = 0.35,
) -> StructuralEnsembleReduction:
    """Reduce a molecular assembly with all atoms and inferred equivalences."""

    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    eligible = (
        np.ones(len(coordinates), dtype=bool)
        if eligible_mask is None
        else np.asarray(eligible_mask, dtype=bool).reshape(-1)
    )
    if len(eligible) != len(coordinates) or not np.any(eligible):
        raise ValueError("molecular structural ensemble eligibility is invalid")
    signatures = (
        np.zeros((len(coordinates), 0), dtype=int)
        if partition_signatures is None
        else np.asarray(partition_signatures)
    )
    if signatures.ndim == 1:
        signatures = signatures[:, None]
    if signatures.ndim != 2 or len(signatures) != len(coordinates):
        raise ValueError("molecular partition signatures are inconsistent")
    fragments = (
        list(_cached_molecular_fragment_contract(_fragment_cache_key(molecules), len(atoms)))
        if molecules
        else []
    )
    atom_groups = _equivalent_terminal_atom_groups(fragments)
    fragment_groups = _equivalent_molecular_fragment_groups(fragments)
    reduced = reduce_structural_ensemble(
        atoms,
        coordinates[eligible],
        np.asarray(ranking_values, dtype=float)[eligible],
        partition_signatures=signatures[eligible],
        atom_indices=tuple(range(1, len(atoms) + 1)) if fragments else None,
        equivalent_atom_groups=[
            [index + 1 for index in group] for group in atom_groups
        ],
        equivalent_fragment_groups=[
            [[index + 1 for index in fragment] for fragment in group]
            for group in fragment_groups
        ],
        rmsd_threshold_angstrom=rmsd_threshold_angstrom,
    )
    eligible_indices = np.flatnonzero(eligible)
    full_assignment = np.full(len(coordinates), -1, dtype=int)
    full_assignment[eligible] = reduced.assignment
    return StructuralEnsembleReduction(
        representative_indices=eligible_indices[reduced.representative_indices],
        assignment=full_assignment,
        populations=reduced.populations,
        rmsd_threshold_angstrom=reduced.rmsd_threshold_angstrom,
        partition_signatures=signatures,
    )


def reduce_optimized_structure_records(
    records: Sequence[Mapping[str, object]],
    molecules: Sequence[Mapping[str, object]],
    *,
    rmsd_threshold_angstrom: float = 0.35,
    maximum_minima: int | None = None,
    relative_energy_window: float | None = None,
    retention_policy: str = "thermodynamic",
    experimental_feature_keys: Sequence[str] = (),
    experimental_signature_keys: Sequence[str] = (),
    maximum_experimental_minima: int | None = None,
) -> OptimizedRecordReduction:
    """Reduce optimized structures and apply an experiment-aware policy.

    ``maximum_minima`` and ``relative_energy_window`` are mutually exclusive.
    The energy window uses the same unit as the energy stored in each record.
    ``pareto-experimental`` retains the final-energy/feature Pareto front plus
    the lowest-energy representative of every declared categorical signature.
    ``hybrid`` takes the union of that set with the thermodynamic selection.
    Feature values are maximized and never added to the physical energy.
    """

    copied = [dict(record) for record in records]
    policy = str(retention_policy).strip().lower().replace("_", "-")
    if policy not in {"thermodynamic", "pareto-experimental", "hybrid"}:
        raise ValueError(
            "retention_policy must be thermodynamic, pareto-experimental, or hybrid"
        )
    feature_keys = tuple(str(key).strip() for key in experimental_feature_keys)
    signature_keys = tuple(str(key).strip() for key in experimental_signature_keys)
    if (
        len(set(feature_keys)) != len(feature_keys)
        or any(not key for key in feature_keys)
        or len(set(signature_keys)) != len(signature_keys)
        or any(not key for key in signature_keys)
    ):
        raise ValueError("experimental feature/signature keys must be unique and non-empty")
    if policy != "thermodynamic" and not (feature_keys or signature_keys):
        raise ValueError(
            "experiment-aware retention needs feature or signature keys"
        )
    if maximum_experimental_minima is not None and int(
        maximum_experimental_minima
    ) < 1:
        raise ValueError("maximum_experimental_minima must be positive")
    if maximum_minima is not None and relative_energy_window is not None:
        raise ValueError(
            "maximum_minima and relative_energy_window are alternative policies"
        )
    if maximum_minima is not None and int(maximum_minima) < 1:
        raise ValueError("maximum_minima must be positive")
    if relative_energy_window is not None and (
        not np.isfinite(float(relative_energy_window))
        or float(relative_energy_window) < 0.0
    ):
        raise ValueError("relative_energy_window must be finite and non-negative")
    if len(copied) < 2:
        return OptimizedRecordReduction(
            tuple(copied), len(copied), len(copied), False,
            float(rmsd_threshold_angstrom), "fewer than two optimized structures",
            tuple(range(len(copied))), tuple(range(len(copied))),
        )
    geometries = [_record_geometry(record) for record in copied]
    if any(item is None for item in geometries):
        return OptimizedRecordReduction(
            tuple(copied), len(copied), len(copied), False,
            float(rmsd_threshold_angstrom),
            "optimized records do not all contain readable Cartesian geometries",
            tuple(range(len(copied))), tuple(range(len(copied))),
        )
    typed_geometries = [item for item in geometries if item is not None]
    elements = typed_geometries[0][0]
    if any(item[0] != elements for item in typed_geometries):
        raise ValueError("optimized records do not share one atom ordering")
    coordinates = np.asarray([item[1] for item in typed_geometries], dtype=float)
    ranking = np.asarray(
        [_record_ranking(record, index) for index, record in enumerate(copied)],
        dtype=float,
    )
    structural_partitions = None
    if policy != "thermodynamic" and signature_keys:
        signature_codes: dict[tuple[str, ...], int] = {}
        structural_partitions = np.asarray(
            [
                [
                    signature_codes.setdefault(
                        tuple(str(record.get(key, "")) for key in signature_keys),
                        len(signature_codes),
                    )
                ]
                for record in copied
            ],
            dtype=int,
        )
    reduction = reduce_molecular_structural_ensemble(
        elements,
        coordinates,
        ranking,
        molecules,
        partition_signatures=structural_partitions,
        rmsd_threshold_angstrom=rmsd_threshold_angstrom,
    )
    reduced_records: list[dict[str, object]] = []
    for family, representative in enumerate(reduction.representative_indices):
        members = np.flatnonzero(reduction.assignment == family)
        result = dict(copied[int(representative)])
        result["population"] = int(
            sum(int(copied[int(index)].get("population", 1)) for index in members)
        )
        result["cypher_postoptimization_family"] = family
        result["cypher_member_clusters"] = [
            copied[int(index)].get("cluster", int(index)) for index in members
        ]
        result["cypher_member_count"] = int(len(members))
        result["cypher_member_point_ids"] = [
            str(
                copied[int(index)].get(
                    "point_id",
                    copied[int(index)].get("source_point_id", f"record-{int(index):06d}"),
                )
            )
            for index in members
        ]
        result["cypher_rmsd_threshold_angstrom"] = float(
            reduction.rmsd_threshold_angstrom
        )
        reduced_records.append(result)
    thermodynamic_indices = list(range(len(reduced_records)))
    thermodynamic_reason = "all distinct optimized minima retained"
    if maximum_minima is not None:
        thermodynamic_indices = thermodynamic_indices[: int(maximum_minima)]
        thermodynamic_reason = (
            f"at most {int(maximum_minima)} lowest distinct minima"
        )
    elif relative_energy_window is not None:
        minimum = min(
            _record_ranking(record, index)
            for index, record in enumerate(reduced_records)
        )
        cutoff = minimum + float(relative_energy_window)
        thermodynamic_indices = [
            index
            for index, record in enumerate(reduced_records)
            if _record_ranking(record, index) <= cutoff
        ]
        thermodynamic_reason = (
            "distinct minima within relative energy window "
            f"{float(relative_energy_window):.12g}"
        )
    experimental_indices, experimental_channels = _experimental_retention_indices(
        reduced_records,
        feature_keys=feature_keys,
        signature_keys=signature_keys,
        maximum_count=maximum_experimental_minima,
    )
    if policy == "thermodynamic":
        retained_indices = thermodynamic_indices
        retention_reason = thermodynamic_reason
    elif policy == "pareto-experimental":
        retained_indices = experimental_indices
        retention_reason = "final physical-energy/feature Pareto and signature representatives"
    else:
        retained_indices = list(
            dict.fromkeys(thermodynamic_indices + experimental_indices)
        )
        retained_indices.sort(
            key=lambda index: (_record_ranking(reduced_records[index], index), index)
        )
        retention_reason = (
            f"hybrid union of {thermodynamic_reason} and final "
            "physical-energy/feature Pareto/signature representatives"
        )
    thermodynamic_set = set(thermodynamic_indices)
    selected_records = []
    for index in retained_indices:
        record = reduced_records[index]
        channels = []
        if index in thermodynamic_set:
            channels.append("thermodynamic")
        channels.extend(experimental_channels.get(index, ()))
        record["cypher_retention_policy"] = policy
        record["cypher_retention_channels"] = list(dict.fromkeys(channels))
        record["cypher_retention_reason"] = retention_reason
        selected_records.append(record)
    return OptimizedRecordReduction(
        tuple(selected_records),
        len(copied),
        len(selected_records),
        True,
        float(reduction.rmsd_threshold_angstrom),
        (
            "permutation-aware all-atom RMSD with equivalent atoms/fragments; "
            + retention_reason
        ),
        tuple(int(index) for index in reduction.representative_indices),
        tuple(int(index) for index in reduction.assignment),
    )


def deduplicate_exact_equivalent_structure_records(
    records: Sequence[Mapping[str, object]],
    molecules: Sequence[Mapping[str, object]],
    *,
    tolerance_angstrom: float = 0.005,
) -> OptimizedRecordReduction:
    """Remove only post-optimization duplicate geometries.

    No energy window, Pareto criterion, or maximum-count truncation is applied.
    Chemical equivalences are inferred from the molecular fragment contract.
    """

    tolerance = float(tolerance_angstrom)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("duplicate tolerance must be finite and positive")
    return reduce_optimized_structure_records(
        records,
        molecules,
        rmsd_threshold_angstrom=tolerance,
        retention_policy="thermodynamic",
    )


def _experimental_retention_indices(
    records: Sequence[Mapping[str, object]],
    *,
    feature_keys: Sequence[str],
    signature_keys: Sequence[str],
    maximum_count: int | None,
) -> tuple[list[int], dict[int, tuple[str, ...]]]:
    if not records or not (feature_keys or signature_keys):
        return [], {}
    energy = np.asarray(
        [_record_ranking(record, index) for index, record in enumerate(records)],
        dtype=float,
    )
    features = np.empty((len(records), len(feature_keys)), dtype=float)
    for column, key in enumerate(feature_keys):
        for row, record in enumerate(records):
            if key not in record:
                raise ValueError(
                    f"optimized record is missing experimental feature {key!r}"
                )
            features[row, column] = float(record[key])
    if np.any(~np.isfinite(features)):
        raise ValueError("experimental feature values must be finite")
    objectives = (
        energy[:, None]
        if not len(feature_keys)
        else np.column_stack((energy, -features))
    )
    pareto = _nondominated_record_indices(objectives)
    feature_extremes = (
        [int(np.argmax(features[:, column])) for column in range(features.shape[1])]
        if features.shape[1]
        else []
    )
    signature_representatives = []
    if signature_keys:
        groups: dict[tuple[object, ...], list[int]] = {}
        for index, record in enumerate(records):
            signature = tuple(
                _canonical_signature_value(record.get(key))
                for key in signature_keys
            )
            groups.setdefault(signature, []).append(index)
        signature_representatives = [
            min(indices, key=lambda index: (energy[index], index))
            for _signature, indices in sorted(groups.items(), key=lambda item: repr(item[0]))
        ]
    ordered = list(
        dict.fromkeys(
            [int(np.argmin(energy))]
            + feature_extremes
            + sorted(signature_representatives, key=lambda index: (energy[index], index))
            + sorted(pareto, key=lambda index: (energy[index], index))
        )
    )
    if maximum_count is not None:
        ordered = ordered[: int(maximum_count)]
    channels_by_index: dict[int, list[str]] = {index: [] for index in ordered}
    for index in pareto:
        if index in channels_by_index:
            channels_by_index[index].append("pareto-experimental")
    for index in feature_extremes:
        if index in channels_by_index:
            channels_by_index[index].append("feature-extreme")
    for index in signature_representatives:
        if index in channels_by_index:
            channels_by_index[index].append("signature-representative")
    return ordered, {
        index: tuple(channels) for index, channels in channels_by_index.items()
    }


def _nondominated_record_indices(objectives: np.ndarray) -> list[int]:
    retained = []
    for candidate, value in enumerate(np.asarray(objectives, dtype=float)):
        dominated = False
        next_retained = []
        for incumbent in retained:
            other = objectives[incumbent]
            if np.all(other <= value) and np.any(other < value):
                dominated = True
                next_retained.append(incumbent)
                continue
            if np.all(value <= other) and np.any(value < other):
                continue
            next_retained.append(incumbent)
        if not dominated:
            next_retained.append(candidate)
        retained = next_retained
    return retained


def _canonical_signature_value(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _canonical_signature_value(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, np.ndarray):
        return _canonical_signature_value(value.tolist())
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_canonical_signature_value(item) for item in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return repr(value)


def _molecular_fragment_contract(
    molecules: Sequence[Mapping[str, object]],
    atom_count: int,
) -> list[FragmentContract]:
    fragments: list[FragmentContract] = []
    offset = 0
    for molecule in molecules:
        xyz_path = Path(str(molecule.get("xyz_path", ""))).expanduser()
        atoms, coordinates, _comment = read_xyz_atoms_coords(xyz_path)
        symbols = tuple(str(atom) for atom in atoms)
        numbers = tuple(Structure(list(symbols), coordinates.tolist()).Z)
        _cg, graph, _rings, _synthons, _aromaticity = build_topology_objects(
            coordinates, numbers
        )
        local_bonds = tuple(
            sorted(tuple(sorted(map(int, pair))) for pair in graph.bonds)
        )
        identity = (numbers, local_bonds)
        for _copy in range(int(molecule.get("count", 1))):
            indices = tuple(range(offset, offset + len(symbols)))
            bonds = tuple((offset + left, offset + right) for left, right in local_bonds)
            fragments.append((identity, indices, bonds))
            offset += len(symbols)
    if not fragments or offset != atom_count:
        raise ValueError("molecular fragment contract does not match the ensemble")
    return fragments


def _fragment_cache_key(
    molecules: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (
            str(Path(str(molecule.get("xyz_path", ""))).expanduser().resolve()),
            int(molecule.get("count", 1)),
            (
                Path(str(molecule.get("xyz_path", ""))).expanduser().stat().st_mtime_ns
                if Path(str(molecule.get("xyz_path", ""))).expanduser().is_file()
                else -1
            ),
        )
        for molecule in molecules
    )


@lru_cache(maxsize=128)
def _cached_molecular_fragment_contract(
    key: tuple[tuple[str, int, int], ...],
    atom_count: int,
) -> tuple[FragmentContract, ...]:
    molecules = tuple({"xyz_path": path, "count": count} for path, count, _mtime in key)
    return tuple(_molecular_fragment_contract(molecules, atom_count))


def _equivalent_molecular_fragment_groups(
    fragments: Sequence[FragmentContract],
) -> list[list[list[int]]]:
    grouped: dict[
        tuple[tuple[int, ...], tuple[tuple[int, int], ...]], list[list[int]]
    ] = {}
    for identity, indices, _bonds in fragments:
        grouped.setdefault(identity, []).append(list(indices))
    return [group for group in grouped.values() if len(group) > 1]


def _equivalent_terminal_atom_groups(
    fragments: Sequence[FragmentContract],
) -> list[list[int]]:
    groups: list[list[int]] = []
    for (numbers, _local_bonds), indices, bonds in fragments:
        local_of = {global_index: local for local, global_index in enumerate(indices)}
        adjacency = {global_index: set() for global_index in indices}
        for left, right in bonds:
            adjacency[left].add(right)
            adjacency[right].add(left)
        grouped: dict[tuple[int, int], list[int]] = {}
        for atom in indices:
            if len(adjacency[atom]) != 1:
                continue
            neighbour = next(iter(adjacency[atom]))
            grouped.setdefault(
                (int(numbers[local_of[atom]]), int(neighbour)),
                [],
            ).append(atom)
        groups.extend(group for group in grouped.values() if len(group) > 1)
    return groups


def _record_geometry(
    record: Mapping[str, object],
) -> tuple[tuple[str, ...], np.ndarray] | None:
    # Calculation backends conventionally call this field ``atoms`` while
    # geometry/analysis records often call it ``elements``.  Both are the
    # same structural contract and must enter the same reduction path.
    elements = record.get("elements", record.get("atoms"))
    coordinates = record.get("coordinates_angstrom")
    if isinstance(elements, (list, tuple)) and coordinates is not None:
        array = np.asarray(coordinates, dtype=float)
        symbols = tuple(str(value) for value in elements)
        if array.shape == (len(symbols), 3) and np.all(np.isfinite(array)):
            return symbols, array
    for key in ("optimized_xyzin", "geometry", "xyz_path", "path"):
        value = str(record.get(key, "")).strip()
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_file():
            continue
        atoms, array, _comment = read_xyz_atoms_coords(path)
        return tuple(str(atom) for atom in atoms), np.asarray(array, dtype=float)
    return None


def _record_ranking(record: Mapping[str, object], fallback: int) -> float:
    for key in (
        "physical_energy_hartree",
        "energy_hartree",
        "final_energy_hartree",
        "energy",
    ):
        value = record.get(key)
        if value is None:
            continue
        number = float(value)
        if np.isfinite(number):
            return number
    return float(fallback)


__all__ = [
    "OptimizedRecordReduction",
    "StructuralEnsembleReduction",
    "conformer_rmsd",
    "deduplicate_exact_equivalent_structure_records",
    "reduce_molecular_structural_ensemble",
    "reduce_optimized_structure_records",
    "reduce_structural_ensemble",
]
