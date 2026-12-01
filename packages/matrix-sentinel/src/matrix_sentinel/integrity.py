"""General molecular-integrity checks for nonreactive exploration workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.elements import atomic_number


@dataclass(frozen=True)
class MolecularIntegrityReport:
    """Connectivity audit relative to a frozen reference geometry."""

    valid: bool
    broken_bonds: tuple[tuple[int, int, float], ...]
    compressed_bonds: tuple[tuple[int, int, float], ...]
    unexpected_interfragment_bonds: tuple[tuple[int, int, float], ...]


def molecular_integrity_report(
    elements: Sequence[str],
    reference_coordinates_angstrom: Sequence[Sequence[float]],
    candidate_coordinates_angstrom: Sequence[Sequence[float]],
    required_bonds: Sequence[Sequence[int]],
    *,
    fragment_atom_groups: Sequence[Sequence[int]] = (),
    minimum_bond_ratio: float = 0.65,
    maximum_bond_ratio: float = 1.45,
    new_bond_covalent_scale: float = 1.15,
) -> MolecularIntegrityReport:
    """Detect dissociation, severe compression and unrequested bond formation.

    The caller supplies reference bonds and arbitrary molecular fragments.
    Consequently the check is independent of solvent identity.  Reactive
    workflows can omit fragment groups or disable this audit explicitly.
    """

    atoms = tuple(str(element) for element in elements)
    reference = np.asarray(reference_coordinates_angstrom, dtype=float)
    candidate = np.asarray(candidate_coordinates_angstrom, dtype=float)
    if (
        reference.shape != candidate.shape
        or reference.ndim != 2
        or reference.shape != (len(atoms), 3)
        or np.any(~np.isfinite(reference))
        or np.any(~np.isfinite(candidate))
        or not 0.0 < minimum_bond_ratio < maximum_bond_ratio
        or not np.isfinite(new_bond_covalent_scale)
        or new_bond_covalent_scale <= 0.0
    ):
        raise ValueError("invalid molecular-integrity geometry or thresholds")
    raw_bonds = tuple(tuple(pair) for pair in required_bonds)
    bonds = {
        tuple(sorted((int(pair[0]), int(pair[1]))))
        for pair in raw_bonds
        if len(pair) == 2
    }
    if (
        len(bonds) != len(raw_bonds)
        or any(left < 0 or right >= len(atoms) or left == right for left, right in bonds)
    ):
        raise ValueError("required bonds must be unique valid atom pairs")

    broken = []
    compressed = []
    for left, right in sorted(bonds):
        reference_distance = float(np.linalg.norm(reference[left] - reference[right]))
        candidate_distance = float(np.linalg.norm(candidate[left] - candidate[right]))
        ratio = candidate_distance / reference_distance
        item = (left, right, ratio)
        if ratio > maximum_bond_ratio:
            broken.append(item)
        elif ratio < minimum_bond_ratio:
            compressed.append(item)

    fragment_by_atom: dict[int, int] = {}
    for fragment, group in enumerate(fragment_atom_groups):
        for raw_index in group:
            index = int(raw_index)
            if index < 0 or index >= len(atoms) or index in fragment_by_atom:
                raise ValueError("fragment atom groups must be disjoint valid indices")
            fragment_by_atom[index] = fragment
    unexpected = []
    if fragment_by_atom:
        for left in range(len(atoms)):
            if left not in fragment_by_atom:
                continue
            left_radius = covalent_radius(atomic_number(atoms[left]) or 0) or 0.75
            for right in range(left):
                if (
                    right not in fragment_by_atom
                    or fragment_by_atom[left] == fragment_by_atom[right]
                    or (right, left) in bonds
                ):
                    continue
                right_radius = covalent_radius(atomic_number(atoms[right]) or 0) or 0.75
                threshold = new_bond_covalent_scale * (left_radius + right_radius)
                distance = float(np.linalg.norm(candidate[left] - candidate[right]))
                if distance <= threshold:
                    unexpected.append((right, left, distance))
    return MolecularIntegrityReport(
        valid=not (broken or compressed or unexpected),
        broken_bonds=tuple(broken),
        compressed_bonds=tuple(compressed),
        unexpected_interfragment_bonds=tuple(unexpected),
    )


def interfragment_clash_violations_batch(
    moving_fragments_angstrom: np.ndarray,
    fixed_coordinates_angstrom: np.ndarray,
    moving_fixed_minimum_distances_angstrom: np.ndarray,
    moving_moving_minimum_distances_angstrom: np.ndarray,
) -> np.ndarray:
    """Return summed short-contact deficits for a rigid-fragment population.

    Threshold matrices are explicit so the kernel is independent of element,
    force-field and solvent identity.
    """

    moving = np.asarray(moving_fragments_angstrom, dtype=float)
    fixed = np.asarray(fixed_coordinates_angstrom, dtype=float)
    moving_fixed = np.asarray(
        moving_fixed_minimum_distances_angstrom, dtype=float
    )
    moving_moving = np.asarray(
        moving_moving_minimum_distances_angstrom, dtype=float
    )
    if (
        moving.ndim != 4
        or moving.shape[3] != 3
        or fixed.ndim != 2
        or fixed.shape[1] != 3
        or moving_fixed.shape != (moving.shape[2], len(fixed))
        or moving_moving.shape != (moving.shape[2], moving.shape[2])
        or np.any(~np.isfinite(moving))
        or np.any(~np.isfinite(fixed))
        or np.any(~np.isfinite(moving_fixed))
        or np.any(~np.isfinite(moving_moving))
        or np.any(moving_fixed < 0.0)
        or np.any(moving_moving < 0.0)
    ):
        raise ValueError("invalid rigid-fragment clash population or thresholds")
    fixed_distance = np.linalg.norm(
        moving[:, :, :, None, :] - fixed[None, None, None, :, :],
        axis=4,
    )
    violation = np.sum(
        np.maximum(
            0.0,
            moving_fixed[None, None, :, :] - fixed_distance,
        ),
        axis=(1, 2, 3),
    )
    for left in range(moving.shape[1]):
        for right in range(left):
            distance = np.linalg.norm(
                moving[:, left, :, None, :]
                - moving[:, right, None, :, :],
                axis=3,
            )
            violation += np.sum(
                np.maximum(
                    0.0,
                    moving_moving[None, :, :] - distance,
                ),
                axis=(1, 2),
            )
    return violation
