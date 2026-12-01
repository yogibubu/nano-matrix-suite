"""Mandatory pre-IRC equivalence check for RAMA stationary basins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import ReactionMinimum


@dataclass(frozen=True)
class BasinEquivalenceResult:
    """Deterministic classes and provenance of the basin equivalence audit."""

    classes: tuple[tuple[str, ...], ...]
    representative_by_id: dict[str, str]
    pair_rmsd_angstrom: dict[str, float]
    rmsd_tolerance_angstrom: float
    energy_tolerance_hartree: float | None

    @property
    def is_verified(self) -> bool:
        return bool(self.classes)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.rama.basin_equivalence.v1",
            "verified": self.is_verified,
            "classes": [list(group) for group in self.classes],
            "representative_by_id": dict(self.representative_by_id),
            "pair_rmsd_angstrom": dict(self.pair_rmsd_angstrom),
            "rmsd_tolerance_angstrom": self.rmsd_tolerance_angstrom,
            "energy_tolerance_hartree": self.energy_tolerance_hartree,
        }


def _rmsd(reference: np.ndarray, candidate: np.ndarray) -> float:
    a = reference - reference.mean(axis=0)
    b = candidate - candidate.mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag((1.0, 1.0, d)) @ u.T
    return float(np.sqrt(np.mean(np.sum((a @ rotation - b) ** 2, axis=1))))


def verify_basin_equivalence(
    minima: Sequence[ReactionMinimum],
    *,
    permutations: Sequence[Sequence[int]] = (),
    rmsd_tolerance_angstrom: float = 1.0e-3,
    energy_tolerance_hartree: float | None = 1.0e-6,
) -> BasinEquivalenceResult:
    """Audit basin uniqueness before any RAMA network or IRC calculation.

    ``permutations`` contains allowed atom-index permutations (zero based),
    e.g. swaps of chemically equivalent hydrogens.  The audit is mandatory in
    production workflows: equivalent basins are represented by the first
    identifier in each class and must not generate duplicate IRC jobs.
    """

    minima = tuple(minima)
    if not minima:
        raise ValueError("at least one minimum is required")
    if rmsd_tolerance_angstrom <= 0 or not np.isfinite(rmsd_tolerance_angstrom):
        raise ValueError("rmsd_tolerance_angstrom must be finite and positive")
    ids = [minimum.minimum_id for minimum in minima]
    if len(set(ids)) != len(ids):
        raise ValueError("minimum identifiers must be unique")
    n_atoms = len(minima[0].atoms)
    allowed = [tuple(range(n_atoms))]
    for permutation in permutations:
        item = tuple(int(index) for index in permutation)
        if len(item) != n_atoms or sorted(item) != list(range(n_atoms)):
            raise ValueError("each atom permutation must be a complete permutation")
        allowed.append(item)

    parent = list(range(len(minima)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    pair_rmsd: dict[str, float] = {}
    for i, left in enumerate(minima):
        for j in range(i + 1, len(minima)):
            right = minima[j]
            if left.atoms != right.atoms:
                continue
            if energy_tolerance_hartree is not None and left.energy_hartree is not None and right.energy_hartree is not None:
                if abs(left.energy_hartree - right.energy_hartree) > energy_tolerance_hartree:
                    continue
            value = min(_rmsd(left.coordinates_angstrom, right.coordinates_angstrom[list(permutation)]) for permutation in allowed)
            pair_rmsd[f"{left.minimum_id}:{right.minimum_id}"] = value
            if value <= rmsd_tolerance_angstrom:
                union(i, j)

    groups: dict[int, list[str]] = {}
    for index, minimum in enumerate(minima):
        groups.setdefault(find(index), []).append(minimum.minimum_id)
    classes = tuple(tuple(group) for group in groups.values())
    representatives = {minimum_id: group[0] for group in classes for minimum_id in group}
    return BasinEquivalenceResult(classes, representatives, pair_rmsd, float(rmsd_tolerance_angstrom), energy_tolerance_hartree)


__all__ = ["BasinEquivalenceResult", "verify_basin_equivalence"]
