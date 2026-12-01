"""Chemical classification of RAMA torsions and low-energy basin families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

TORSION_SEQUENCE_SCHEMA = "matrix.rama.torsion_sequence.v1"


@dataclass(frozen=True)
class TorsionProfile:
    """Chemically meaningful metadata for one torsional coordinate.

    Substituent counts exclude the other atom of the central bond.  A profile
    normally derives stiffness from the central Mayer bond order and derives
    periodicity from substitution, independently of the soft/stiff class.
    Explicit overrides cover rings,
    conjugation and other cases where a scalar bond order is insufficient.
    """

    label: str
    central_bond_order: float
    left_substituent_count: int
    right_substituent_count: int
    atoms: tuple[int, int, int, int] | None = None
    stiffness_override: str | None = None
    periodicity_override: int | None = None
    sequence_id: str = "main"

    def __post_init__(self) -> None:
        label = str(self.label).strip()
        order = float(self.central_bond_order)
        left = int(self.left_substituent_count)
        right = int(self.right_substituent_count)
        if not label:
            raise ValueError("torsion profile label must be nonempty")
        if not np.isfinite(order) or order < 0.0:
            raise ValueError("central bond order must be finite and non-negative")
        if left not in range(1, 4) or right not in range(1, 4):
            raise ValueError("central-bond substituent counts must be between 1 and 3")
        atoms = None if self.atoms is None else tuple(int(value) for value in self.atoms)
        if atoms is not None and (len(atoms) != 4 or any(value < 1 for value in atoms)):
            raise ValueError("torsion atoms must contain four positive one-based indices")
        override = None if self.stiffness_override is None else str(self.stiffness_override).lower()
        if override not in {None, "soft", "stiff"}:
            raise ValueError("stiffness override must be 'soft' or 'stiff'")
        periodicity = None if self.periodicity_override is None else int(self.periodicity_override)
        if periodicity is not None and periodicity not in range(1, 7):
            raise ValueError("torsional periodicity must be between 1 and 6")
        sequence_id = str(self.sequence_id).strip()
        if not sequence_id:
            raise ValueError("torsion sequence id must be nonempty")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "central_bond_order", order)
        object.__setattr__(self, "left_substituent_count", left)
        object.__setattr__(self, "right_substituent_count", right)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "stiffness_override", override)
        object.__setattr__(self, "periodicity_override", periodicity)
        object.__setattr__(self, "sequence_id", sequence_id)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "TorsionProfile":
        return cls(
            label=str(payload["label"]),
            central_bond_order=float(payload["central_bond_order"]),
            left_substituent_count=int(payload["left_substituent_count"]),
            right_substituent_count=int(payload["right_substituent_count"]),
            atoms=None if payload.get("atoms") is None else tuple(payload["atoms"]),
            stiffness_override=payload.get("stiffness_override"),
            periodicity_override=payload.get("periodicity_override"),
            sequence_id=str(payload.get("sequence_id", "main")),
        )

    def stiffness(self, *, stiff_bond_order_threshold: float = 1.20) -> str:
        threshold = float(stiff_bond_order_threshold)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("stiff bond-order threshold must be finite and positive")
        if self.stiffness_override is not None:
            return self.stiffness_override
        return "stiff" if self.central_bond_order >= threshold else "soft"

    def periodicity(self, *, stiff_bond_order_threshold: float = 1.20) -> int:
        if self.periodicity_override is not None:
            return self.periodicity_override
        self.stiffness(stiff_bond_order_threshold=stiff_bond_order_threshold)
        return max(self.left_substituent_count, self.right_substituent_count)

    def to_dict(self, *, stiff_bond_order_threshold: float = 1.20) -> dict[str, Any]:
        return {
            "label": self.label,
            "atoms": None if self.atoms is None else list(self.atoms),
            "central_bond_order": self.central_bond_order,
            "left_substituent_count": self.left_substituent_count,
            "right_substituent_count": self.right_substituent_count,
            "stiffness": self.stiffness(
                stiff_bond_order_threshold=stiff_bond_order_threshold
            ),
            "periodicity": self.periodicity(
                stiff_bond_order_threshold=stiff_bond_order_threshold
            ),
            "stiffness_override": self.stiffness_override,
            "periodicity_override": self.periodicity_override,
            "sequence_id": self.sequence_id,
        }


def normalize_torsion_profiles(
    values: Sequence[TorsionProfile | Mapping[str, Any]],
) -> tuple[TorsionProfile, ...]:
    profiles = tuple(
        value if isinstance(value, TorsionProfile) else TorsionProfile.from_mapping(value)
        for value in values
    )
    labels = [profile.label for profile in profiles]
    if len(set(labels)) != len(labels):
        raise ValueError("torsion profile labels must be unique")
    validate_continuous_torsion_sequences(profiles)
    return profiles


def validate_continuous_torsion_sequences(
    profiles: Sequence[TorsionProfile],
) -> None:
    """Require terminal-to-terminal atom continuity within every sequence.

    For consecutive dihedrals ``(a,b,c,d)`` and ``(b,c,d,e)``, the last three
    atoms of the first definition must exactly match the first three atoms of
    the next. This makes the table order a chemically defined traversal rather
    than an arbitrary primitive-coordinate or archive order.
    """

    groups: dict[str, list[TorsionProfile]] = {}
    for profile in profiles:
        groups.setdefault(profile.sequence_id, []).append(profile)
    for sequence_id, sequence in groups.items():
        for left, right in zip(sequence, sequence[1:]):
            if left.atoms is None or right.atoms is None:
                continue
            if left.atoms[1:] != right.atoms[:3]:
                raise ValueError(
                    "torsion sequence is not atomically continuous: "
                    f"{sequence_id}:{left.label}->{right.label}"
                )


def wrapped_difference_deg(left: float, right: float) -> float:
    """Return the signed shortest angular displacement in [-180, 180)."""

    return float((float(left) - float(right) + 180.0) % 360.0 - 180.0)


def stiff_well_signature(
    torsions_deg: Sequence[float],
    reference_deg: Sequence[float],
    profiles: Sequence[TorsionProfile | Mapping[str, Any]],
    *,
    stiff_bond_order_threshold: float = 1.20,
) -> tuple[int, ...]:
    """Assign a minimum to discrete wells of all stiff torsions.

    Periodicity identifies the number of stiff wells.  Distinct wells are kept
    as distinct low-energy network components even though the functional form
    is periodic; moving between them requires crossing the stiff barrier.
    """

    normalized = normalize_torsion_profiles(profiles)
    values = np.asarray(torsions_deg, dtype=float)
    reference = np.asarray(reference_deg, dtype=float)
    if values.shape != (len(normalized),) or reference.shape != values.shape:
        raise ValueError("torsion values and reference must match the profile count")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(reference)):
        raise ValueError("torsion values and reference must be finite")
    signature: list[int] = []
    for value, origin, profile in zip(values, reference, normalized):
        if profile.stiffness(stiff_bond_order_threshold=stiff_bond_order_threshold) != "stiff":
            continue
        periodicity = profile.periodicity(
            stiff_bond_order_threshold=stiff_bond_order_threshold
        )
        spacing = 360.0 / periodicity
        displacement = (float(value) - float(origin)) % 360.0
        signature.append(int(np.floor(displacement / spacing + 0.5)) % periodicity)
    return tuple(signature)


def partition_stiff_torsion_families(
    minimum_torsions_deg: Mapping[str, Sequence[float]],
    profiles: Sequence[TorsionProfile | Mapping[str, Any]],
    *,
    reference_minimum_id: str,
    stiff_bond_order_threshold: float = 1.20,
) -> dict[str, int]:
    """Return stable 1-based low-energy family numbers for all minima."""

    normalized = normalize_torsion_profiles(profiles)
    values = {
        str(key): tuple(float(value) for value in torsions)
        for key, torsions in minimum_torsions_deg.items()
    }
    reference_id = str(reference_minimum_id)
    if reference_id not in values:
        raise KeyError(f"unknown stiff-family reference minimum: {reference_id}")
    if any(len(torsions) != len(normalized) for torsions in values.values()):
        raise ValueError("each minimum must provide one value per torsion profile")
    reference = values[reference_id]
    signatures = {
        minimum_id: stiff_well_signature(
            torsions,
            reference,
            normalized,
            stiff_bond_order_threshold=stiff_bond_order_threshold,
        )
        for minimum_id, torsions in values.items()
    }
    unique = sorted(set(signatures.values()))
    family_by_signature = {signature: index for index, signature in enumerate(unique, 1)}
    return {
        minimum_id: family_by_signature[signature]
        for minimum_id, signature in signatures.items()
    }


def required_low_energy_connections(
    minimum_torsions_deg: Mapping[str, Sequence[float]],
    profiles: Sequence[TorsionProfile | Mapping[str, Any]],
    stiff_family_by_minimum: Mapping[str, int],
    confirmed_pairs: Sequence[tuple[str, str]],
    *,
    stiff_bond_order_threshold: float = 1.20,
) -> tuple[tuple[str, str], ...]:
    """Return the minimum soft-coordinate edges needed to connect each family.

    Confirmed TS edges seed a disjoint-set forest. Candidate edges never cross
    a stiff well and are ranked by wrapped Euclidean distance using *only* soft
    torsions. Kruskal completion then returns a deterministic minimum spanning
    set. An empty result means every stiff family is already connected.
    """

    normalized = normalize_torsion_profiles(profiles)
    values = {
        str(key): np.asarray(tuple(float(value) for value in torsions), dtype=float)
        for key, torsions in minimum_torsions_deg.items()
    }
    families = {str(key): int(value) for key, value in stiff_family_by_minimum.items()}
    if set(values) != set(families):
        raise ValueError("torsion values and stiff-family assignments must cover the same minima")
    if any(array.shape != (len(normalized),) for array in values.values()):
        raise ValueError("each minimum must provide one value per torsion profile")
    soft_indices = tuple(
        index
        for index, profile in enumerate(normalized)
        if profile.stiffness(stiff_bond_order_threshold=stiff_bond_order_threshold) == "soft"
    )
    parent = {minimum_id: minimum_id for minimum_id in values}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> bool:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return False
        first, second = sorted((left_root, right_root))
        parent[second] = first
        return True

    for left, right in confirmed_pairs:
        left_id, right_id = str(left), str(right)
        if left_id not in values or right_id not in values:
            raise KeyError(f"confirmed TS pair references an unknown minimum: {(left, right)}")
        if families[left_id] == families[right_id]:
            union(left_id, right_id)

    candidates: list[tuple[float, str, str]] = []
    minima = sorted(values)
    for left_index, left in enumerate(minima):
        for right in minima[left_index + 1 :]:
            if families[left] != families[right]:
                continue
            squared_distance = sum(
                wrapped_difference_deg(values[left][index], values[right][index]) ** 2
                for index in soft_indices
            )
            candidates.append((float(np.sqrt(squared_distance)), left, right))
    candidates.sort()
    required: list[tuple[str, str]] = []
    for _distance, left, right in candidates:
        if union(left, right):
            required.append((left, right))
    return tuple(required)


__all__ = [
    "TORSION_SEQUENCE_SCHEMA",
    "TorsionProfile",
    "normalize_torsion_profiles",
    "partition_stiff_torsion_families",
    "required_low_energy_connections",
    "stiff_well_signature",
    "validate_continuous_torsion_sequences",
    "wrapped_difference_deg",
]
