"""Reaction-path ensemble contracts for MATRIX.

RAMA owns reaction-path hypotheses and their provenance.  Point scheduling
and genetic operators remain SENTINEL responsibilities; geometry realization
and E/G/H or TS validation remain LINK responsibilities; reduction remains
CYPHER responsibility.  This module deliberately contains no duplicate
optimizer or clustering implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import json
from matrix_sentinel import GeneticCoordinateSpec, coordinate_specs_from_contract
from matrix_chem.geometry_alignment import kabsch_rotation

from .torsions import TorsionProfile, partition_stiff_torsion_families


RAMA_PATH_SCHEMA = "matrix.rama.reaction_path_ensemble.v1"
RAMA_CYPHER_HANDOFF_SCHEMA = "matrix.rama.cypher_handoff.v1"


@dataclass(frozen=True)
class ReactionMinimum:
    """A stationary minimum imported from an existing MATRIX archive."""

    minimum_id: str
    atoms: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    energy_hartree: float | None = None
    sonic_contract: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        minimum_id = str(self.minimum_id).strip()
        atoms = tuple(str(atom) for atom in self.atoms)
        coordinates = np.asarray(self.coordinates_angstrom, dtype=float)
        if not minimum_id or not atoms or coordinates.shape != (len(atoms), 3):
            raise ValueError("RAMA minima need an id, atoms and an n_atoms x 3 geometry")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("RAMA minimum coordinates must be finite")
        if self.energy_hartree is not None and not np.isfinite(float(self.energy_hartree)):
            raise ValueError("RAMA minimum energy must be finite")
        object.__setattr__(self, "minimum_id", minimum_id)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "coordinates_angstrom", coordinates.copy())
        object.__setattr__(self, "energy_hartree", None if self.energy_hartree is None else float(self.energy_hartree))
        object.__setattr__(self, "sonic_contract", dict(self.sonic_contract))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "minimum_id": self.minimum_id,
            "atoms": list(self.atoms),
            "coordinates_angstrom": self.coordinates_angstrom.tolist(),
            "energy_hartree": self.energy_hartree,
            "sonic_contract": dict(self.sonic_contract),
            "metadata": dict(self.metadata),
        }


def candidate_minimum_pairs(
    minima: Sequence[ReactionMinimum],
    *,
    maximum_pairs: int | None = None,
    relative_energy_window_hartree: float | None = None,
    minimum_torsions_deg: Mapping[str, Sequence[float]] | None = None,
    torsion_profiles: Sequence[TorsionProfile | Mapping[str, Any]] = (),
    exclude_stiff_crossings: bool = True,
    stiff_bond_order_threshold: float = 1.20,
) -> tuple[tuple[str, str], ...]:
    """Rank possible connections without duplicating SENTINEL's GA.

    The result is only an initial edge population. SENTINEL remains the owner
    of selection, mutation, crossover and restart scheduling.
    """

    unique = {minimum.minimum_id: minimum for minimum in minima}
    if len(unique) != len(minima):
        raise ValueError("RAMA minimum identifiers must be unique")
    if not unique:
        return ()
    energies = [minimum.energy_hartree for minimum in unique.values()]
    finite_energies = [value for value in energies if value is not None]
    floor = min(finite_energies) if finite_energies else None
    profiles = tuple(torsion_profiles)
    stiff_families: dict[str, int] = {}
    if profiles:
        if minimum_torsions_deg is None:
            raise ValueError("torsion values are required when torsion profiles are supplied")
        missing = sorted(set(unique) - {str(key) for key in minimum_torsions_deg})
        if missing:
            raise ValueError(f"missing torsion values for minima: {missing}")
        absolute_minimum = min(
            unique.values(),
            key=lambda minimum: (
                float("inf") if minimum.energy_hartree is None else minimum.energy_hartree,
                minimum.minimum_id,
            ),
        )
        stiff_families = partition_stiff_torsion_families(
            minimum_torsions_deg,
            profiles,
            reference_minimum_id=absolute_minimum.minimum_id,
            stiff_bond_order_threshold=stiff_bond_order_threshold,
        )
    window = None if relative_energy_window_hartree is None else float(relative_energy_window_hartree)
    if window is not None and (not np.isfinite(window) or window < 0.0):
        raise ValueError("relative energy window must be finite and non-negative")
    ranked: list[tuple[float, str, str]] = []
    values = tuple(unique.values())
    for left_index, left in enumerate(values):
        if floor is not None and left.energy_hartree is not None and window is not None:
            if left.energy_hartree - floor > window:
                continue
        for right in values[left_index + 1 :]:
            if left.atoms != right.atoms:
                continue
            if (
                profiles
                and exclude_stiff_crossings
                and stiff_families[left.minimum_id] != stiff_families[right.minimum_id]
            ):
                continue
            if floor is not None and right.energy_hartree is not None and window is not None:
                if right.energy_hartree - floor > window:
                    continue
            moving = right.coordinates_angstrom - np.mean(right.coordinates_angstrom, axis=0)
            reference = left.coordinates_angstrom - np.mean(left.coordinates_angstrom, axis=0)
            rotation = kabsch_rotation(moving, reference)
            aligned = moving @ rotation
            rmsd = float(np.sqrt(np.mean((aligned - reference) ** 2)))
            first, second = sorted((left.minimum_id, right.minimum_id))
            ranked.append((rmsd, first, second))
    ranked.sort()
    if maximum_pairs is not None:
        if int(maximum_pairs) < 1:
            raise ValueError("maximum_pairs must be positive")
        ranked = ranked[: int(maximum_pairs)]
    return tuple((first, second) for _rmsd, first, second in ranked)


def union_sonic_contracts(contracts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Create a coherent wire-level SONIC union keyed by coordinate labels."""

    if not contracts:
        raise ValueError("at least one SONIC contract is required")
    merged = dict(contracts[0])
    active = dict(merged.get("active_variables", {}))
    sonic = dict(merged.get("sonic", {}))
    active_variables = {str(item.get("name", label)): dict(item) for label, item in zip(
        active.get("variable_labels", ()), active.get("variables", ()), strict=False
    ) if isinstance(item, Mapping)}
    sonic_values = dict(zip(sonic.get("labels", ()), sonic.get("reference_values", ()), strict=False))
    conflicts: list[str] = []
    for contract in contracts[1:]:
        other_active = contract.get("active_variables", {})
        if isinstance(other_active, Mapping):
            for label, item in zip(other_active.get("variable_labels", ()), other_active.get("variables", ()), strict=False):
                key = str(label)
                if isinstance(item, Mapping):
                    if key in active_variables and json.dumps(active_variables[key], sort_keys=True) != json.dumps(dict(item), sort_keys=True):
                        raise ValueError(f"conflicting SONIC active-variable definition: {key}")
                    active_variables.setdefault(key, dict(item))
        other_sonic = contract.get("sonic", {})
        if isinstance(other_sonic, Mapping):
            for label, value in zip(other_sonic.get("labels", ()), other_sonic.get("reference_values", ()), strict=False):
                key = str(label)
                if key in sonic_values and sonic_values[key] != value:
                    conflicts.append(key)
                    continue
                sonic_values.setdefault(key, value)
    if active_variables:
        active["variable_labels"] = list(active_variables)
        active["variables"] = list(active_variables.values())
    if sonic_values:
        sonic["labels"] = list(sonic_values)
        sonic["reference_values"] = list(sonic_values.values())
    merged["active_variables"] = active
    merged["sonic"] = sonic
    merged["union_source_count"] = len(contracts)
    if conflicts:
        merged["sonic_conflicts"] = sorted(set(conflicts))
    return merged


def _finite_coordinates(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 3 or array.shape[2:] != (3,) or len(array) == 0:
        raise ValueError(f"{name} must have shape (n_images, n_atoms, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return array.copy()


@dataclass(frozen=True)
class ReactionPathCandidate:
    """One proposed path connecting two already-known stationary structures."""

    path_id: str
    start_id: str
    end_id: str
    images_angstrom: np.ndarray
    active_atoms: tuple[int, ...] = ()
    ts_image_index: int | None = None
    energies_hartree: tuple[float, ...] = ()
    bond_changes: tuple[Mapping[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        path_id, start_id, end_id = (str(self.path_id), str(self.start_id), str(self.end_id))
        if not path_id or not start_id or not end_id or start_id == end_id:
            raise ValueError("a RAMA path needs distinct nonempty endpoint identifiers")
        images = _finite_coordinates(self.images_angstrom, name="path images")
        active_atoms = tuple(int(index) for index in self.active_atoms)
        if any(index < 1 for index in active_atoms):
            raise ValueError("RAMA active atom indices are one-based and positive")
        if active_atoms and any(index > images.shape[1] for index in active_atoms):
            raise ValueError("RAMA active atom index exceeds the path atom count")
        energies = tuple(float(value) for value in self.energies_hartree)
        if energies and (len(energies) != len(images) or not np.all(np.isfinite(energies))):
            raise ValueError("RAMA path energies must match the image count and be finite")
        if self.ts_image_index is not None:
            ts_index = int(self.ts_image_index)
            if ts_index < 0 or ts_index >= len(images):
                raise ValueError("RAMA TS image index is outside the path")
        else:
            ts_index = None
        object.__setattr__(self, "path_id", path_id)
        object.__setattr__(self, "start_id", start_id)
        object.__setattr__(self, "end_id", end_id)
        object.__setattr__(self, "images_angstrom", images)
        object.__setattr__(self, "active_atoms", active_atoms)
        object.__setattr__(self, "ts_image_index", ts_index)
        object.__setattr__(self, "energies_hartree", energies)
        object.__setattr__(self, "bond_changes", tuple(dict(item) for item in self.bond_changes))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "start_id": self.start_id,
            "end_id": self.end_id,
            "images_angstrom": self.images_angstrom.tolist(),
            "active_atoms": list(self.active_atoms),
            "ts_image_index": self.ts_image_index,
            "energies_hartree": list(self.energies_hartree),
            "bond_changes": [dict(item) for item in self.bond_changes],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ReactionPathEnsemble:
    """Restartable, sampler-neutral collection passed through MATRIX tools."""

    run_id: str
    paths: tuple[ReactionPathCandidate, ...]
    coordinate_contract: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema: str = RAMA_PATH_SCHEMA

    def __post_init__(self) -> None:
        if not str(self.run_id):
            raise ValueError("RAMA run_id must be nonempty")
        paths = tuple(self.paths)
        if len({path.path_id for path in paths}) != len(paths):
            raise ValueError("RAMA path identifiers must be unique")
        object.__setattr__(self, "run_id", str(self.run_id))
        object.__setattr__(self, "paths", paths)
        object.__setattr__(self, "coordinate_contract", dict(self.coordinate_contract))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def coordinate_specs(self) -> tuple[GeneticCoordinateSpec, ...]:
        """Reuse SENTINEL's frozen active-variable normalization."""

        active = self.coordinate_contract.get("active_variables", self.coordinate_contract)
        return coordinate_specs_from_contract(active if isinstance(active, Mapping) else {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "coordinate_contract": dict(self.coordinate_contract),
            "paths": [path.to_dict() for path in self.paths],
            "metadata": dict(self.metadata),
        }

    def cypher_handoff(self) -> dict[str, Any]:
        """Build a CYPHER input without duplicating its clustering logic."""

        return {
            "schema": RAMA_CYPHER_HANDOFF_SCHEMA,
            "run_id": self.run_id,
            "source": "RAMA",
            "paths": [path.to_dict() for path in self.paths],
            "metadata": dict(self.metadata),
        }


def normalize_path_images(images: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Shared boundary helper for callers constructing a path from JSON."""

    return _finite_coordinates(np.asarray(images, dtype=float), name="path images")


__all__ = [
    "RAMA_CYPHER_HANDOFF_SCHEMA",
    "RAMA_PATH_SCHEMA",
    "ReactionPathCandidate",
    "ReactionPathEnsemble",
    "normalize_path_images",
]
