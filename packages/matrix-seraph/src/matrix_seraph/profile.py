"""Validated coordination profile for SERAPH solvent workflows."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


SERAPH_EXPERIMENT_PROFILE_SCHEMA = "matrix.seraph.experiment-profile.v1"
HARTREE_TO_KCAL_MOL = 627.5094740631


@dataclass(frozen=True)
class GasPhaseClusterModel:
    """Declarative gas-cluster target with only a distant dissociation guard."""

    maximum_fragment_centroid_distance_angstrom: float = 12.0
    noncovalent_contact_scale: float = 1.15
    dissociation_guard_padding_angstrom: float | None = None

    def __post_init__(self) -> None:
        if (
            not math.isfinite(float(self.maximum_fragment_centroid_distance_angstrom))
            or float(self.maximum_fragment_centroid_distance_angstrom) <= 0.0
        ):
            raise ValueError("gas-phase centroid-distance guard must be positive")
        if (
            not math.isfinite(float(self.noncovalent_contact_scale))
            or float(self.noncovalent_contact_scale) <= 1.0
        ):
            raise ValueError("gas-phase noncovalent contact scale must exceed one")
        if self.dissociation_guard_padding_angstrom is not None:
            legacy = float(self.dissociation_guard_padding_angstrom)
            if not math.isfinite(legacy) or legacy <= 0.0:
                raise ValueError("legacy gas-phase dissociation guard must be positive")
            if self.maximum_fragment_centroid_distance_angstrom == 12.0:
                object.__setattr__(
                    self, "maximum_fragment_centroid_distance_angstrom", legacy
                )

    name = "gas-phase"
    use_cpcm = False
    use_shell_fitness = False
    wall_role = "anti-dissociation-only"


def fragment_centroid_distance_violations(
    coordinate_population_angstrom: np.ndarray,
    fragment_atom_groups: tuple[tuple[int, ...], ...],
    maximum_distance_angstrom: float,
) -> np.ndarray:
    """Return maximum fragment-centroid distance excess for each geometry."""

    population = np.asarray(coordinate_population_angstrom, dtype=float)
    groups = tuple(tuple(int(atom) for atom in group) for group in fragment_atom_groups)
    maximum = float(maximum_distance_angstrom)
    if (
        population.ndim != 3
        or population.shape[2] != 3
        or np.any(~np.isfinite(population))
        or len(groups) < 2
        or any(not group or min(group) < 0 or max(group) >= population.shape[1] for group in groups)
        or len({atom for group in groups for atom in group}) != sum(map(len, groups))
        or not math.isfinite(maximum)
        or maximum <= 0.0
    ):
        raise ValueError("invalid fragment-centroid dissociation guard")
    centroids = np.stack(
        [np.mean(population[:, group, :], axis=1) for group in groups], axis=1
    )
    distances = np.linalg.norm(
        centroids[:, :, None, :] - centroids[:, None, :, :], axis=3
    )
    return np.maximum(0.0, np.max(distances, axis=(1, 2)) - maximum)


def fragment_contact_connectivity_violations(
    coordinate_population_angstrom: np.ndarray,
    fragment_atom_groups: tuple[tuple[int, ...], ...],
    atomic_contact_radii_angstrom: np.ndarray,
    *,
    contact_scale: float = 1.15,
) -> np.ndarray:
    """Return the number of missing links in each generic fragment contact graph.

    Two fragments are adjacent when at least one interfragment atom pair is no
    farther apart than ``contact_scale`` times the sum of its descriptor van der
    Waals radii.  The graph may connect through any fragment, so this rejects
    dissociation without imposing direct solute contact, hydrogen bonding, a
    solvent-chain motif, or first-shell coverage.
    """

    population = np.asarray(coordinate_population_angstrom, dtype=float)
    groups = tuple(tuple(int(atom) for atom in group) for group in fragment_atom_groups)
    radii = np.asarray(atomic_contact_radii_angstrom, dtype=float)
    scale = float(contact_scale)
    if (
        population.ndim != 3
        or population.shape[2] != 3
        or np.any(~np.isfinite(population))
        or radii.shape != (population.shape[1],)
        or np.any(~np.isfinite(radii))
        or np.any(radii <= 0.0)
        or len(groups) < 2
        or any(not group or min(group) < 0 or max(group) >= population.shape[1] for group in groups)
        or len({atom for group in groups for atom in group}) != sum(map(len, groups))
        or not math.isfinite(scale)
        or scale <= 1.0
    ):
        raise ValueError("invalid fragment-contact connectivity request")
    candidate_count = population.shape[0]
    fragment_count = len(groups)
    adjacency = np.broadcast_to(
        np.eye(fragment_count, dtype=bool),
        (candidate_count, fragment_count, fragment_count),
    ).copy()
    for left in range(fragment_count):
        left_atoms = np.asarray(groups[left], dtype=int)
        for right in range(left):
            right_atoms = np.asarray(groups[right], dtype=int)
            distances = np.linalg.norm(
                population[:, left_atoms, None, :]
                - population[:, None, right_atoms, :],
                axis=3,
            )
            thresholds = scale * (
                radii[left_atoms, None] + radii[None, right_atoms]
            )
            contact = np.any(distances <= thresholds[None, :, :], axis=(1, 2))
            adjacency[:, left, right] = contact
            adjacency[:, right, left] = contact
    reachability = adjacency
    for intermediate in range(fragment_count):
        reachability |= (
            reachability[:, :, intermediate, None]
            & reachability[:, None, intermediate, :]
        )
    component_count = np.ones(candidate_count, dtype=int)
    assigned = np.zeros((candidate_count, fragment_count), dtype=bool)
    rows = np.arange(candidate_count)
    for fragment in range(fragment_count):
        new_component = ~assigned[:, fragment]
        component_count += new_component.astype(int)
        assigned |= reachability[rows, fragment] & new_component[:, None]
    component_count -= 1
    return np.maximum(0, component_count - 1).astype(float)


@dataclass(frozen=True)
class SolutionFirstShellModel:
    """Declarative solution target with CPCM, confinement, and shell topology."""

    dielectric: float = 80.2
    coverage_minimum: float = 0.5
    solvent_chain_feature: str = "hydrogen-bond-network"
    solute_coverage_feature: str = "direct-shell-coverage"

    def __post_init__(self) -> None:
        if (
            not math.isfinite(float(self.dielectric))
            or float(self.dielectric) <= 1.0
        ):
            raise ValueError("solution dielectric must exceed one")
        if (
            not math.isfinite(float(self.coverage_minimum))
            or not 0.0 <= float(self.coverage_minimum) <= 1.0
        ):
            raise ValueError("solution coverage minimum must lie in [0, 1]")
        if not self.solvent_chain_feature.strip():
            raise ValueError("solution chain feature must be non-empty")
        if not self.solute_coverage_feature.strip():
            raise ValueError("solution coverage feature must be non-empty")

    name = "first-shell-cpcm"
    use_cpcm = True
    use_shell_fitness = True
    wall_role = "first-shell-confinement"


@dataclass(frozen=True)
class SearchRobustnessPolicy:
    """Adaptive multi-seed convergence and distant-guard audit defaults."""

    minimum_seeds: int = 3
    maximum_seeds: int = 8
    stable_seed_patience: int = 2
    best_energy_tolerance_kcal_mol: float = 0.25
    guard_minimum_margin_angstrom: float = 1.0
    guard_expansion_factor: float = 1.25

    def __post_init__(self) -> None:
        if (
            int(self.minimum_seeds) != self.minimum_seeds
            or int(self.maximum_seeds) != self.maximum_seeds
            or int(self.stable_seed_patience) != self.stable_seed_patience
            or self.minimum_seeds < 1
            or self.maximum_seeds < self.minimum_seeds
            or self.stable_seed_patience < 1
        ):
            raise ValueError("invalid adaptive multi-seed limits")
        if (
            not math.isfinite(float(self.best_energy_tolerance_kcal_mol))
            or float(self.best_energy_tolerance_kcal_mol) < 0.0
            or not math.isfinite(float(self.guard_minimum_margin_angstrom))
            or float(self.guard_minimum_margin_angstrom) <= 0.0
            or not math.isfinite(float(self.guard_expansion_factor))
            or float(self.guard_expansion_factor) <= 1.0
        ):
            raise ValueError("invalid multi-seed energy or guard convergence controls")

    def converged(
        self,
        *,
        completed_seeds: int,
        consecutive_stable_seeds: int,
    ) -> bool:
        return (
            int(completed_seeds) >= self.minimum_seeds
            and int(consecutive_stable_seeds) >= self.stable_seed_patience
        )


@dataclass(frozen=True)
class EnsembleRetentionPolicy:
    """Thermodynamic base filter plus optional experimental CYPHER retention."""

    mode: Literal["count", "energy-window"]
    retained_minima: int | None = None
    energy_window_kcal_mol: float | None = None
    rmsd_threshold_angstrom: float = 0.35
    selection: Literal[
        "thermodynamic", "pareto-experimental", "hybrid"
    ] = "thermodynamic"
    experimental_feature_keys: tuple[str, ...] = ()
    experimental_signature_keys: tuple[str, ...] = ()
    maximum_experimental_minima: int | None = None

    def __post_init__(self) -> None:
        if self.mode == "count":
            if (
                self.retained_minima is None
                or int(self.retained_minima) != self.retained_minima
                or int(self.retained_minima) < 1
            ):
                raise ValueError("count retention requires positive retained_minima")
            if self.energy_window_kcal_mol is not None:
                raise ValueError("count retention cannot also set an energy window")
        elif self.mode == "energy-window":
            if (
                self.energy_window_kcal_mol is None
                or not math.isfinite(float(self.energy_window_kcal_mol))
                or float(self.energy_window_kcal_mol) < 0.0
            ):
                raise ValueError(
                    "energy-window retention requires a non-negative window"
                )
            if self.retained_minima is not None:
                raise ValueError(
                    "energy-window retention cannot also set retained_minima"
                )
        else:
            raise ValueError("retention mode must be 'count' or 'energy-window'")
        if (
            not math.isfinite(float(self.rmsd_threshold_angstrom))
            or float(self.rmsd_threshold_angstrom) <= 0.0
        ):
            raise ValueError("minimum RMSD threshold must be positive")
        if self.selection not in {
            "thermodynamic",
            "pareto-experimental",
            "hybrid",
        }:
            raise ValueError(
                "retention selection must be thermodynamic, "
                "pareto-experimental, or hybrid"
            )
        feature_keys = tuple(str(key).strip() for key in self.experimental_feature_keys)
        signature_keys = tuple(
            str(key).strip() for key in self.experimental_signature_keys
        )
        if (
            any(not key for key in feature_keys + signature_keys)
            or len(set(feature_keys)) != len(feature_keys)
            or len(set(signature_keys)) != len(signature_keys)
        ):
            raise ValueError(
                "experimental retention keys must be unique and non-empty"
            )
        if self.selection != "thermodynamic" and not (
            feature_keys or signature_keys
        ):
            raise ValueError(
                "experiment-aware retention requires features or signatures"
            )
        if (
            self.maximum_experimental_minima is not None
            and int(self.maximum_experimental_minima) < 1
        ):
            raise ValueError(
                "maximum experimental minima must be positive"
            )
        object.__setattr__(self, "experimental_feature_keys", feature_keys)
        object.__setattr__(self, "experimental_signature_keys", signature_keys)

    def cypher_arguments(self) -> dict[str, object]:
        """Return arguments for CYPHER's optimized-structure reduction."""

        return {
            "rmsd_threshold_angstrom": float(self.rmsd_threshold_angstrom),
            "maximum_minima": (
                int(self.retained_minima) if self.mode == "count" else None
            ),
            "relative_energy_window": (
                float(self.energy_window_kcal_mol) / HARTREE_TO_KCAL_MOL
                if self.mode == "energy-window"
                else None
            ),
            "retention_policy": self.selection,
            "experimental_feature_keys": self.experimental_feature_keys,
            "experimental_signature_keys": self.experimental_signature_keys,
            "maximum_experimental_minima": self.maximum_experimental_minima,
        }


@dataclass(frozen=True)
class SeraphExperimentProfile:
    """SERAPH-owned request metadata passed to existing MATRIX owners."""

    boundary: Literal["vacuum", "ellipsoidal-cpcm"]
    solvent_chain_features: tuple[str, ...]
    solute_coverage_features: tuple[str, ...]
    coverage_minimum: float | None
    retention: EnsembleRetentionPolicy

    def __post_init__(self) -> None:
        if self.boundary not in {"vacuum", "ellipsoidal-cpcm"}:
            raise ValueError("boundary must be 'vacuum' or 'ellipsoidal-cpcm'")
        names = self.solvent_chain_features + self.solute_coverage_features
        if any(not str(name).strip() for name in names):
            raise ValueError("structural feature names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError("structural feature names must be unique")
        if self.coverage_minimum is not None and (
            not math.isfinite(float(self.coverage_minimum))
            or not 0.0 <= float(self.coverage_minimum) <= 1.0
        ):
            raise ValueError("coverage_minimum must lie in [0, 1]")
        if self.coverage_minimum is not None and not self.solute_coverage_features:
            raise ValueError(
                "a coverage constraint requires a registered coverage feature"
            )

    @property
    def use_cpcm(self) -> bool:
        return self.boundary == "ellipsoidal-cpcm"

    @property
    def use_confinement_wall(self) -> bool:
        """CPCM reaction field and its matching wall are one boundary choice."""

        return self.use_cpcm

    @property
    def use_dissociation_guard(self) -> bool:
        """Gas clusters use only a distant wall, never first-shell fitness."""

        return self.boundary == "vacuum"

    def handoff_manifest(self) -> dict[str, object]:
        """Describe owner-specific requests without executing their science."""

        return {
            "schema": SERAPH_EXPERIMENT_PROFILE_SCHEMA,
            "owners": {
                "sentinel": {
                    "physical_energy_objective": True,
                    "pareto_features": [
                        *self.solvent_chain_features,
                        *self.solute_coverage_features,
                    ],
                    "coverage_constraint": self.coverage_minimum,
                },
                "cypher": self.retention.cypher_arguments(),
                "link": {
                    "final_optimization": "full-cartesian",
                    "optimize_every_cypher_representative": True,
                },
                "zaff": {
                    "boundary": self.boundary,
                    "reaction_field": self.use_cpcm,
                    "matching_confinement_wall": self.use_confinement_wall,
                    "distant_dissociation_guard": self.use_dissociation_guard,
                },
            },
        }
