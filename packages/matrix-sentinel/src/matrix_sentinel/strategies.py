from __future__ import annotations

from dataclasses import dataclass
from math import erf, log, pi
from typing import Mapping, Protocol, Sequence

import numpy as np
from matrix_chem import (
    rotation_matrix_from_vector,
    rotation_vector_from_matrix,
)

from .genetic import (
    GeneticCoordinateSpec,
    apply_haar_rotation_blocks,
    latin_hypercube_population,
    maximin_population,
    mixed_sbx_child,
    oscillating_operator_probabilities,
    population_diversity,
    orientation_stratified_population,
    recommend_genetic_search,
    repair_genome,
    site_guided_population,
    slerp_rotation_vectors,
)

BOLTZMANN_HARTREE_PER_KELVIN = 3.166811563e-6


@dataclass(frozen=True)
class PointProposal:
    point_id: str
    values: tuple[float, ...]
    calculator_id: str | None = None
    stage: str = "target"


@dataclass(frozen=True)
class PointEvaluation:
    point_id: str
    energy_hartree: float
    active_variable_gradient_hartree: tuple[float, ...] | None = None
    active_variable_values: tuple[float, ...] | None = None
    physical_energy_hartree: float | None = None
    feature_energy_hartree: float = 0.0
    features: tuple[tuple[str, float, float], ...] = ()
    observables: tuple[tuple[str, float], ...] = ()
    physical_reweight_log: float = 0.0
    constraint_violation: float = 0.0


@dataclass(frozen=True)
class GeneticObjective:
    """One dimension of a Pareto GA objective."""

    name: str
    source: str = "energy"
    sense: str = "minimize"
    scale: float = 1.0
    target: float | None = None
    weight_min: float = 1.0
    weight_max: float = 1.0
    resolution: float | None = None

    def __post_init__(self) -> None:
        source = str(self.source).strip()
        sense = str(self.sense).strip().lower()
        if (
            not self.name
            or not source
            or sense not in {"minimize", "maximize", "target"}
            or not np.isfinite(self.scale)
            or self.scale <= 0.0
            or not np.isfinite(self.weight_min)
            or not np.isfinite(self.weight_max)
            or self.weight_min < 0.0
            or self.weight_max < self.weight_min
            or (sense == "target" and self.target is None)
            or (
                self.resolution is not None
                and (
                    not np.isfinite(self.resolution)
                    or self.resolution <= 0.0
                )
            )
        ):
            raise ValueError("invalid genetic Pareto objective")
        if self.target is not None and not np.isfinite(self.target):
            raise ValueError("genetic objective target must be finite")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "sense", sense)

    def value(self, evaluation: PointEvaluation) -> float:
        if self.source in {"energy", "objective-energy"}:
            value = float(evaluation.energy_hartree)
        elif self.source == "physical-energy":
            value = float(
                evaluation.energy_hartree
                if evaluation.physical_energy_hartree is None
                else evaluation.physical_energy_hartree
            )
        elif self.source == "feature-energy":
            value = float(evaluation.feature_energy_hartree)
        elif self.source.startswith("feature:"):
            key = self.source.partition(":")[2]
            values = {name: feature for name, feature, _contribution in evaluation.features}
            if key not in values:
                raise ValueError(f"genetic objective feature is unavailable: {key}")
            value = float(values[key])
        elif self.source.startswith("observable:"):
            key = self.source.partition(":")[2]
            values = dict(evaluation.observables)
            if key not in values:
                raise ValueError(f"genetic objective observable is unavailable: {key}")
            value = float(values[key])
        else:
            raise ValueError(f"unknown genetic objective source: {self.source}")
        if not np.isfinite(value):
            raise ValueError(f"genetic objective is not finite: {self.name}")
        if self.resolution is not None:
            value = float(np.rint(value / self.resolution) * self.resolution)
        return value

    def loss(self, value: float) -> float:
        if self.sense == "minimize":
            return value / self.scale
        if self.sense == "maximize":
            return -value / self.scale
        assert self.target is not None
        return abs(value - self.target) / self.scale


@dataclass(frozen=True)
class RadialConstraint:
    """Hard spherical-shell constraint on three translation variables."""

    indices: tuple[int, int, int]
    minimum: float = 0.0
    maximum: float = np.inf
    reference_indices: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        indices = tuple(int(index) for index in self.indices)
        if len(set(indices)) != 3 or any(index < 0 for index in indices):
            raise ValueError("radial constraint needs three unique non-negative indices")
        minimum = float(self.minimum)
        maximum = float(self.maximum)
        if not np.isfinite(minimum) or minimum < 0.0:
            raise ValueError("radial minimum must be finite and non-negative")
        if np.isnan(maximum) or maximum <= minimum:
            raise ValueError("radial maximum must be greater than the minimum")
        object.__setattr__(self, "indices", indices)
        if self.reference_indices is not None:
            reference_indices = tuple(int(index) for index in self.reference_indices)
            if len(set(reference_indices)) != 3 or any(index < 0 for index in reference_indices):
                raise ValueError("radial reference needs three unique non-negative indices")
            object.__setattr__(self, "reference_indices", reference_indices)
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def contains(self, values: np.ndarray) -> bool:
        array = np.asarray(values, dtype=float)
        displacement = array[list(self.indices)]
        if self.reference_indices is not None:
            displacement = displacement - array[list(self.reference_indices)]
        radius = float(np.linalg.norm(displacement))
        return self.minimum <= radius <= self.maximum


@dataclass(frozen=True)
class ClusterConstraint:
    """Connectivity and size constraints for fragment-centroid translations."""

    fragments: tuple[tuple[int, int, int], ...]
    maximum_radius: float = np.inf
    maximum_primary_distance: float = np.inf
    contact_distance: float = np.inf
    primary_fragment: int = 0

    def __post_init__(self) -> None:
        fragments = tuple(tuple(int(index) for index in group) for group in self.fragments)
        if (
            len(fragments) < 2
            or any(len(group) != 3 or len(set(group)) != 3 for group in fragments)
            or any(index < 0 for group in fragments for index in group)
        ):
            raise ValueError("cluster constraint needs at least two centroid triplets")
        limits = (
            float(self.maximum_radius),
            float(self.maximum_primary_distance),
            float(self.contact_distance),
        )
        if any(np.isnan(value) or value <= 0.0 for value in limits):
            raise ValueError("cluster constraint distances must be positive")
        primary = int(self.primary_fragment)
        if primary < 0 or primary >= len(fragments):
            raise ValueError("cluster primary_fragment is outside the fragment list")
        object.__setattr__(self, "fragments", fragments)
        object.__setattr__(self, "maximum_radius", limits[0])
        object.__setattr__(self, "maximum_primary_distance", limits[1])
        object.__setattr__(self, "contact_distance", limits[2])
        object.__setattr__(self, "primary_fragment", primary)

    def contains(self, values: np.ndarray) -> bool:
        point = np.asarray(values, dtype=float)
        centers = np.asarray([point[list(group)] for group in self.fragments])
        center = np.mean(centers, axis=0)
        if np.max(np.linalg.norm(centers - center, axis=1)) > self.maximum_radius:
            return False
        primary = centers[self.primary_fragment]
        if np.max(np.linalg.norm(centers - primary, axis=1)) > self.maximum_primary_distance:
            return False
        if np.isfinite(self.contact_distance):
            reached = {self.primary_fragment}
            pending = [self.primary_fragment]
            while pending:
                current = pending.pop()
                distances = np.linalg.norm(centers - centers[current], axis=1)
                for neighbor in np.flatnonzero(distances <= self.contact_distance):
                    index = int(neighbor)
                    if index not in reached:
                        reached.add(index)
                        pending.append(index)
            if len(reached) != len(centers):
                return False
        return True


@dataclass(frozen=True)
class ProposalBlock:
    """A independently tunable Metropolis move on selected active variables."""

    name: str
    indices: tuple[int, ...]
    kind: str = "linear"
    scale: float = 0.05
    weight: float = 1.0
    period: float | None = None
    target_acceptance: float | None = None
    target: tuple[float, ...] = ()
    coefficients: tuple[float, ...] = ()
    adaptation_group: str | None = None

    def __post_init__(self) -> None:
        aliases = {
            "distance": "linear",
            "angle": "linear",
            "translation": "linear",
            "mode": "linear",
            "normal-mode": "linear",
            "torsion": "periodic",
            "positive": "log",
            "so3": "rotation",
            "concerted-torsion": "concerted",
            "hbond-target": "targeted",
            "hydrogen-bond-target": "targeted",
            "bifurcated-target": "targeted",
            "fragment-network": "network",
            "network-rewire": "network",
            "se3": "rigid-body",
        }
        kind = aliases.get(
            str(self.kind).strip().lower().replace("_", "-"),
            str(self.kind).strip().lower().replace("_", "-"),
        )
        indices = tuple(int(index) for index in self.indices)
        if not self.name or not indices or len(set(indices)) != len(indices):
            raise ValueError("proposal block needs a name and unique variable indices")
        if any(index < 0 for index in indices):
            raise ValueError("proposal block indices must be non-negative")
        if kind not in {
            "linear",
            "periodic",
            "log",
            "rotation",
            "concerted",
            "targeted",
            "network",
            "rigid-body",
        }:
            raise ValueError(f"unknown proposal block kind: {kind}")
        if kind == "rotation" and len(indices) != 3:
            raise ValueError("a rotation proposal block needs exactly three variables")
        if kind == "rigid-body" and len(indices) != 6:
            raise ValueError("a rigid-body proposal block needs three translations and rotations")
        scale = float(self.scale)
        weight = float(self.weight)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("proposal block scale must be positive")
        if not np.isfinite(weight) or weight <= 0.0:
            raise ValueError("proposal block weight must be positive")
        period = None if self.period is None else float(self.period)
        if kind == "periodic" and (period is not None and period <= 0.0):
            raise ValueError("periodic proposal block period must be positive")
        target_values = tuple(float(value) for value in self.target)
        coefficients = tuple(float(value) for value in self.coefficients)
        adaptation_group = (
            self.name
            if self.adaptation_group is None
            else str(self.adaptation_group).strip()
        )
        if not adaptation_group:
            raise ValueError("proposal block adaptation_group must be non-empty")
        if kind == "targeted" and len(target_values) != len(indices):
            raise ValueError("a targeted proposal needs one target per variable")
        if kind != "targeted" and target_values:
            raise ValueError("proposal target is supported only by targeted moves")
        if kind == "concerted":
            if not coefficients:
                coefficients = (1.0,) * len(indices)
            if len(coefficients) != len(indices) or not all(
                np.isfinite(value) for value in coefficients
            ):
                raise ValueError("concerted coefficients must match the variables")
        elif coefficients:
            raise ValueError("proposal coefficients require a concerted move")
        target = (
            (0.44 if len(indices) == 1 else 0.234)
            if self.target_acceptance is None
            else float(self.target_acceptance)
        )
        if not 0.0 < target < 1.0:
            raise ValueError("proposal block target_acceptance must be in (0, 1)")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "target_acceptance", target)
        object.__setattr__(self, "target", target_values)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "adaptation_group", adaptation_group)


class SamplingStrategy(Protocol):
    """Stateful SENTINEL policy that owns selection of the next PES points."""

    @property
    def complete(self) -> bool: ...

    @property
    def requested_properties(self) -> tuple[str, ...]: ...

    def update(self, evaluations: Sequence[PointEvaluation]) -> None: ...

    def propose(self) -> tuple[PointProposal, ...]: ...

    def state_dict(self) -> dict[str, object]: ...


class SequentialScanStrategy:
    def __init__(self, points: Sequence[Sequence[float]], *, batch_size: int = 1) -> None:
        self.points = tuple(tuple(float(value) for value in point) for point in points)
        if not self.points:
            raise ValueError("sequential scan needs at least one point")
        width = len(self.points[0])
        if width == 0 or any(len(point) != width for point in self.points):
            raise ValueError("sequential scan points must have one common non-zero dimension")
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.cursor = 0

    @property
    def complete(self) -> bool:
        return self.cursor >= len(self.points)

    @property
    def requested_properties(self) -> tuple[str, ...]:
        return ("energy",)

    def update(self, evaluations: Sequence[PointEvaluation]) -> None:
        del evaluations

    def propose(self) -> tuple[PointProposal, ...]:
        if self.complete:
            return ()
        stop = min(len(self.points), self.cursor + self.batch_size)
        proposals = tuple(
            PointProposal(f"sequential-{index:06d}", self.points[index])
            for index in range(self.cursor, stop)
        )
        self.cursor = stop
        return proposals

    def state_dict(self) -> dict[str, object]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.cursor = int(state.get("cursor", 0))
        if not 0 <= self.cursor <= len(self.points):
            raise ValueError("invalid sequential scan cursor")


class GeneticStrategy:
    """Restartable real-valued GA over LINK's frozen active-variable contract.

    The complete population is proposed as one batch, so LINK can evaluate all
    individuals concurrently. Periodic variables are crossed over along the
    shortest arc and wrapped; bounded non-periodic variables are reflected.
    """

    def __init__(
        self,
        bounds: Sequence[Sequence[float]],
        *,
        population_size: int = 16,
        offspring_size: int | None = None,
        generations: int = 20,
        elite_fraction: float = 0.25,
        mutation_scale: float = 0.08,
        mutation_probability: float | None = None,
        crossover_rate: float = 0.8,
        crossover_operator: str = "blend",
        sbx_eta: float = 15.0,
        initialization: str = "uniform",
        initial_pool_factor: int = 20,
        islands: int = 1,
        migration_interval: int = 0,
        migration_size: int = 1,
        migration_selection: str = "pareto",
        mutation_weight_amplitude: float = 0.0,
        crossover_weight_amplitude: float = 0.0,
        operator_oscillations: int = 2,
        early_stop_patience: int = 0,
        early_stop_min_delta: float = 1.0e-8,
        early_stop_diversity: float = 0.0,
        early_stop_min_generations: int = 0,
        tournament_size: int = 3,
        periodic_indices: Sequence[int] = (),
        periodic_periods: Sequence[float] | None = None,
        rotation_blocks: Sequence[Sequence[int]] = (),
        rigid_pose_blocks: Sequence[Sequence[int]] = (),
        block_reset_probability: float = 0.0,
        collective_pose_probability: float = 0.0,
        collective_translation_scale: float = 0.05,
        collective_rotation_scale: float = 0.20,
        collective_pose_center: Sequence[float] = (0.0, 0.0, 0.0),
        coordinate_mode: str = "auto",
        objectives: Sequence[GeneticObjective] = (),
        initial_population: Sequence[Sequence[float]] | None = None,
        seed: int = 61453,
    ) -> None:
        self.bounds = _validated_bounds(bounds)
        self.population_size = int(population_size)
        self.elite_fraction = float(elite_fraction)
        self.offspring_size = (
            max(
                1,
                self.population_size
                - max(1, round(self.population_size * self.elite_fraction)),
            )
            if offspring_size is None
            else int(offspring_size)
        )
        self.generations = int(generations)
        self.mutation_scale = float(mutation_scale)
        self.mutation_probability = (
            min(1.0, 1.0 / len(self.bounds))
            if mutation_probability is None
            else float(mutation_probability)
        )
        self.crossover_rate = float(crossover_rate)
        self.crossover_operator = str(crossover_operator).strip().lower().replace("_", "-")
        self.sbx_eta = float(sbx_eta)
        self.initialization = str(initialization).strip().lower().replace("_", "-")
        self.initial_pool_factor = int(initial_pool_factor)
        self.islands = int(islands)
        self.migration_interval = int(migration_interval)
        self.migration_size = int(migration_size)
        self.migration_selection = str(migration_selection).strip().lower()
        self.mutation_weight_amplitude = float(mutation_weight_amplitude)
        self.crossover_weight_amplitude = float(crossover_weight_amplitude)
        self.operator_oscillations = int(operator_oscillations)
        self.early_stop_patience = int(early_stop_patience)
        self.early_stop_min_delta = float(early_stop_min_delta)
        self.early_stop_diversity = float(early_stop_diversity)
        self.early_stop_min_generations = int(early_stop_min_generations)
        self.tournament_size = int(tournament_size)
        self.objectives = tuple(objectives) or (
            GeneticObjective("energy", source="energy"),
        )
        if len({objective.name for objective in self.objectives}) != len(
            self.objectives
        ):
            raise ValueError("genetic Pareto objective names must be unique")
        self.periodic_indices = tuple(int(index) for index in periodic_indices)
        if len(set(self.periodic_indices)) != len(self.periodic_indices) or any(
            index < 0 or index >= len(self.bounds) for index in self.periodic_indices
        ):
            raise ValueError("genetic periodic indices must be unique and inside the bounds")
        if periodic_periods is None:
            self.periodic_periods = tuple(
                float(self.bounds[index, 1] - self.bounds[index, 0])
                for index in self.periodic_indices
            )
        else:
            self.periodic_periods = tuple(float(value) for value in periodic_periods)
        if len(self.periodic_periods) != len(self.periodic_indices) or any(
            not np.isfinite(period) or period <= 0.0 for period in self.periodic_periods
        ):
            raise ValueError("genetic periodic periods must be positive and match the indices")
        for index, period in zip(
            self.periodic_indices, self.periodic_periods, strict=True
        ):
            width = float(self.bounds[index, 1] - self.bounds[index, 0])
            if not np.isclose(width, period, rtol=1.0e-10, atol=1.0e-12):
                raise ValueError("a genetic periodic bound must span exactly one period")
        self.rotation_blocks = tuple(
            tuple(int(index) for index in block) for block in rotation_blocks
        )
        self.rigid_pose_blocks = tuple(
            tuple(int(index) for index in block) for block in rigid_pose_blocks
        )
        self.block_reset_probability = float(block_reset_probability)
        self.collective_pose_probability = float(collective_pose_probability)
        self.collective_translation_scale = float(collective_translation_scale)
        self.collective_rotation_scale = float(collective_rotation_scale)
        self.collective_pose_center = np.asarray(
            collective_pose_center, dtype=float
        ).reshape(-1)
        self.coordinate_mode = _normalize_coordinate_mode(coordinate_mode)
        rotation_indices = [
            index for block in self.rotation_blocks for index in block
        ]
        if (
            any(len(block) != 3 or len(set(block)) != 3 for block in self.rotation_blocks)
            or len(set(rotation_indices)) != len(rotation_indices)
            or any(index < 0 or index >= len(self.bounds) for index in rotation_indices)
            or set(rotation_indices).intersection(self.periodic_indices)
        ):
            raise ValueError("genetic SO(3) blocks must be disjoint non-periodic triplets")
        pose_indices = [index for block in self.rigid_pose_blocks for index in block]
        if (
            any(len(block) != 6 or len(set(block)) != 6 for block in self.rigid_pose_blocks)
            or len(set(pose_indices)) != len(pose_indices)
            or any(index < 0 or index >= len(self.bounds) for index in pose_indices)
            or any(
                tuple(block[3:]) not in self.rotation_blocks
                for block in self.rigid_pose_blocks
            )
            or self.collective_pose_center.shape != (3,)
            or np.any(~np.isfinite(self.collective_pose_center))
        ):
            raise ValueError(
                "genetic rigid-pose blocks need disjoint translation/SO(3) sextets"
            )
        if self.population_size < 2 or self.offspring_size < 1 or self.generations < 1:
            raise ValueError("genetic strategy needs at least two individuals and one generation")
        if not 0.0 < self.elite_fraction <= 1.0:
            raise ValueError("elite_fraction must be in (0, 1]")
        if (
            self.mutation_scale < 0.0
            or not 0.0 <= self.mutation_probability <= 1.0
            or not 0.0 <= self.crossover_rate <= 1.0
            or self.tournament_size < 2
            or not 0.0 <= self.block_reset_probability <= 1.0
            or not 0.0 <= self.collective_pose_probability <= 1.0
            or self.collective_translation_scale < 0.0
            or self.collective_rotation_scale < 0.0
        ):
            raise ValueError("invalid genetic mutation or crossover setting")
        if self.crossover_operator not in {"blend", "mixed-sbx", "uniform-gene"}:
            raise ValueError("genetic crossover_operator must be blend, mixed-sbx, or uniform-gene")
        if not np.isfinite(self.sbx_eta) or self.sbx_eta <= 0.0:
            raise ValueError("genetic sbx_eta must be positive")
        if self.initialization not in {
            "uniform",
            "latin-hypercube",
            "low-discrepancy",
            "torsion-grid",
            "maximin",
            "site-guided",
            "docking",
            "orientation-stratified",
        }:
            raise ValueError("unsupported genetic initialization")
        if self.initial_pool_factor < 1:
            raise ValueError("genetic initial_pool_factor must be positive")
        if self.islands < 1:
            raise ValueError("genetic islands must be positive")
        if self.islands > 1 and self.migration_interval < 1:
            raise ValueError("multiple genetic islands require a migration_interval")
        if (
            self.migration_size < 1
            or self.migration_size >= self.population_size
            or self.migration_selection not in {"pareto", "random"}
        ):
            raise ValueError("invalid genetic migration settings")
        if (
            self.mutation_weight_amplitude < 0.0
            or self.crossover_weight_amplitude < 0.0
            or self.operator_oscillations < 0
        ):
            raise ValueError("invalid genetic operator schedule")
        if (
            self.early_stop_patience < 0
            or self.early_stop_min_delta < 0.0
            or self.early_stop_diversity < 0.0
            or self.early_stop_min_generations < 0
        ):
            raise ValueError("invalid genetic early-stopping settings")
        self.rng = np.random.default_rng(int(seed))
        self.generation = 0
        self.population: np.ndarray | None = None
        if initial_population is not None:
            population = np.asarray(initial_population, dtype=float)
            expected = self.population_size * self.islands
            if self.islands > 1 and population.shape == (self.population_size, len(self.bounds)):
                population = np.tile(population, (self.islands, 1))
            if population.shape != (expected, len(self.bounds)):
                raise ValueError(
                    "initial genetic population must have shape "
                    "(population_size * islands, variables)"
                )
            if (
                np.any(~np.isfinite(population))
                or np.any(population < self.bounds[:, 0])
                or np.any(population > self.bounds[:, 1])
            ):
                raise ValueError("initial genetic population violates its bounds")
            self.population = population
        self.awaiting: tuple[str, ...] = ()
        self._complete = False
        self.best_energy_hartree = float("inf")
        self.best_values: tuple[float, ...] | None = None
        self.generation_best_energy_hartree: list[float] = []
        self.generation_mean_energy_hartree: list[float] = []
        self.generation_diversity: list[float] = []
        self.generation_pareto_size: list[int] = []
        self.pareto_objective_names = tuple(
            objective.name for objective in self.objectives
        )
        self.pareto_values = np.empty((0, len(self.objectives)))
        self.pareto_population = np.empty((0, len(self.bounds)))
        self._selection_loss = np.empty((0, len(self.objectives)))
        self._selection_rank = np.empty(0, dtype=int)
        self._stagnant_generations = 0
        self.stop_reason = ""
        self.migration_events: list[dict[str, int]] = []
        self.block_reset_events = 0
        self.collective_pose_events = 0
        self.archive_population = np.empty((0, len(self.bounds)))
        self.archive_values = np.empty((0, len(self.objectives)))
        self._parent_population = np.empty((0, len(self.bounds)))
        self._parent_values = np.empty((0, len(self.objectives)))
        self._parent_loss = np.empty((0, len(self.objectives)))
        self._parent_energies = np.empty(0)

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def requested_properties(self) -> tuple[str, ...]:
        return ("energy",)

    def update(self, evaluations: Sequence[PointEvaluation]) -> None:
        if not self.awaiting:
            return
        by_id = {item.point_id: item for item in evaluations}
        if any(point_id not in by_id for point_id in self.awaiting):
            return
        ordered = tuple(by_id[point_id] for point_id in self.awaiting)
        energies = {item.point_id: float(item.energy_hartree) for item in ordered}
        energy_vector = np.asarray([energies[point_id] for point_id in self.awaiting])
        if np.any(~np.isfinite(energy_vector)):
            raise ValueError("genetic objective energies must be finite")
        objective_values = np.asarray(
            [
                [objective.value(evaluation) for objective in self.objectives]
                for evaluation in ordered
            ],
            dtype=float,
        )
        batch_loss = np.asarray(
            [
                [
                    objective.loss(objective_values[row, column])
                    for column, objective in enumerate(self.objectives)
                ]
                for row in range(len(ordered))
            ],
            dtype=float,
        )
        constraint_violation = np.asarray(
            [float(item.constraint_violation) for item in ordered],
            dtype=float,
        )
        if np.any(~np.isfinite(constraint_violation)) or np.any(
            constraint_violation < 0.0
        ):
            raise ValueError("genetic constraint violations must be finite and nonnegative")
        infeasible = constraint_violation > 0.0
        if np.any(infeasible):
            # Deb-style constraint dominance: every feasible individual
            # dominates every infeasible one, and smaller violation dominates
            # among infeasible individuals. The common scalar in every
            # objective prevents an energy/feature tradeoff from masking a
            # breached physical boundary.
            batch_loss[infeasible] = (
                1.0e12 + constraint_violation[infeasible, None]
            )
        assert self.population is not None
        self._extend_archive(
            self.population[~infeasible],
            objective_values[~infeasible],
        )
        selected_population = []
        selected_values = []
        selected_loss = []
        selected_energies = []
        batch_per_island = len(self.population) // self.islands
        for island in range(self.islands):
            batch_slice = slice(island * batch_per_island, (island + 1) * batch_per_island)
            if len(self._parent_population):
                parent_slice = slice(
                    island * self.population_size, (island + 1) * self.population_size
                )
                candidates = np.vstack(
                    (self._parent_population[parent_slice], self.population[batch_slice])
                )
                values = np.vstack((self._parent_values[parent_slice], objective_values[batch_slice]))
                losses = np.vstack((self._parent_loss[parent_slice], batch_loss[batch_slice]))
                energies = np.concatenate(
                    (self._parent_energies[parent_slice], energy_vector[batch_slice])
                )
            else:
                candidates = self.population[batch_slice]
                values = objective_values[batch_slice]
                losses = batch_loss[batch_slice]
                energies = energy_vector[batch_slice]
            rank, crowding = _pareto_rank_and_crowding(losses)
            order = np.lexsort((-crowding, rank))[: self.population_size]
            selected_population.append(candidates[order])
            selected_values.append(values[order])
            selected_loss.append(losses[order])
            selected_energies.append(energies[order])
        self._parent_population = np.vstack(selected_population)
        self._parent_values = np.vstack(selected_values)
        self._parent_loss = np.vstack(selected_loss)
        self._parent_energies = np.concatenate(selected_energies)
        global_rank, crowding = _pareto_rank_and_crowding(self._parent_loss)
        front = np.flatnonzero(global_rank == 0)
        self.pareto_values = self._parent_values[front].copy()
        self.pareto_population = self._parent_population[front].copy()
        self.generation_pareto_size.append(len(front))
        global_order = np.lexsort((-crowding, global_rank))
        self._selection_loss = self._parent_loss[global_order]
        self._selection_rank = global_rank[global_order]
        feasible_parent = np.max(self._parent_loss, axis=1) < 1.0e12
        eligible_energy = np.where(
            feasible_parent,
            self._parent_energies,
            np.inf,
        )
        best_index = int(np.argmin(eligible_energy))
        generation_best = float(eligible_energy[best_index])
        self.generation_best_energy_hartree.append(generation_best)
        self.generation_mean_energy_hartree.append(
            float(
                np.mean(self._parent_energies[feasible_parent])
                if np.any(feasible_parent)
                else np.inf
            )
        )
        diversity = self._population_diversity(self._parent_population)
        self.generation_diversity.append(diversity)
        previous_best = self.best_energy_hartree
        if np.isfinite(generation_best) and generation_best < self.best_energy_hartree:
            self.best_energy_hartree = generation_best
            self.best_values = tuple(
                float(value) for value in self._parent_population[best_index]
            )
        improvement = previous_best - self.best_energy_hartree
        if np.isfinite(previous_best) and improvement <= self.early_stop_min_delta:
            self._stagnant_generations += 1
        else:
            self._stagnant_generations = 0
        self.awaiting = ()
        early_stop = (
            self.early_stop_patience > 0
            and self.generation + 1 >= self.early_stop_min_generations
            and self._stagnant_generations >= self.early_stop_patience
            and diversity <= self.early_stop_diversity
        )
        if self.generation + 1 >= self.generations or early_stop:
            if early_stop:
                self.stop_reason = (
                    f"stagnation={self._stagnant_generations}; diversity={diversity:.8g}"
                )
            self._complete = True
            self.population = self._parent_population.copy()
            return
        self._migrate()
        self.population = self._next_population(self._parent_population)
        self.generation += 1

    def propose(self) -> tuple[PointProposal, ...]:
        if self.complete or self.awaiting:
            return ()
        if self.population is None:
            count = self.population_size * self.islands
            low, high = self.bounds[:, 0], self.bounds[:, 1]
            if self.initialization == "latin-hypercube":
                self.population = latin_hypercube_population(count, self.bounds, self.rng)
            elif self.initialization == "maximin":
                self.population = maximin_population(
                    count,
                    self.bounds,
                    self.rng,
                    periodic_indices=self.periodic_indices,
                    rotation_blocks=self.rotation_blocks,
                    pool_factor=self.initial_pool_factor,
                )
            else:
                self.population = self.rng.uniform(low, high, size=(count, len(low)))
            if self.initialization != "maximin":
                self.population = apply_haar_rotation_blocks(
                    self.population,
                    self.bounds,
                    self.rotation_blocks,
                    self.rng,
                )
        self.awaiting = tuple(
            f"genetic-g{self.generation:04d}-i{index // max(1, len(self.population) // self.islands):03d}"
            f"-n{index % max(1, len(self.population) // self.islands):04d}"
            for index in range(len(self.population))
        )
        return tuple(
            PointProposal(point_id, tuple(float(value) for value in vector))
            for point_id, vector in zip(self.awaiting, self.population, strict=True)
        )

    def _next_population(self, ranked: np.ndarray) -> np.ndarray:
        children = []
        span = self.bounds[:, 1] - self.bounds[:, 0]
        mutation_operator, crossover_operator = oscillating_operator_probabilities(
            self.generation,
            self.generations,
            mutation_weight=max(0.0, 1.0 - self.crossover_rate),
            crossover_weight=self.crossover_rate,
            mutation_amplitude=self.mutation_weight_amplitude,
            crossover_amplitude=self.crossover_weight_amplitude,
            oscillations=self.operator_oscillations,
        )
        for island in range(self.islands):
            island_slice = slice(
                island * self.population_size, (island + 1) * self.population_size
            )
            parents = ranked[island_slice]
            losses = self._parent_loss[island_slice]
            ranks, _crowding = _pareto_rank_and_crowding(losses)
            island_children = []
            while len(island_children) < self.offspring_size:
                parent_a = parents[self._tournament_rank(ranks, losses)]
                parent_b = parents[self._tournament_rank(ranks, losses)]
                if self.rng.random() < crossover_operator:
                    if self.crossover_operator == "mixed-sbx":
                        child = mixed_sbx_child(
                            parent_a,
                            parent_b,
                            self.bounds,
                            self.rng,
                            periodic_periods=dict(
                                zip(
                                    self.periodic_indices,
                                    self.periodic_periods,
                                    strict=True,
                                )
                            ),
                            rotation_blocks=self.rotation_blocks,
                            eta=self.sbx_eta,
                        )
                    elif self.crossover_operator == "uniform-gene":
                        child = np.where(self.rng.random(len(span)) < 0.5, parent_a, parent_b)
                        for block in self.rotation_blocks:
                            child[list(block)] = (
                                parent_a[list(block)]
                                if self.rng.random() < 0.5
                                else parent_b[list(block)]
                            )
                    else:
                        weight = self.rng.random(len(span))
                        child = weight * parent_a + (1.0 - weight) * parent_b
                        for index, period in zip(
                            self.periodic_indices, self.periodic_periods, strict=True
                        ):
                            delta = (parent_b[index] - parent_a[index] + 0.5 * period) % period
                            delta -= 0.5 * period
                            child[index] = parent_a[index] + (1.0 - weight[index]) * delta
                        for block in self.rotation_blocks:
                            child[list(block)] = slerp_rotation_vectors(
                                parent_a[list(block)],
                                parent_b[list(block)],
                                float(self.rng.random()),
                            )
                else:
                    child = parent_a.copy()
                if self.rng.random() < mutation_operator:
                    mutate = self.rng.random(len(span)) < self.mutation_probability
                    for block in self.rotation_blocks:
                        if np.any(mutate[list(block)]):
                            mutate[list(block)] = False
                            sigma = self.mutation_scale * float(
                                np.mean(span[list(block)])
                            )
                            increment = self.rng.normal(0.0, sigma, 3)
                            rotation = (
                                rotation_matrix_from_vector(increment)
                                @ rotation_matrix_from_vector(child[list(block)])
                            )
                            child[list(block)] = rotation_vector_from_matrix(rotation)
                    child += mutate * self.rng.normal(
                        0.0, self.mutation_scale, len(span)
                    ) * span
                if (
                    self.rigid_pose_blocks
                    and self.rng.random() < self.block_reset_probability
                ):
                    block = self.rigid_pose_blocks[
                        int(self.rng.integers(0, len(self.rigid_pose_blocks)))
                    ]
                    translation = list(block[:3])
                    child[translation] = self.rng.uniform(
                        self.bounds[translation, 0],
                        self.bounds[translation, 1],
                    )
                    rotation = list(block[3:])
                    child[rotation] = apply_haar_rotation_blocks(
                        child[None, :],
                        self.bounds,
                        (block[3:],),
                        self.rng,
                    )[0, rotation]
                    self.block_reset_events += 1
                if (
                    self.rigid_pose_blocks
                    and self.rng.random() < self.collective_pose_probability
                ):
                    translation_span = np.asarray(
                        [
                            self.bounds[list(block[:3]), 1]
                            - self.bounds[list(block[:3]), 0]
                            for block in self.rigid_pose_blocks
                        ]
                    )
                    displacement = self.rng.normal(
                        0.0,
                        self.collective_translation_scale
                        * np.mean(translation_span, axis=0),
                        3,
                    )
                    increment = self.rng.normal(
                        0.0, self.collective_rotation_scale, 3
                    )
                    collective_rotation = rotation_matrix_from_vector(increment)
                    for block in self.rigid_pose_blocks:
                        translation = list(block[:3])
                        child[translation] = (
                            self.collective_pose_center
                            + collective_rotation
                            @ (child[translation] - self.collective_pose_center)
                            + displacement
                        )
                        rotation = list(block[3:])
                        child[rotation] = rotation_vector_from_matrix(
                            collective_rotation
                            @ rotation_matrix_from_vector(child[rotation])
                        )
                    self.collective_pose_events += 1
                island_children.append(self._repair(child))
            children.extend(island_children)
        return np.asarray(children, dtype=float)

    def _tournament_rank(
        self,
        ranks: np.ndarray | None = None,
        losses: np.ndarray | None = None,
    ) -> int:
        draws = self.rng.integers(
            0,
            self.population_size,
            size=min(self.population_size, self.tournament_size),
        )
        active_loss = self._selection_loss if losses is None else losses
        active_rank = self._selection_rank if ranks is None else ranks
        if len(self.objectives) == 1 or len(active_loss) == 0:
            return int(draws[np.argmin(active_loss[draws, 0])])
        selected_loss = active_loss[draws]
        lower = np.min(active_loss, axis=0)
        span = np.ptp(active_loss, axis=0)
        normalized = (selected_loss - lower) / np.where(span > 1.0e-15, span, 1.0)
        weights = np.asarray(
            [
                self.rng.uniform(objective.weight_min, objective.weight_max)
                if objective.weight_max > objective.weight_min
                else objective.weight_min
                for objective in self.objectives
            ]
        )
        if np.sum(weights) <= 0.0:
            weights.fill(1.0)
        weights /= np.sum(weights)
        scalar = normalized @ weights
        order = np.lexsort((scalar, active_rank[draws]))
        return int(draws[order[0]])

    def _repair(self, values: np.ndarray) -> np.ndarray:
        return repair_genome(
            values,
            self.bounds,
            dict(zip(self.periodic_indices, self.periodic_periods, strict=True)),
        )

    def _population_diversity(self, population: np.ndarray) -> float:
        return population_diversity(
            population,
            self.bounds,
            self.periodic_indices,
            self.rotation_blocks,
        )

    def _extend_archive(self, population: np.ndarray, values: np.ndarray) -> None:
        if not len(population):
            return
        combined_population = np.vstack((self.archive_population, population))
        combined_values = np.vstack((self.archive_values, values))
        scaled = (combined_population - self.bounds[:, 0]) / (
            self.bounds[:, 1] - self.bounds[:, 0]
        )
        keys = np.round(scaled, decimals=12)
        _unique, indices = np.unique(keys, axis=0, return_index=True)
        order = np.sort(indices)
        self.archive_population = combined_population[order]
        self.archive_values = combined_values[order]

    def _migrate(self) -> None:
        if (
            self.islands < 2
            or self.migration_interval < 1
            or (self.generation + 1) % self.migration_interval
        ):
            return
        sources = self._parent_population.copy()
        source_values = self._parent_values.copy()
        source_losses = self._parent_loss.copy()
        source_energies = self._parent_energies.copy()
        for source in range(self.islands):
            destination = (source + 1) % self.islands
            source_slice = slice(
                source * self.population_size, (source + 1) * self.population_size
            )
            destination_start = destination * self.population_size
            destination_stop = (destination + 1) * self.population_size
            rank, crowding = _pareto_rank_and_crowding(source_losses[source_slice])
            if self.migration_selection == "random":
                chosen = self.rng.choice(
                    self.population_size, size=self.migration_size, replace=False
                )
            else:
                chosen = np.lexsort((-crowding, rank))[: self.migration_size]
            destination_loss = self._parent_loss[
                destination_start:destination_stop
            ]
            destination_rank, destination_crowding = _pareto_rank_and_crowding(
                destination_loss
            )
            replaced = np.lexsort(
                (destination_crowding, -destination_rank)
            )[: self.migration_size]
            for source_local, destination_local in zip(chosen, replaced, strict=True):
                source_index = source * self.population_size + int(source_local)
                destination_index = destination_start + int(destination_local)
                self._parent_population[destination_index] = sources[source_index]
                self._parent_values[destination_index] = source_values[source_index]
                self._parent_loss[destination_index] = source_losses[source_index]
                self._parent_energies[destination_index] = source_energies[source_index]
                self.migration_events.append(
                    {
                        "generation": self.generation + 1,
                        "source_island": source,
                        "destination_island": destination,
                    }
                )

    def state_dict(self) -> dict[str, object]:
        return {
            "coordinate_mode": self.coordinate_mode,
            "generation": self.generation,
            "population": None if self.population is None else self.population.tolist(),
            "awaiting": list(self.awaiting),
            "complete": self._complete,
            "rng": self.rng.bit_generator.state,
            "best_energy_hartree": (
                self.best_energy_hartree
                if np.isfinite(self.best_energy_hartree)
                else None
            ),
            "best_values": None if self.best_values is None else list(self.best_values),
            "generation_best_energy_hartree": self.generation_best_energy_hartree,
            "generation_mean_energy_hartree": self.generation_mean_energy_hartree,
            "generation_diversity": self.generation_diversity,
            "generation_pareto_size": self.generation_pareto_size,
            "pareto_values": self.pareto_values.tolist(),
            "pareto_population": self.pareto_population.tolist(),
            "selection_loss": self._selection_loss.tolist(),
            "selection_rank": self._selection_rank.tolist(),
            "parent_population": self._parent_population.tolist(),
            "parent_values": self._parent_values.tolist(),
            "parent_loss": self._parent_loss.tolist(),
            "parent_energies": self._parent_energies.tolist(),
            "archive_population": self.archive_population.tolist(),
            "archive_values": self.archive_values.tolist(),
            "stagnant_generations": self._stagnant_generations,
            "stop_reason": self.stop_reason,
            "migration_events": self.migration_events,
            "block_reset_events": self.block_reset_events,
            "collective_pose_events": self.collective_pose_events,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.generation = int(state.get("generation", 0))
        raw_population = state.get("population")
        self.population = (
            None if raw_population is None else np.asarray(raw_population, dtype=float)
        )
        self.awaiting = tuple(str(item) for item in state.get("awaiting", []))
        self._complete = bool(state.get("complete", False))
        saved_best = state.get("best_energy_hartree")
        self.best_energy_hartree = (
            np.inf if saved_best is None else float(saved_best)
        )
        raw_best = state.get("best_values")
        self.best_values = (
            None if raw_best is None else tuple(float(value) for value in raw_best)
        )
        self.generation_best_energy_hartree = [
            float(value) for value in state.get("generation_best_energy_hartree", [])
        ]
        self.generation_mean_energy_hartree = [
            float(value) for value in state.get("generation_mean_energy_hartree", [])
        ]
        self.generation_diversity = [
            float(value) for value in state.get("generation_diversity", [])
        ]
        self.generation_pareto_size = [
            int(value) for value in state.get("generation_pareto_size", [])
        ]
        self.pareto_values = np.asarray(
            state.get("pareto_values", []), dtype=float
        ).reshape(-1, len(self.objectives))
        self.pareto_population = np.asarray(
            state.get("pareto_population", []), dtype=float
        ).reshape(-1, len(self.bounds))
        self._selection_loss = np.asarray(
            state.get("selection_loss", []), dtype=float
        ).reshape(-1, len(self.objectives))
        self._selection_rank = np.asarray(
            state.get("selection_rank", []), dtype=int
        ).reshape(-1)
        self._parent_population = np.asarray(
            state.get("parent_population", []), dtype=float
        ).reshape(-1, len(self.bounds))
        self._parent_values = np.asarray(
            state.get("parent_values", []), dtype=float
        ).reshape(-1, len(self.objectives))
        self._parent_loss = np.asarray(
            state.get("parent_loss", []), dtype=float
        ).reshape(-1, len(self.objectives))
        self._parent_energies = np.asarray(
            state.get("parent_energies", []), dtype=float
        ).reshape(-1)
        self.archive_population = np.asarray(
            state.get("archive_population", []), dtype=float
        ).reshape(-1, len(self.bounds))
        self.archive_values = np.asarray(
            state.get("archive_values", []), dtype=float
        ).reshape(-1, len(self.objectives))
        self._stagnant_generations = int(state.get("stagnant_generations", 0))
        self.stop_reason = str(state.get("stop_reason", ""))
        self.migration_events = [
            {str(key): int(value) for key, value in item.items()}
            for item in state.get("migration_events", [])
            if isinstance(item, dict)
        ]
        self.block_reset_events = int(state.get("block_reset_events", 0))
        self.collective_pose_events = int(
            state.get("collective_pose_events", 0)
        )
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]  # type: ignore[assignment]


class WangLandauStrategy:
    """Parallel restartable Wang--Landau exploration on an energy grid.

    Each walker owns an independent bias and histogram, avoiding asynchronous
    races in ``ln g(E)``. Proposals from all walkers form one LINK batch. The
    microcanonical mode estimates ``ln g(E)`` directly; canonical mode flattens
    the Boltzmann-weighted energy distribution and removes that weight when
    exposing the density of states.
    """

    def __init__(
        self,
        reference: Sequence[float],
        bounds: Sequence[Sequence[float]],
        *,
        energy_min_hartree: float,
        energy_max_hartree: float,
        energy_bins: int,
        steps: int = 10000,
        walkers: int = 1,
        ensemble: str = "microcanonical",
        temperature_kelvin: float | None = None,
        proposal_scale: float = 0.05,
        log_modification_factor: float = 1.0,
        final_log_modification_factor: float = 1.0e-6,
        modification_schedule: str = "one-over-t",
        flatness_fraction: float = 0.8,
        flatness_check_interval: int = 100,
        minimum_visits_per_bin: int = 5,
        periodic_indices: Sequence[int] = (),
        periodic_periods: Sequence[float] | None = None,
        seed: int = 61453,
    ) -> None:
        self.reference = np.asarray(reference, dtype=float)
        self.bounds = _validated_bounds(bounds)
        if self.reference.shape != (len(self.bounds),):
            raise ValueError("Wang-Landau reference and bounds dimensions differ")
        if np.any(self.reference < self.bounds[:, 0]) or np.any(
            self.reference > self.bounds[:, 1]
        ):
            raise ValueError("Wang-Landau reference must lie inside every bound")
        self.energy_min_hartree = float(energy_min_hartree)
        self.energy_max_hartree = float(energy_max_hartree)
        self.energy_bins = int(energy_bins)
        self.steps = int(steps)
        self.walkers = int(walkers)
        self.ensemble = str(ensemble).strip().lower().replace("_", "-")
        if self.ensemble in {"dos", "density-of-states", "multicanonical"}:
            self.ensemble = "microcanonical"
        self.temperature_kelvin = (
            None if temperature_kelvin is None else float(temperature_kelvin)
        )
        self.proposal_scale = float(proposal_scale)
        self.initial_log_modification_factor = float(log_modification_factor)
        self.final_log_modification_factor = float(final_log_modification_factor)
        self.modification_schedule = (
            str(modification_schedule).strip().lower().replace("_", "-")
        )
        self.flatness_fraction = float(flatness_fraction)
        self.flatness_check_interval = int(flatness_check_interval)
        self.minimum_visits_per_bin = int(minimum_visits_per_bin)
        self.periodic_indices = tuple(int(index) for index in periodic_indices)
        if len(set(self.periodic_indices)) != len(self.periodic_indices) or any(
            index < 0 or index >= len(self.bounds) for index in self.periodic_indices
        ):
            raise ValueError("Wang-Landau periodic indices are invalid")
        if periodic_periods is None:
            self.periodic_periods = tuple(
                float(self.bounds[index, 1] - self.bounds[index, 0])
                for index in self.periodic_indices
            )
        else:
            self.periodic_periods = tuple(float(value) for value in periodic_periods)
        if len(self.periodic_periods) != len(self.periodic_indices) or any(
            period <= 0.0 or not np.isfinite(period)
            for period in self.periodic_periods
        ):
            raise ValueError("Wang-Landau periodic periods are invalid")
        for index, period in zip(
            self.periodic_indices, self.periodic_periods, strict=True
        ):
            if not np.isclose(
                self.bounds[index, 1] - self.bounds[index, 0],
                period,
                rtol=1.0e-10,
                atol=1.0e-12,
            ):
                raise ValueError("a Wang-Landau periodic bound must span one period")
        if (
            not np.isfinite(self.energy_min_hartree)
            or not np.isfinite(self.energy_max_hartree)
            or self.energy_max_hartree <= self.energy_min_hartree
            or self.energy_bins < 2
            or self.steps < 1
            or self.walkers < 1
            or self.proposal_scale <= 0.0
            or not 0.0 < self.flatness_fraction <= 1.0
            or self.flatness_check_interval < 1
            or self.minimum_visits_per_bin < 1
            or not 0.0
            < self.final_log_modification_factor
            <= self.initial_log_modification_factor
            or self.modification_schedule not in {"halving", "one-over-t"}
        ):
            raise ValueError("invalid Wang-Landau grid or convergence controls")
        if self.ensemble not in {"microcanonical", "canonical"}:
            raise ValueError("Wang-Landau ensemble must be microcanonical or canonical")
        if self.ensemble == "canonical" and (
            self.temperature_kelvin is None or self.temperature_kelvin <= 0.0
        ):
            raise ValueError("canonical Wang-Landau requires a positive temperature")

        self.rng = np.random.default_rng(int(seed))
        self.positions = np.repeat(self.reference[None, :], self.walkers, axis=0)
        self.current_energy_hartree = np.full(self.walkers, np.nan)
        self.candidates = self.positions.copy()
        self.bias = np.zeros((self.walkers, self.energy_bins))
        self.histogram = np.zeros((self.walkers, self.energy_bins), dtype=np.int64)
        self.total_histogram = np.zeros((self.walkers, self.energy_bins), dtype=np.int64)
        self.log_modification_factor = np.full(
            self.walkers, self.initial_log_modification_factor
        )
        self.refinement_count = np.zeros(self.walkers, dtype=np.int64)
        self.one_over_t_active = np.zeros(self.walkers, dtype=bool)
        self.accepted = np.zeros(self.walkers, dtype=np.int64)
        self.attempted = np.zeros(self.walkers, dtype=np.int64)
        self.step = 0
        self.awaiting: tuple[str, ...] = ()
        self._initializing = True
        self._complete = False

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def requested_properties(self) -> tuple[str, ...]:
        return ("energy",)

    @property
    def energy_bin_centers_hartree(self) -> np.ndarray:
        edges = np.linspace(
            self.energy_min_hartree,
            self.energy_max_hartree,
            self.energy_bins + 1,
        )
        return 0.5 * (edges[1:] + edges[:-1])

    @property
    def log_density_of_states(self) -> np.ndarray:
        estimates = self.bias.copy()
        if self.ensemble == "canonical":
            assert self.temperature_kelvin is not None
            beta = 1.0 / (
                BOLTZMANN_HARTREE_PER_KELVIN * self.temperature_kelvin
            )
            estimates += beta * self.energy_bin_centers_hartree[None, :]
        estimates -= estimates[:, :1]
        return np.mean(estimates, axis=0)

    @property
    def acceptance_rate(self) -> float:
        attempted = int(np.sum(self.attempted))
        return 0.0 if attempted == 0 else float(np.sum(self.accepted) / attempted)

    def propose(self) -> tuple[PointProposal, ...]:
        if self.complete or self.awaiting:
            return ()
        if self._initializing:
            self.candidates = self.positions.copy()
            prefix = "init"
        else:
            span = self.bounds[:, 1] - self.bounds[:, 0]
            noise = self.rng.normal(
                0.0, self.proposal_scale, size=self.positions.shape
            ) * span
            self.candidates = np.asarray(
                [self._repair(point) for point in self.positions + noise]
            )
            prefix = f"s{self.step:07d}"
        self.awaiting = tuple(
            f"wang-landau-{prefix}-w{walker:04d}"
            for walker in range(self.walkers)
        )
        return tuple(
            PointProposal(point_id, tuple(float(value) for value in point))
            for point_id, point in zip(
                self.awaiting, self.candidates, strict=True
            )
        )

    def update(self, evaluations: Sequence[PointEvaluation]) -> None:
        if not self.awaiting:
            return
        energies = {item.point_id: float(item.energy_hartree) for item in evaluations}
        if any(point_id not in energies for point_id in self.awaiting):
            return
        candidate_energy = np.asarray(
            [energies[point_id] for point_id in self.awaiting], dtype=float
        )
        if np.any(~np.isfinite(candidate_energy)):
            raise ValueError("Wang-Landau objective energies must be finite")
        if self._initializing:
            bins = np.asarray([self._energy_bin(value) for value in candidate_energy])
            if np.any(bins < 0):
                raise ValueError("initial Wang-Landau energy lies outside the grid")
            self.current_energy_hartree = candidate_energy
            for walker, energy_bin in enumerate(bins):
                self._visit(walker, int(energy_bin))
            self._initializing = False
            self.awaiting = ()
            return

        for walker, new_energy in enumerate(candidate_energy):
            old_energy = float(self.current_energy_hartree[walker])
            old_bin = self._energy_bin(old_energy)
            new_bin = self._energy_bin(float(new_energy))
            accepted = False
            if new_bin >= 0:
                log_ratio = (
                    self.bias[walker, old_bin] - self.bias[walker, new_bin]
                )
                if self.ensemble == "canonical":
                    assert self.temperature_kelvin is not None
                    log_ratio -= (new_energy - old_energy) / (
                        BOLTZMANN_HARTREE_PER_KELVIN * self.temperature_kelvin
                    )
                accepted = np.log(max(self.rng.random(), np.finfo(float).tiny)) < min(
                    0.0, log_ratio
                )
            self.attempted[walker] += 1
            if accepted:
                self.positions[walker] = self.candidates[walker]
                self.current_energy_hartree[walker] = new_energy
                old_bin = new_bin
                self.accepted[walker] += 1
            self._visit(walker, old_bin)
            if self.attempted[walker] % self.flatness_check_interval == 0:
                self._refine_if_flat(walker)
        self.step += 1
        self.awaiting = ()
        self._complete = self.step >= self.steps

    def _visit(self, walker: int, energy_bin: int) -> None:
        self.histogram[walker, energy_bin] += 1
        self.total_histogram[walker, energy_bin] += 1
        self.bias[walker, energy_bin] += self.log_modification_factor[walker]
        if self.modification_schedule == "one-over-t":
            visits = int(np.sum(self.total_histogram[walker]))
            one_over_t = self.energy_bins / max(visits, 1)
            if self.one_over_t_active[walker] or (
                np.all(self.total_histogram[walker] > 0)
                and one_over_t <= self.log_modification_factor[walker]
            ):
                self.one_over_t_active[walker] = True
                self.log_modification_factor[walker] = max(
                    self.final_log_modification_factor,
                    one_over_t,
                )

    def _refine_if_flat(self, walker: int) -> None:
        visited = self.histogram[walker]
        if np.all(visited >= self.minimum_visits_per_bin) and np.min(
            visited
        ) >= self.flatness_fraction * np.mean(visited):
            if not self.one_over_t_active[walker]:
                self.log_modification_factor[walker] = max(
                    self.final_log_modification_factor,
                    0.5 * self.log_modification_factor[walker],
                )
            self.histogram[walker].fill(0)
            self.refinement_count[walker] += 1

    def _energy_bin(self, energy_hartree: float) -> int:
        if (
            energy_hartree < self.energy_min_hartree
            or energy_hartree >= self.energy_max_hartree
        ):
            return -1
        fraction = (energy_hartree - self.energy_min_hartree) / (
            self.energy_max_hartree - self.energy_min_hartree
        )
        return min(self.energy_bins - 1, int(fraction * self.energy_bins))

    def _repair(self, values: np.ndarray) -> np.ndarray:
        result = np.asarray(values, dtype=float).copy()
        periods = dict(zip(self.periodic_indices, self.periodic_periods, strict=True))
        for index, (low, high) in enumerate(self.bounds):
            if index in periods:
                result[index] = low + (result[index] - low) % periods[index]
            else:
                width = high - low
                folded = (result[index] - low) % (2.0 * width)
                result[index] = low + (
                    folded if folded <= width else 2.0 * width - folded
                )
        return result

    def state_dict(self) -> dict[str, object]:
        return {
            "positions": self.positions.tolist(),
            "current_energy_hartree": self.current_energy_hartree.tolist(),
            "candidates": self.candidates.tolist(),
            "bias": self.bias.tolist(),
            "histogram": self.histogram.tolist(),
            "total_histogram": self.total_histogram.tolist(),
            "log_modification_factor": self.log_modification_factor.tolist(),
            "refinement_count": self.refinement_count.tolist(),
            "one_over_t_active": self.one_over_t_active.tolist(),
            "accepted": self.accepted.tolist(),
            "attempted": self.attempted.tolist(),
            "step": self.step,
            "awaiting": list(self.awaiting),
            "initializing": self._initializing,
            "complete": self._complete,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        shapes = {
            "positions": (self.walkers, len(self.bounds)),
            "current_energy_hartree": (self.walkers,),
            "candidates": (self.walkers, len(self.bounds)),
            "bias": (self.walkers, self.energy_bins),
            "histogram": (self.walkers, self.energy_bins),
            "total_histogram": (self.walkers, self.energy_bins),
            "log_modification_factor": (self.walkers,),
            "refinement_count": (self.walkers,),
            "one_over_t_active": (self.walkers,),
            "accepted": (self.walkers,),
            "attempted": (self.walkers,),
        }
        integer_keys = {
            "histogram",
            "total_histogram",
            "refinement_count",
            "accepted",
            "attempted",
            "one_over_t_active",
        }
        for key, shape in shapes.items():
            if key not in state:
                continue
            value = np.asarray(
                state[key]
                ,
                dtype=(
                    bool
                    if key == "one_over_t_active"
                    else np.int64
                    if key in integer_keys
                    else float
                ),
            )
            if value.shape != shape:
                raise ValueError(f"invalid Wang-Landau checkpoint field: {key}")
            setattr(self, key, value)
        self.step = int(state.get("step", 0))
        self.awaiting = tuple(str(value) for value in state.get("awaiting", ()))
        self._initializing = bool(state.get("initializing", False))
        self._complete = bool(state.get("complete", self.step >= self.steps))
        if self._complete and self.step < self.steps:
            self._complete = False
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]  # type: ignore[assignment]


class MonteCarloStrategy:
    def __init__(
        self,
        reference: Sequence[float],
        bounds: Sequence[Sequence[float]],
        *,
        walkers: int = 1,
        steps: int = 100,
        temperature_hartree: float = 1.0e-3,
        temperatures_hartree: Sequence[float] | None = None,
        replicas_per_temperature: int = 1,
        swap_interval: int = 0,
        proposal_scale: float = 0.05,
        proposal: str = "random-walk",
        proposal_blocks: Sequence[ProposalBlock] = (),
        drift_scale: float = 1.0,
        max_drift_fraction: float = 0.25,
        realization_tolerance: float = 1.0e-7,
        radial_constraints: Sequence[RadialConstraint] = (),
        cluster_constraints: Sequence[ClusterConstraint] = (),
        initialization: str = "reference",
        initial_scale: float = 0.05,
        initial_points: Sequence[Sequence[float]] | None = None,
        initial_grid: Sequence[tuple[int, Sequence[float]]] = (),
        warmup_steps: int = 0,
        target_acceptance: float | None = None,
        adaptation_rate: float = 0.1,
        delayed_acceptance: bool = False,
        screening_calculator_id: str = "xtb-gfnff",
        target_calculator_id: str = "link-default",
        asynchronous_replica_exchange: bool = False,
        seed: int = 61453,
    ) -> None:
        self.bounds = _validated_bounds(bounds)
        reference_array = np.asarray(reference, dtype=float).reshape(-1)
        if reference_array.size != len(self.bounds):
            raise ValueError("Monte Carlo reference and bounds dimensions differ")
        if np.any(reference_array < self.bounds[:, 0]) or np.any(
            reference_array > self.bounds[:, 1]
        ):
            raise ValueError("Monte Carlo reference must lie inside every bound")
        self.walkers = int(walkers)
        self.steps = int(steps)
        self.temperature_hartree = float(temperature_hartree)
        self.temperature_levels = np.asarray(
            (
                (self.temperature_hartree,)
                if temperatures_hartree is None
                else tuple(float(value) for value in temperatures_hartree)
            ),
            dtype=float,
        )
        self.replicas_per_temperature = int(replicas_per_temperature)
        self.swap_interval = int(swap_interval)
        self.proposal_scale = float(proposal_scale)
        self.proposal = str(proposal).strip().lower().replace("_", "-")
        if self.proposal == "blocked":
            self.proposal = "blocked-random-walk"
        self.proposal_blocks = tuple(proposal_blocks)
        self.drift_scale = float(drift_scale)
        self.max_drift_fraction = float(max_drift_fraction)
        self.realization_tolerance = float(realization_tolerance)
        self.radial_constraints = tuple(radial_constraints)
        self.cluster_constraints = tuple(cluster_constraints)
        self.initialization = str(initialization).strip().lower().replace("_", "-")
        self.initial_scale = float(initial_scale)
        self.initial_grid = tuple(
            (int(index), tuple(float(value) for value in values)) for index, values in initial_grid
        )
        self.warmup_steps = int(warmup_steps)
        self.target_acceptance = float(
            (0.574 if self.proposal in {"mala", "force-biased"} else 0.234)
            if target_acceptance is None
            else target_acceptance
        )
        self.adaptation_rate = float(adaptation_rate)
        self.delayed_acceptance = bool(delayed_acceptance)
        self.screening_calculator_id = str(screening_calculator_id)
        self.target_calculator_id = str(target_calculator_id)
        self.asynchronous_replica_exchange = bool(asynchronous_replica_exchange)
        if self.walkers <= 0 or self.steps <= 0:
            raise ValueError("Monte Carlo walkers and steps must be positive")
        if (
            self.temperature_hartree <= 0.0
            or np.any(~np.isfinite(self.temperature_levels))
            or np.any(self.temperature_levels <= 0.0)
            or self.proposal_scale <= 0.0
        ):
            raise ValueError("Monte Carlo temperature and proposal scale must be positive")
        if self.replicas_per_temperature <= 0 or self.swap_interval < 0:
            raise ValueError("invalid replica-exchange settings")
        if np.any(np.diff(self.temperature_levels) <= 0.0):
            raise ValueError("replica-exchange temperatures must be strictly increasing")
        if temperatures_hartree is not None and (
            self.walkers != len(self.temperature_levels) * self.replicas_per_temperature
        ):
            raise ValueError("walkers must equal temperatures times replicas_per_temperature")
        if self.proposal not in {
            "random-walk",
            "blocked-random-walk",
            "mala",
            "force-biased",
        }:
            raise ValueError("Monte Carlo proposal must be random-walk, blocked, or mala")
        if self.proposal == "blocked-random-walk" and not self.proposal_blocks:
            raise ValueError("blocked Monte Carlo needs at least one proposal block")
        if self.proposal != "blocked-random-walk" and self.proposal_blocks:
            raise ValueError("proposal_blocks require proposal='blocked-random-walk'")
        if self.delayed_acceptance and self.proposal in {"mala", "force-biased"}:
            raise ValueError("delayed acceptance currently requires a derivative-free proposal")
        if self.delayed_acceptance and (
            not self.screening_calculator_id.strip()
            or not self.target_calculator_id.strip()
        ):
            raise ValueError("delayed acceptance calculator IDs must be non-empty")
        if self.drift_scale <= 0.0 or self.max_drift_fraction <= 0.0:
            raise ValueError("MALA drift controls must be positive")
        if self.realization_tolerance < 0.0:
            raise ValueError("realization_tolerance must be non-negative")
        if self.initialization not in {
            "reference",
            "jitter",
            "uniform",
            "latin-hypercube",
            "low-discrepancy",
            "torsion-grid",
        }:
            raise ValueError(
                "initialization must be reference, jitter, uniform, "
                "latin-hypercube, low-discrepancy, or torsion-grid"
            )
        if self.initial_scale <= 0.0:
            raise ValueError("initial_scale must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        grid_indices = tuple(index for index, _values in self.initial_grid)
        if self.initialization == "torsion-grid":
            if (
                not self.initial_grid
                or len(set(grid_indices)) != len(grid_indices)
                or any(index < 0 or index >= reference_array.size for index in grid_indices)
                or any(not values for _index, values in self.initial_grid)
            ):
                raise ValueError("torsion-grid initialization needs valid non-empty axes")
            grid_size = int(np.prod([len(values) for _index, values in self.initial_grid]))
            if self.walkers != grid_size:
                raise ValueError("torsion-grid walkers must equal the Cartesian grid size")
        elif self.initial_grid:
            raise ValueError("initial_grid requires initialization='torsion-grid'")
        if not 0.0 < self.target_acceptance < 1.0 or self.adaptation_rate <= 0.0:
            raise ValueError("invalid Monte Carlo adaptation controls")
        constrained_indices = tuple(
            index
            for constraint in self.radial_constraints
            for index in (
                *constraint.indices,
                *(constraint.reference_indices or ()),
            )
        )
        if any(index >= reference_array.size for index in constrained_indices):
            raise ValueError("radial constraint index is outside the active-variable vector")
        cluster_indices = tuple(
            index
            for constraint in self.cluster_constraints
            for group in constraint.fragments
            for index in group
        )
        if any(index >= reference_array.size for index in cluster_indices):
            raise ValueError("cluster constraint index is outside the active-variable vector")
        block_indices = tuple(index for block in self.proposal_blocks for index in block.indices)
        if any(index >= reference_array.size for index in block_indices):
            raise ValueError("proposal block index is outside the active-variable vector")
        for block in self.proposal_blocks:
            if block.kind == "log" and (
                np.any(self.bounds[list(block.indices), 0] <= 0.0)
                or np.any(reference_array[list(block.indices)] <= 0.0)
            ):
                raise ValueError("log proposal variables and bounds must be positive")
            if block.kind in {"periodic", "concerted"}:
                widths = self.bounds[list(block.indices), 1] - self.bounds[list(block.indices), 0]
                periods = widths if block.period is None else np.full(len(widths), block.period)
                if not np.allclose(widths, periods, atol=1.0e-12, rtol=1.0e-12):
                    raise ValueError("periodic block bounds must span exactly one period")
        if not self._position_is_feasible(reference_array):
            raise ValueError("Monte Carlo reference violates a radial constraint")
        self.rng = np.random.default_rng(int(seed))
        self.current = np.tile(reference_array, (self.walkers, 1))
        if initial_points is not None:
            points = np.asarray(initial_points, dtype=float)
            if points.shape != self.current.shape or not np.all(np.isfinite(points)):
                raise ValueError("initial_points must have shape (walkers, variables)")
            if any(not self._position_is_feasible(point) for point in points):
                raise ValueError("an initial point violates bounds or a radial constraint")
            self.current = points
        elif self.initialization != "reference":
            self.current = self._sample_initial_positions(reference_array)
        self.energies = np.full(self.walkers, np.nan)
        self.physical_energies = np.full(self.walkers, np.nan)
        self.feature_energies = np.zeros(self.walkers, dtype=float)
        self.current_features: list[dict[str, tuple[float, float]]] = [
            {} for _ in range(self.walkers)
        ]
        self.gradients = np.full_like(self.current, np.nan)
        if temperatures_hartree is None:
            self.temperatures_hartree = np.full(self.walkers, self.temperature_hartree, dtype=float)
        else:
            self.temperatures_hartree = np.repeat(
                self.temperature_levels, self.replicas_per_temperature
            )
        self.candidates: np.ndarray | None = None
        self.forward_log_density: np.ndarray | None = None
        self.proposal_log_ratio = np.zeros(self.walkers, dtype=float)
        self.selected_blocks = np.full(self.walkers, -1, dtype=int)
        self._block_indices = tuple(
            np.asarray(block.indices, dtype=int)
            for block in self.proposal_blocks
        )
        group_members: dict[str, list[int]] = {}
        for index, block in enumerate(self.proposal_blocks):
            group_members.setdefault(str(block.adaptation_group), []).append(index)
        self._adaptation_group_members = {
            group: np.asarray(members, dtype=int)
            for group, members in group_members.items()
        }
        self._adaptation_group_targets: dict[str, float] = {}
        self._adaptation_group_maximum_scales: dict[str, float] = {}
        for group, members in self._adaptation_group_members.items():
            targets = {
                float(self.proposal_blocks[index].target_acceptance)
                for index in members
            }
            if len(targets) != 1:
                raise ValueError("pooled proposal blocks need one target acceptance")
            self._adaptation_group_targets[group] = targets.pop()
            self._adaptation_group_maximum_scales[group] = (
                2.0
                if all(
                    self.proposal_blocks[index].kind == "log"
                    for index in members
                )
                else float(
                    max(
                        np.max(
                            self.bounds[self._block_indices[index], 1]
                            - self.bounds[self._block_indices[index], 0]
                        )
                        for index in members
                    )
                )
            )
        self.block_scales = np.asarray([block.scale for block in self.proposal_blocks], dtype=float)
        self.block_attempted = np.zeros(len(self.proposal_blocks), dtype=int)
        self.block_accepted = np.zeros(len(self.proposal_blocks), dtype=int)
        self.block_constraint_rejections = np.zeros(len(self.proposal_blocks), dtype=int)
        self.block_translation_esjd = np.zeros(len(self.proposal_blocks), dtype=float)
        self.block_rotation_esjd = np.zeros(len(self.proposal_blocks), dtype=float)
        self.swap_attempted = np.zeros(max(0, len(self.temperature_levels) - 1), dtype=int)
        self.swap_accepted = np.zeros_like(self.swap_attempted)
        self.swap_round = 0
        self.swap_replica_cursor = np.zeros(max(0, len(self.temperature_levels) - 1), dtype=int)
        self.awaiting: tuple[str, ...] = ()
        self.step = 0
        self.accepted = 0
        self.attempted = 0
        self.constraint_rejections = 0
        self.hard_rejected = np.zeros(self.walkers, dtype=bool)
        self.screening_energies = np.full(self.walkers, np.nan)
        self.proposed_screening_energies = np.full(self.walkers, np.nan)
        self.stage1_accepted = np.zeros(self.walkers, dtype=bool)
        self.candidate_indices = np.arange(self.walkers, dtype=int)
        self.evaluation_stage = "screening" if self.delayed_acceptance else "target"
        self._complete = False

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def requested_properties(self) -> tuple[str, ...]:
        if self.proposal in {"mala", "force-biased"}:
            return ("energy", "gradient")
        return ("energy",)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted if self.attempted else 0.0

    def update(self, evaluations: Sequence[PointEvaluation]) -> None:
        if self.delayed_acceptance:
            self._update_delayed(evaluations)
            return
        if not self.awaiting:
            return
        by_id = {item.point_id: item for item in evaluations}
        if any(point_id not in by_id for point_id in self.awaiting):
            return
        ordered = tuple(by_id[point_id] for point_id in self.awaiting)
        proposed_energies = np.asarray(
            [float(item.energy_hartree) for item in ordered], dtype=float
        )
        proposed_physical_energies = np.asarray(
            [
                (
                    float(item.energy_hartree - item.feature_energy_hartree)
                    if item.physical_energy_hartree is None
                    else float(item.physical_energy_hartree)
                )
                for item in ordered
            ],
            dtype=float,
        )
        proposed_feature_energies = np.asarray(
            [float(item.feature_energy_hartree) for item in ordered], dtype=float
        )
        proposed_features = [
            {
                str(name): (float(value), float(contribution))
                for name, value, contribution in item.features
            }
            for item in ordered
        ]
        proposed_gradients = self._gradients_from_evaluations(ordered)
        self._validate_realized_values(ordered)
        if np.any(np.isnan(self.energies)):
            self.energies = proposed_energies
            self.physical_energies = proposed_physical_energies
            self.feature_energies = proposed_feature_energies
            self.current_features = proposed_features
            if proposed_gradients is not None:
                self.gradients = proposed_gradients
        else:
            assert self.candidates is not None
            assert self.forward_log_density is not None
            delta = proposed_energies - self.energies
            if self.proposal == "blocked-random-walk":
                log_acceptance = -delta / self.temperatures_hartree + self.proposal_log_ratio
            else:
                reverse_means = self._proposal_means(
                    self.candidates,
                    proposed_gradients,
                )
                reverse_log_density = np.asarray(
                    [
                        _truncated_normal_log_density(
                            self.current[index],
                            reverse_means[index],
                            self._proposal_sigma,
                            self.bounds[:, 0],
                            self.bounds[:, 1],
                        )
                        for index in range(self.walkers)
                    ]
                )
                log_acceptance = (
                    -delta / self.temperatures_hartree
                    + reverse_log_density
                    - self.forward_log_density
                )
            accepted = np.log(self.rng.random(self.walkers)) < np.minimum(0.0, log_acceptance)
            accepted &= ~self.hard_rejected
            source_positions = self.current.copy()
            self.current[accepted] = self.candidates[accepted]
            self.energies[accepted] = proposed_energies[accepted]
            self.physical_energies[accepted] = proposed_physical_energies[accepted]
            self.feature_energies[accepted] = proposed_feature_energies[accepted]
            for index in np.flatnonzero(accepted):
                self.current_features[int(index)] = proposed_features[int(index)]
            if proposed_gradients is not None:
                self.gradients[accepted] = proposed_gradients[accepted]
            self.accepted += int(np.count_nonzero(accepted))
            self.attempted += self.walkers
            self.constraint_rejections += int(np.count_nonzero(self.hard_rejected))
            if self.proposal == "blocked-random-walk":
                self._record_and_adapt_blocks(accepted, source_positions)
            else:
                self._adapt_proposal_scale(float(np.count_nonzero(accepted)) / self.walkers)
            if self._replica_swap_is_due():
                self._attempt_replica_swaps()
        self.awaiting = ()
        self.candidates = None
        self.forward_log_density = None
        self.proposal_log_ratio = np.zeros(self.walkers, dtype=float)
        self.selected_blocks = np.full(self.walkers, -1, dtype=int)
        self.hard_rejected = np.zeros(self.walkers, dtype=bool)
        self.step += 1
        if self.step >= self.steps:
            self._complete = True

    def propose(self) -> tuple[PointProposal, ...]:
        if self.complete or self.awaiting:
            return ()
        if self.delayed_acceptance:
            return self._propose_delayed()
        self._prepare_candidates()
        assert self.candidates is not None
        self.awaiting = tuple(
            f"monte-carlo-s{self.step:06d}-w{index:04d}" for index in range(self.walkers)
        )
        return tuple(
            PointProposal(point_id, tuple(float(value) for value in vector))
            for point_id, vector in zip(self.awaiting, self.candidates, strict=True)
        )

    def propose_arrays(self) -> tuple[tuple[str, np.ndarray], ...]:
        """Return pending proposals as native arrays for in-process tools."""

        if self.complete or self.awaiting:
            return ()
        if self.delayed_acceptance:
            raise ValueError("native-array proposals do not support delayed acceptance")
        self._prepare_candidates()
        assert self.candidates is not None
        self.awaiting = tuple(
            f"monte-carlo-s{self.step:06d}-w{index:04d}"
            for index in range(self.walkers)
        )
        return tuple(
            (point_id, vector)
            for point_id, vector in zip(
                self.awaiting,
                self.candidates,
                strict=True,
            )
        )

    def override_blocked_candidate(
        self,
        walker: int,
        values: Sequence[float],
        *,
        log_hastings_correction: float,
    ) -> None:
        """Replace a pending blocked proposal with an exact external kernel."""

        index = int(walker)
        candidate = np.asarray(values, dtype=float).reshape(-1)
        correction = float(log_hastings_correction)
        if (
            self.proposal != "blocked-random-walk"
            or self.candidates is None
            or not self.awaiting
            or not 0 <= index < self.walkers
            or candidate.shape != (self.current.shape[1],)
            or np.any(~np.isfinite(candidate))
            or not np.isfinite(correction)
        ):
            raise ValueError("external blocked proposal is inconsistent with pending state")
        self.candidates[index] = candidate
        self.proposal_log_ratio[index] = correction
        self.hard_rejected[index] = not self._position_is_feasible(candidate)
        if self.hard_rejected[index]:
            self.candidates[index] = self.current[index]
            self.proposal_log_ratio[index] = 0.0

    def _prepare_candidates(self) -> None:
        if np.any(np.isnan(self.energies)):
            self.candidates = self.current.copy()
            self.forward_log_density = np.zeros(self.walkers, dtype=float)
        elif self.proposal == "blocked-random-walk":
            self._propose_blocks()
            assert self.candidates is not None
            self.hard_rejected = np.asarray(
                [not self._position_is_feasible(candidate) for candidate in self.candidates]
            )
            self.candidates[self.hard_rejected] = self.current[self.hard_rejected]
            self.proposal_log_ratio[self.hard_rejected] = 0.0
            self.forward_log_density = np.zeros(self.walkers, dtype=float)
        else:
            means = self._proposal_means(
                self.current,
                self.gradients if self.requested_properties == ("energy", "gradient") else None,
            )
            self.candidates = np.asarray(
                [
                    _sample_truncated_normal(
                        self.rng,
                        means[index],
                        self._proposal_sigma,
                        self.bounds[:, 0],
                        self.bounds[:, 1],
                    )
                    for index in range(self.walkers)
                ]
            )
            self.hard_rejected = np.asarray(
                [not self._position_is_feasible(candidate) for candidate in self.candidates]
            )
            self.candidates[self.hard_rejected] = self.current[self.hard_rejected]
            self.forward_log_density = np.asarray(
                [
                    (
                        0.0
                        if self.hard_rejected[index]
                        else _truncated_normal_log_density(
                            self.candidates[index],
                            means[index],
                            self._proposal_sigma,
                            self.bounds[:, 0],
                            self.bounds[:, 1],
                        )
                    )
                    for index in range(self.walkers)
                ]
            )

    def _propose_delayed(self) -> tuple[PointProposal, ...]:
        if self.evaluation_stage == "screening":
            self._prepare_candidates()
            assert self.candidates is not None
            self.candidate_indices = np.arange(self.walkers, dtype=int)
            suffix = "screen"
            calculator = self.screening_calculator_id
        else:
            assert self.candidates is not None
            self.candidate_indices = np.flatnonzero(self.stage1_accepted)
            suffix = "target"
            calculator = self.target_calculator_id
        self.awaiting = tuple(
            f"monte-carlo-s{self.step:06d}-w{index:04d}-{suffix}"
            for index in self.candidate_indices
        )
        return tuple(
            PointProposal(
                point_id,
                tuple(float(value) for value in self.candidates[index]),
                calculator_id=calculator,
                stage=self.evaluation_stage,
            )
            for point_id, index in zip(
                self.awaiting,
                self.candidate_indices,
                strict=True,
            )
        )

    def _update_delayed(self, evaluations: Sequence[PointEvaluation]) -> None:
        if not self.awaiting:
            return
        by_id = {item.point_id: item for item in evaluations}
        if any(point_id not in by_id for point_id in self.awaiting):
            return
        ordered = tuple(by_id[point_id] for point_id in self.awaiting)
        values = np.asarray([float(item.energy_hartree) for item in ordered])
        assert self.candidates is not None
        if self.evaluation_stage == "screening":
            self.proposed_screening_energies[:] = np.nan
            self.proposed_screening_energies[self.candidate_indices] = values
            if np.any(np.isnan(self.screening_energies)):
                accepted = ~self.hard_rejected
            else:
                delta = values - self.screening_energies[self.candidate_indices]
                if self.proposal == "blocked-random-walk":
                    log_acceptance = (
                        -delta / self.temperatures_hartree[self.candidate_indices]
                        + self.proposal_log_ratio[self.candidate_indices]
                    )
                else:
                    assert self.forward_log_density is not None
                    reverse = np.asarray(
                        [
                            _truncated_normal_log_density(
                                self.current[index],
                                self.candidates[index],
                                self._proposal_sigma,
                                self.bounds[:, 0],
                                self.bounds[:, 1],
                            )
                            for index in self.candidate_indices
                        ]
                    )
                    log_acceptance = (
                        -delta / self.temperatures_hartree[self.candidate_indices]
                        + reverse
                        - self.forward_log_density[self.candidate_indices]
                    )
                accepted = np.log(self.rng.random(len(values))) < np.minimum(0.0, log_acceptance)
                accepted &= ~self.hard_rejected[self.candidate_indices]
            self.stage1_accepted[:] = False
            self.stage1_accepted[self.candidate_indices] = accepted
            self.awaiting = ()
            self.evaluation_stage = "target"
            if not np.any(self.stage1_accepted):
                self._finish_delayed_step(np.zeros(self.walkers, dtype=bool))
            return

        target_indices = self.candidate_indices
        accepted = np.zeros(self.walkers, dtype=bool)
        if np.any(np.isnan(self.energies)):
            accepted[target_indices] = True
        else:
            proposed_correction = values - self.proposed_screening_energies[target_indices]
            current_correction = (
                self.energies[target_indices] - self.screening_energies[target_indices]
            )
            log_acceptance = (
                -(proposed_correction - current_correction)
                / self.temperatures_hartree[target_indices]
            )
            accepted[target_indices] = np.log(self.rng.random(len(target_indices))) < np.minimum(
                0.0, log_acceptance
            )
        for local, index in enumerate(target_indices):
            if not accepted[index]:
                continue
            item = ordered[local]
            self.current[index] = self.candidates[index]
            self.energies[index] = float(item.energy_hartree)
            self.screening_energies[index] = self.proposed_screening_energies[index]
            self.physical_energies[index] = (
                float(item.energy_hartree - item.feature_energy_hartree)
                if item.physical_energy_hartree is None
                else float(item.physical_energy_hartree)
            )
            self.feature_energies[index] = float(item.feature_energy_hartree)
            self.current_features[index] = {
                str(name): (float(value), float(contribution))
                for name, value, contribution in item.features
            }
        self._finish_delayed_step(accepted)

    def _finish_delayed_step(self, accepted: np.ndarray) -> None:
        initialized = self.step == 0 and self.attempted == 0 and np.any(np.isfinite(self.energies))
        if not initialized:
            self.accepted += int(np.count_nonzero(accepted))
            self.attempted += self.walkers
            self.constraint_rejections += int(np.count_nonzero(self.hard_rejected))
            if self.proposal == "blocked-random-walk":
                self._record_and_adapt_blocks(accepted)
            else:
                self._adapt_proposal_scale(float(np.count_nonzero(accepted)) / self.walkers)
            if self._replica_swap_is_due():
                self._attempt_replica_swaps()
        self.awaiting = ()
        self.candidates = None
        self.forward_log_density = None
        self.proposal_log_ratio = np.zeros(self.walkers, dtype=float)
        self.selected_blocks = np.full(self.walkers, -1, dtype=int)
        self.hard_rejected = np.zeros(self.walkers, dtype=bool)
        self.stage1_accepted = np.zeros(self.walkers, dtype=bool)
        self.evaluation_stage = "screening"
        self.step += 1
        if self.step >= self.steps:
            self._complete = True

    def state_dict(self) -> dict[str, object]:
        return {
            "current": self.current.tolist(),
            "energies": _json_finite_array(self.energies),
            "physical_energies": _json_finite_array(self.physical_energies),
            "feature_energies": _json_finite_array(self.feature_energies),
            "current_features": self.current_features,
            "gradients": _json_finite_array(self.gradients),
            "candidates": None if self.candidates is None else self.candidates.tolist(),
            "forward_log_density": (
                None if self.forward_log_density is None else self.forward_log_density.tolist()
            ),
            "proposal_log_ratio": self.proposal_log_ratio.tolist(),
            "selected_blocks": self.selected_blocks.tolist(),
            "awaiting": list(self.awaiting),
            "step": self.step,
            "accepted": self.accepted,
            "attempted": self.attempted,
            "constraint_rejections": self.constraint_rejections,
            "hard_rejected": self.hard_rejected.tolist(),
            "screening_energies": _json_finite_array(self.screening_energies),
            "proposed_screening_energies": _json_finite_array(self.proposed_screening_energies),
            "stage1_accepted": self.stage1_accepted.tolist(),
            "candidate_indices": self.candidate_indices.tolist(),
            "evaluation_stage": self.evaluation_stage,
            "proposal_scale": self.proposal_scale,
            "block_scales": self.block_scales.tolist(),
            "block_attempted": self.block_attempted.tolist(),
            "block_accepted": self.block_accepted.tolist(),
            "block_constraint_rejections": self.block_constraint_rejections.tolist(),
            "block_translation_esjd": self.block_translation_esjd.tolist(),
            "block_rotation_esjd": self.block_rotation_esjd.tolist(),
            "swap_attempted": self.swap_attempted.tolist(),
            "swap_accepted": self.swap_accepted.tolist(),
            "swap_round": self.swap_round,
            "swap_replica_cursor": self.swap_replica_cursor.tolist(),
            "complete": self._complete,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.current = np.asarray(state["current"], dtype=float)
        self.energies = _array_from_json_nulls(state["energies"])
        self.physical_energies = _array_from_json_nulls(
            state.get("physical_energies", state["energies"])
        )
        self.feature_energies = _array_from_json_nulls(
            state.get(
                "feature_energies",
                state.get("bias_energies", [0.0] * self.walkers),
            )
        )
        self.current_features = [
            {str(name): (float(values[0]), float(values[1])) for name, values in dict(raw).items()}
            for raw in state.get("current_features", [{} for _ in range(self.walkers)])
        ]
        self.gradients = _array_from_json_nulls(
            state.get(
                "gradients",
                [[None] * self.current.shape[1] for _ in range(self.current.shape[0])],
            )
        )
        raw_candidates = state.get("candidates")
        self.candidates = (
            None if raw_candidates is None else np.asarray(raw_candidates, dtype=float)
        )
        raw_forward = state.get("forward_log_density")
        self.forward_log_density = (
            None if raw_forward is None else np.asarray(raw_forward, dtype=float)
        )
        self.proposal_log_ratio = np.asarray(
            state.get("proposal_log_ratio", [0.0] * self.walkers), dtype=float
        )
        self.selected_blocks = np.asarray(
            state.get("selected_blocks", [-1] * self.walkers), dtype=int
        )
        self.awaiting = tuple(str(item) for item in state.get("awaiting", []))
        self.step = int(state.get("step", 0))
        self.accepted = int(state.get("accepted", 0))
        self.attempted = int(state.get("attempted", 0))
        self.constraint_rejections = int(state.get("constraint_rejections", 0))
        self.hard_rejected = np.asarray(
            state.get("hard_rejected", [False] * self.walkers), dtype=bool
        )
        self.screening_energies = _array_from_json_nulls(
            state.get("screening_energies", [None] * self.walkers)
        )
        self.proposed_screening_energies = _array_from_json_nulls(
            state.get("proposed_screening_energies", [None] * self.walkers)
        )
        self.stage1_accepted = np.asarray(
            state.get("stage1_accepted", [False] * self.walkers), dtype=bool
        )
        self.candidate_indices = np.asarray(
            state.get("candidate_indices", list(range(self.walkers))), dtype=int
        )
        self.evaluation_stage = str(
            state.get(
                "evaluation_stage",
                "screening" if self.delayed_acceptance else "target",
            )
        )
        self.proposal_scale = float(state.get("proposal_scale", self.proposal_scale))
        self.block_scales = np.asarray(state.get("block_scales", self.block_scales), dtype=float)
        self.block_attempted = np.asarray(
            state.get("block_attempted", self.block_attempted), dtype=int
        )
        self.block_accepted = np.asarray(
            state.get("block_accepted", self.block_accepted), dtype=int
        )
        self.block_constraint_rejections = np.asarray(
            state.get("block_constraint_rejections", self.block_constraint_rejections),
            dtype=int,
        )
        self.block_translation_esjd = np.asarray(
            state.get("block_translation_esjd", self.block_translation_esjd),
            dtype=float,
        )
        self.block_rotation_esjd = np.asarray(
            state.get("block_rotation_esjd", self.block_rotation_esjd),
            dtype=float,
        )
        self.swap_attempted = np.asarray(
            state.get("swap_attempted", self.swap_attempted), dtype=int
        )
        self.swap_accepted = np.asarray(state.get("swap_accepted", self.swap_accepted), dtype=int)
        self.swap_round = int(state.get("swap_round", 0))
        self.swap_replica_cursor = np.asarray(
            state.get("swap_replica_cursor", self.swap_replica_cursor), dtype=int
        )
        # Completion belongs to the requested execution horizon, not to the
        # sampled Markov state. Recompute it against this strategy's current
        # ``steps`` so an unchanged chain can be extended from a completed
        # checkpoint without altering coordinates, counters, adaptation, or RNG.
        self._complete = self.step >= self.steps
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]  # type: ignore[assignment]

    @property
    def _proposal_sigma(self) -> np.ndarray:
        return self.proposal_scale * (self.bounds[:, 1] - self.bounds[:, 0])

    def _proposal_means(
        self,
        positions: np.ndarray,
        gradients: np.ndarray | None,
    ) -> np.ndarray:
        if self.proposal == "random-walk":
            return np.asarray(positions, dtype=float)
        if gradients is None or np.any(~np.isfinite(gradients)):
            raise ValueError("force-biased Monte Carlo requires active-variable gradients")
        span = self.bounds[:, 1] - self.bounds[:, 0]
        drift = (
            -0.5
            * self.drift_scale
            * self._proposal_sigma**2
            * np.asarray(gradients, dtype=float)
            / self.temperatures_hartree[:, None]
        )
        limit = self.max_drift_fraction * span
        drift = np.clip(drift, -limit, limit)
        return np.clip(positions + drift, self.bounds[:, 0], self.bounds[:, 1])

    def _gradients_from_evaluations(
        self, evaluations: Sequence[PointEvaluation]
    ) -> np.ndarray | None:
        if self.proposal in {"random-walk", "blocked-random-walk"}:
            return None
        gradients = []
        width = self.current.shape[1]
        for evaluation in evaluations:
            if evaluation.active_variable_gradient_hartree is None:
                raise ValueError(
                    "force-biased Monte Carlo requires active-variable gradients from LINK"
                )
            gradient = np.asarray(evaluation.active_variable_gradient_hartree, dtype=float)
            if gradient.shape != (width,) or not np.all(np.isfinite(gradient)):
                raise ValueError("active-variable gradient has invalid shape or values")
            gradients.append(gradient)
        return np.asarray(gradients, dtype=float)

    def _validate_realized_values(self, evaluations: Sequence[PointEvaluation]) -> None:
        if self.proposal in {"random-walk", "blocked-random-walk"}:
            return
        assert self.candidates is not None
        for index, evaluation in enumerate(evaluations):
            if evaluation.active_variable_values is None:
                continue
            realized = np.asarray(evaluation.active_variable_values, dtype=float)
            if realized.shape != self.candidates[index].shape:
                raise ValueError("realized active-variable values have invalid shape")
            if not np.allclose(
                realized,
                self.candidates[index],
                rtol=0.0,
                atol=self.realization_tolerance,
            ):
                raise ValueError(
                    "realized active variables differ from the MCMC proposal beyond tolerance"
                )

    def _position_is_feasible(self, values: np.ndarray) -> bool:
        point = np.asarray(values, dtype=float)
        return bool(
            np.all(point >= self.bounds[:, 0])
            and np.all(point <= self.bounds[:, 1])
            and all(constraint.contains(point) for constraint in self.radial_constraints)
            and all(constraint.contains(point) for constraint in self.cluster_constraints)
        )

    def _sample_initial_positions(self, reference: np.ndarray) -> np.ndarray:
        if self.initialization == "torsion-grid":
            return self._sample_torsion_grid(reference)
        if self.initialization in {"latin-hypercube", "low-discrepancy"}:
            return self._sample_space_filling_initial_positions()
        points = []
        span = self.bounds[:, 1] - self.bounds[:, 0]
        for _walker in range(self.walkers):
            for _attempt in range(10000):
                if self.initialization == "uniform":
                    candidate = self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1])
                else:
                    candidate = _sample_truncated_normal(
                        self.rng,
                        reference,
                        self.initial_scale * span,
                        self.bounds[:, 0],
                        self.bounds[:, 1],
                    )
                if self._position_is_feasible(candidate):
                    points.append(candidate)
                    break
            else:
                raise ValueError("could not generate a feasible initial walker configuration")
        return np.asarray(points, dtype=float)

    def _sample_torsion_grid(self, reference: np.ndarray) -> np.ndarray:
        from itertools import product

        points = []
        for combination in product(*(values for _index, values in self.initial_grid)):
            candidate = reference.copy()
            for (index, _values), value in zip(self.initial_grid, combination, strict=True):
                candidate[index] = value
            if not self._position_is_feasible(candidate):
                raise ValueError("a torsion-grid point violates bounds or a radial constraint")
            points.append(candidate)
        return np.asarray(points, dtype=float)

    def _sample_space_filling_initial_positions(self) -> np.ndarray:
        low, high = self.bounds[:, 0], self.bounds[:, 1]
        width = len(low)
        for design_attempt in range(1000):
            if self.initialization == "latin-hypercube":
                unit = np.empty((self.walkers, width), dtype=float)
                for dimension in range(width):
                    permutation = self.rng.permutation(self.walkers)
                    unit[:, dimension] = (
                        permutation + self.rng.random(self.walkers)
                    ) / self.walkers
            else:
                unit = _halton_points(
                    self.walkers,
                    width,
                    start_index=1 + design_attempt * self.walkers,
                )
                unit = np.mod(unit + self.rng.random(width), 1.0)
            points = low + unit * (high - low)
            if all(self._position_is_feasible(point) for point in points):
                return points
        raise ValueError("could not generate a feasible space-filling initial design")

    def _propose_blocks(self) -> None:
        self.candidates = self.current.copy()
        weights = np.asarray([block.weight for block in self.proposal_blocks], dtype=float)
        probabilities = weights / np.sum(weights)
        self.selected_blocks = self.rng.choice(
            len(self.proposal_blocks), size=self.walkers, p=probabilities
        )
        self.proposal_log_ratio = np.zeros(self.walkers, dtype=float)
        for walker, block_index in enumerate(self.selected_blocks):
            block = self.proposal_blocks[int(block_index)]
            indices = self._block_indices[int(block_index)]
            source = self.current[walker, indices]
            scale = float(self.block_scales[int(block_index)])
            lower = self.bounds[indices, 0]
            upper = self.bounds[indices, 1]
            if block.kind in {"linear", "targeted"}:
                sigma = np.full(len(indices), scale, dtype=float)
                mean = np.asarray(block.target, dtype=float) if block.kind == "targeted" else source
                candidate = _sample_truncated_normal(self.rng, mean, sigma, lower, upper)
                forward = _truncated_normal_log_density(candidate, mean, sigma, lower, upper)
                reverse = _truncated_normal_log_density(
                    source,
                    mean if block.kind == "targeted" else candidate,
                    sigma,
                    lower,
                    upper,
                )
                self.proposal_log_ratio[walker] = reverse - forward
            elif block.kind == "periodic":
                candidate = source + self.rng.normal(0.0, scale, len(indices))
                candidate = lower + np.mod(candidate - lower, upper - lower)
            elif block.kind == "concerted":
                increment = float(self.rng.normal(0.0, scale))
                candidate = source + increment * np.asarray(block.coefficients)
                candidate = lower + np.mod(candidate - lower, upper - lower)
            elif block.kind == "log":
                candidate = source * np.exp(self.rng.normal(0.0, scale, len(indices)))
                self.proposal_log_ratio[walker] = float(np.sum(np.log(candidate / source)))
            elif block.kind == "rotation":
                increment = self.rng.normal(0.0, scale, 3)
                candidate = rotation_vector_from_matrix(
                    rotation_matrix_from_vector(increment) @ rotation_matrix_from_vector(source)
                )
            elif block.kind == "rigid-body":
                sigma = np.full(3, scale, dtype=float)
                translation = _sample_truncated_normal(
                    self.rng, source[:3], sigma, lower[:3], upper[:3]
                )
                forward = _truncated_normal_log_density(
                    translation, source[:3], sigma, lower[:3], upper[:3]
                )
                reverse = _truncated_normal_log_density(
                    source[:3], translation, sigma, lower[:3], upper[:3]
                )
                increment = self.rng.normal(0.0, scale, 3)
                rotation = rotation_vector_from_matrix(
                    rotation_matrix_from_vector(increment) @ rotation_matrix_from_vector(source[3:])
                )
                candidate = np.concatenate((translation, rotation))
                self.proposal_log_ratio[walker] = reverse - forward
            else:
                candidate = self.rng.uniform(lower, upper)
            self.candidates[walker, indices] = candidate

    def _record_and_adapt_blocks(
        self,
        accepted: np.ndarray,
        source_positions: np.ndarray,
    ) -> None:
        assert self.candidates is not None
        for block_index in np.unique(self.selected_blocks):
            if block_index < 0:
                continue
            block = self.proposal_blocks[int(block_index)]
            selected = self.selected_blocks == block_index
            attempted = int(np.count_nonzero(selected))
            if attempted == 0:
                continue
            accepted_count = int(np.count_nonzero(accepted & selected))
            rejected_count = int(np.count_nonzero(self.hard_rejected & selected))
            self.block_attempted[block_index] += attempted
            self.block_accepted[block_index] += accepted_count
            self.block_constraint_rejections[block_index] += rejected_count
            for walker in np.flatnonzero(accepted & selected):
                indices = self._block_indices[int(block_index)]
                source = source_positions[int(walker), indices]
                target = self.candidates[int(walker), indices]
                if block.kind == "rotation":
                    relative = rotation_vector_from_matrix(
                        rotation_matrix_from_vector(target)
                        @ rotation_matrix_from_vector(source).T
                    )
                    self.block_rotation_esjd[block_index] += float(relative @ relative)
                elif block.kind == "rigid-body":
                    translation = target[:3] - source[:3]
                    relative = rotation_vector_from_matrix(
                        rotation_matrix_from_vector(target[3:])
                        @ rotation_matrix_from_vector(source[3:]).T
                    )
                    self.block_translation_esjd[block_index] += float(
                        translation @ translation
                    )
                    self.block_rotation_esjd[block_index] += float(relative @ relative)
                else:
                    displacement = target - source
                    self.block_translation_esjd[block_index] += float(
                        displacement @ displacement
                    )
        iteration = self.attempted // self.walkers
        if iteration <= 0 or iteration > self.warmup_steps:
            return
        groups = sorted(
            {
                str(self.proposal_blocks[int(index)].adaptation_group)
                for index in self.selected_blocks
            }
        )
        for group in groups:
            members = self._adaptation_group_members[group]
            selected = np.isin(self.selected_blocks, members)
            attempted = int(np.count_nonzero(selected))
            if attempted == 0:
                continue
            accepted_count = int(np.count_nonzero(accepted & selected))
            group_attempted = int(np.sum(self.block_attempted[members]))
            learning_rate = self.adaptation_rate / np.sqrt(float(max(1, group_attempted)))
            acceptance_fraction = accepted_count / attempted
            log_scale = float(np.mean(np.log(self.block_scales[members])))
            log_scale += learning_rate * (
                acceptance_fraction
                - self._adaptation_group_targets[group]
            )
            self.block_scales[members] = float(
                np.clip(
                    np.exp(log_scale),
                    1.0e-8,
                    self._adaptation_group_maximum_scales[group],
                )
            )

    def _replica_swap_is_due(self) -> bool:
        return bool(
            self.swap_interval > 0
            and len(self.temperature_levels) > 1
            and self.step > 0
            and self.step % self.swap_interval == 0
        )

    def _attempt_replica_swaps(self) -> None:
        parity = self.swap_round % 2
        for level in range(parity, len(self.temperature_levels) - 1, 2):
            if self.asynchronous_replica_exchange:
                replicas = (int(self.swap_replica_cursor[level] % self.replicas_per_temperature),)
                self.swap_replica_cursor[level] += 1
            else:
                replicas = range(self.replicas_per_temperature)
            for replica in replicas:
                first = level * self.replicas_per_temperature + replica
                second = (level + 1) * self.replicas_per_temperature + replica
                beta_difference = (
                    1.0 / self.temperatures_hartree[first] - 1.0 / self.temperatures_hartree[second]
                )
                log_acceptance = beta_difference * (self.energies[first] - self.energies[second])
                self.swap_attempted[level] += 1
                if np.log(self.rng.random()) >= min(0.0, log_acceptance):
                    continue
                self.current[[first, second]] = self.current[[second, first]]
                self.energies[[first, second]] = self.energies[[second, first]]
                self.physical_energies[[first, second]] = self.physical_energies[[second, first]]
                self.feature_energies[[first, second]] = self.feature_energies[[second, first]]
                self.screening_energies[[first, second]] = self.screening_energies[[second, first]]
                self.current_features[first], self.current_features[second] = (
                    self.current_features[second],
                    self.current_features[first],
                )
                self.gradients[[first, second]] = self.gradients[[second, first]]
                self.swap_accepted[level] += 1
        self.swap_round += 1

    def _adapt_proposal_scale(self, acceptance_fraction: float) -> None:
        iteration = self.attempted // self.walkers
        if iteration <= 0 or iteration > self.warmup_steps:
            return
        learning_rate = self.adaptation_rate / np.sqrt(float(iteration))
        log_scale = np.log(self.proposal_scale)
        log_scale += learning_rate * (acceptance_fraction - self.target_acceptance)
        self.proposal_scale = float(np.clip(np.exp(log_scale), 1.0e-4, 0.5))


def _json_finite_array(values: np.ndarray) -> list[object]:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return [None if not np.isfinite(value) else float(value) for value in array]
    return [_json_finite_array(row) for row in array]


def _array_from_json_nulls(values: object) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    flattened = [np.nan if value is None else float(value) for value in array.reshape(-1)]
    return np.asarray(flattened, dtype=float).reshape(array.shape)


def _sample_truncated_normal(
    rng: np.random.Generator,
    mean: np.ndarray,
    sigma: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    sample = np.empty_like(mean, dtype=float)
    for index in range(len(mean)):
        while True:
            value = float(rng.normal(mean[index], sigma[index]))
            if lower[index] <= value <= upper[index]:
                sample[index] = value
                break
    return sample


def _truncated_normal_log_density(
    value: np.ndarray,
    mean: np.ndarray,
    sigma: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    standardized = (value - mean) / sigma
    normalizer = np.asarray(
        [
            max(
                _normal_cdf((upper[index] - mean[index]) / sigma[index])
                - _normal_cdf((lower[index] - mean[index]) / sigma[index]),
                1.0e-300,
            )
            for index in range(len(mean))
        ]
    )
    return float(
        np.sum(-0.5 * standardized**2 - np.log(sigma) - 0.5 * log(2.0 * pi) - np.log(normalizer))
    )


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / np.sqrt(2.0)))


def _halton_points(count: int, dimension: int, *, start_index: int = 1) -> np.ndarray:
    primes = _first_primes(dimension)
    return np.asarray(
        [
            [_radical_inverse(index, base) for base in primes]
            for index in range(start_index, start_index + count)
        ],
        dtype=float,
    )


def _radical_inverse(index: int, base: int) -> float:
    result = 0.0
    factor = 1.0 / base
    value = int(index)
    while value:
        value, digit = divmod(value, base)
        result += digit * factor
        factor /= base
    return result


def _first_primes(count: int) -> tuple[int, ...]:
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % prime for prime in primes if prime * prime <= candidate):
            primes.append(candidate)
        candidate += 1
    return tuple(primes)


def strategy_from_config(
    config: dict[str, object],
    reference: Sequence[float],
    *,
    variable_labels: Sequence[str] = (),
    coordinate_specs: Sequence[GeneticCoordinateSpec] = (),
) -> SamplingStrategy:
    kind = str(config.get("strategy", "")).strip().lower().replace("_", "-")
    if kind in {"sequential", "scan"}:
        raw_points = config.get("points")
        if not isinstance(raw_points, list):
            raise ValueError("sequential strategy needs a points list")
        if bool(config.get("points_are_displacements", False)):
            origin = np.asarray(reference, dtype=float)
            raw_points = [
                (origin + np.asarray(point, dtype=float)).tolist() for point in raw_points
            ]
        strategy = SequentialScanStrategy(raw_points, batch_size=int(config.get("batch_size", 1)))
        if len(strategy.points[0]) != len(tuple(reference)):
            raise ValueError("sequential point dimension differs from active-variable contract")
        return strategy
    if kind in {"basin-hopping", "bh"}:
        from .basin_hopping import BasinHoppingStrategy

        options = {
            key: value for key, value in config.items()
            if key not in {"strategy", "local_optimizer"}
        }
        return BasinHoppingStrategy(reference, **options)
    bounds = config.get("bounds")
    if not isinstance(bounds, list):
        raise ValueError(f"{kind or 'sampling'} strategy needs bounds")
    if len(bounds) != len(tuple(reference)):
        raise ValueError("sampling bounds dimension differs from active-variable contract")
    if bool(config.get("bounds_are_displacements", False)):
        origin = np.asarray(reference, dtype=float)
        bounds_array = np.asarray(bounds, dtype=float)
        bounds = (bounds_array + origin[:, None]).tolist()
    if kind in {"genetic", "ga"}:
        preset = (
            recommend_genetic_search(
                coordinate_specs,
                objective_count=max(1, len(config.get("pareto_objectives", ()))),
            )
            if str(config.get("preset", "")).strip().lower().replace("_", "-")
            in {"auto", "coordinate-aware", "sonic"}
            else None
        )
        periodic_indices, periodic_periods = _periodic_variables_from_config(
            config,
            bounds=bounds,
            variable_labels=variable_labels,
            coordinate_specs=coordinate_specs,
        )
        rotation_blocks = _rotation_blocks_from_specs(coordinate_specs)
        rigid_pose_blocks = _rigid_pose_blocks_from_specs(coordinate_specs)
        initial_population = _genetic_initial_population_from_config(
            config,
            reference=reference,
            bounds=bounds,
            variable_labels=variable_labels,
            periodic_indices=periodic_indices,
            rotation_blocks=rotation_blocks,
        )
        population_default = (
            len(initial_population)
            if initial_population is not None
            else (preset.population_size if preset is not None else 16)
        )
        return GeneticStrategy(
            bounds,
            population_size=int(config.get("population_size", population_default)),
            offspring_size=(
                int(config["offspring_size"])
                if "offspring_size" in config
                else (preset.offspring_size if preset is not None else None)
            ),
            generations=int(
                config.get("generations", preset.generations if preset is not None else 20)
            ),
            elite_fraction=float(config.get("elite_fraction", 0.25)),
            mutation_scale=float(config.get("mutation_scale", 0.08)),
            mutation_probability=(
                None
                if config.get("mutation_probability") is None
                else float(config["mutation_probability"])
            ),
            crossover_rate=float(config.get("crossover_rate", 0.8)),
            crossover_operator=str(config.get("crossover_operator", "mixed-sbx")),
            sbx_eta=float(config.get("sbx_eta", 15.0)),
            initialization=str(
                config.get(
                    "initialization",
                    preset.initialization if preset is not None else "uniform",
                )
            ),
            initial_pool_factor=int(config.get("initial_pool_factor", 20)),
            islands=int(config.get("islands", preset.islands if preset is not None else 1)),
            migration_interval=int(
                config.get(
                    "migration_interval",
                    preset.migration_interval if preset is not None else 0,
                )
            ),
            migration_size=int(
                config.get(
                    "migration_size",
                    preset.migration_size if preset is not None else 1,
                )
            ),
            migration_selection=str(config.get("migration_selection", "pareto")),
            mutation_weight_amplitude=float(
                config.get("mutation_weight_amplitude", 0.0)
            ),
            crossover_weight_amplitude=float(
                config.get("crossover_weight_amplitude", 0.0)
            ),
            operator_oscillations=int(config.get("operator_oscillations", 2)),
            early_stop_patience=int(config.get("early_stop_patience", 0)),
            early_stop_min_delta=float(config.get("early_stop_min_delta", 1.0e-8)),
            early_stop_diversity=float(config.get("early_stop_diversity", 0.0)),
            early_stop_min_generations=int(
                config.get("early_stop_min_generations", 0)
            ),
            tournament_size=int(config.get("tournament_size", 3)),
            periodic_indices=periodic_indices,
            periodic_periods=periodic_periods,
            rotation_blocks=rotation_blocks,
            rigid_pose_blocks=rigid_pose_blocks,
            block_reset_probability=float(
                config.get("block_reset_probability", 0.0)
            ),
            collective_pose_probability=float(
                config.get("collective_pose_probability", 0.0)
            ),
            collective_translation_scale=float(
                config.get("collective_translation_scale", 0.05)
            ),
            collective_rotation_scale=float(
                config.get("collective_rotation_scale", 0.20)
            ),
            coordinate_mode=str(
                config.get(
                    "coordinate_mode",
                    preset.coordinate_mode if preset is not None else "auto",
                )
            ),
            collective_pose_center=tuple(
                float(value)
                for value in config.get(
                    "collective_pose_center", (0.0, 0.0, 0.0)
                )
            ),
            objectives=_genetic_objectives_from_config(config),
            initial_population=initial_population,
            seed=int(config.get("seed", 61453)),
        )
    if kind in {"wang-landau", "wl", "canonical-wang-landau", "microcanonical-wang-landau"}:
        if "energy_min_hartree" not in config or "energy_max_hartree" not in config:
            raise ValueError(
                "Wang-Landau requires energy_min_hartree and energy_max_hartree"
            )
        periodic_indices, periodic_periods = _periodic_variables_from_config(
            config,
            bounds=bounds,
            variable_labels=variable_labels,
            coordinate_specs=coordinate_specs,
        )
        ensemble_default = (
            "canonical" if kind == "canonical-wang-landau" else "microcanonical"
        )
        return WangLandauStrategy(
            reference,
            bounds,
            energy_min_hartree=float(config["energy_min_hartree"]),
            energy_max_hartree=float(config["energy_max_hartree"]),
            energy_bins=int(config.get("energy_bins", 200)),
            steps=int(config.get("steps", 10000)),
            walkers=int(config.get("walkers", 1)),
            ensemble=str(config.get("ensemble", ensemble_default)),
            temperature_kelvin=(
                None
                if config.get("temperature_kelvin") is None
                else float(config["temperature_kelvin"])
            ),
            proposal_scale=float(config.get("proposal_scale", 0.05)),
            log_modification_factor=float(
                config.get("log_modification_factor", 1.0)
            ),
            final_log_modification_factor=float(
                config.get("final_log_modification_factor", 1.0e-6)
            ),
            modification_schedule=str(
                config.get("modification_schedule", "one-over-t")
            ),
            flatness_fraction=float(config.get("flatness_fraction", 0.8)),
            flatness_check_interval=int(
                config.get("flatness_check_interval", 100)
            ),
            minimum_visits_per_bin=int(
                config.get("minimum_visits_per_bin", 5)
            ),
            periodic_indices=periodic_indices,
            periodic_periods=periodic_periods,
            seed=int(config.get("seed", 61453)),
        )
    if kind in {"monte-carlo", "mc", "force-biased-monte-carlo", "mala"}:
        proposal = str(
            config.get(
                "proposal",
                "mala" if kind in {"force-biased-monte-carlo", "mala"} else "random-walk",
            )
        )
        raw_initial_points = config.get("initial_points")
        if raw_initial_points is not None and not isinstance(raw_initial_points, list):
            raise ValueError("initial_points must be a list")
        if raw_initial_points is not None and bool(
            config.get("initial_points_are_displacements", False)
        ):
            origin = np.asarray(reference, dtype=float)
            raw_initial_points = [
                (origin + np.asarray(point, dtype=float)).tolist() for point in raw_initial_points
            ]
        temperature_hartree, temperature_levels = _temperatures_from_config(config)
        replicas_per_temperature = int(config.get("replicas_per_temperature", 1))
        raw_delayed = config.get("delayed_acceptance", False)
        if isinstance(raw_delayed, dict):
            delayed_acceptance = bool(raw_delayed.get("enabled", True))
            screening_calculator_id = str(raw_delayed.get("screening_calculator_id", "xtb-gfnff"))
            target_calculator_id = str(raw_delayed.get("target_calculator_id", "link-default"))
        elif isinstance(raw_delayed, bool):
            delayed_acceptance = raw_delayed
            screening_calculator_id = str(config.get("screening_calculator_id", "xtb-gfnff"))
            target_calculator_id = str(config.get("target_calculator_id", "link-default"))
        else:
            raise ValueError("delayed_acceptance must be a boolean or an object")
        initialization = str(config.get("initialization", "reference"))
        initial_grid = _initial_grid_from_config(
            config,
            variable_labels=variable_labels,
            width=len(tuple(reference)),
        )
        if raw_initial_points is not None:
            walkers_default = len(raw_initial_points)
        elif initial_grid:
            walkers_default = int(np.prod([len(values) for _index, values in initial_grid]))
        elif temperature_levels is not None:
            walkers_default = len(temperature_levels) * replicas_per_temperature
        else:
            walkers_default = 1
        return MonteCarloStrategy(
            reference,
            bounds,
            walkers=int(config.get("walkers", walkers_default)),
            steps=int(config.get("steps", 100)),
            temperature_hartree=temperature_hartree,
            temperatures_hartree=temperature_levels,
            replicas_per_temperature=replicas_per_temperature,
            swap_interval=int(config.get("swap_interval", 0)),
            proposal_scale=float(config.get("proposal_scale", 0.05)),
            proposal=proposal,
            proposal_blocks=_proposal_blocks_from_config(
                config,
                variable_labels=variable_labels,
                width=len(tuple(reference)),
            ),
            drift_scale=float(config.get("drift_scale", 1.0)),
            max_drift_fraction=float(config.get("max_drift_fraction", 0.25)),
            realization_tolerance=float(config.get("realization_tolerance", 1.0e-7)),
            radial_constraints=_radial_constraints_from_config(
                config,
                variable_labels=variable_labels,
                width=len(tuple(reference)),
            ),
            cluster_constraints=_cluster_constraints_from_config(
                config,
                variable_labels=variable_labels,
                width=len(tuple(reference)),
            ),
            initialization=initialization,
            initial_scale=float(config.get("initial_scale", 0.05)),
            initial_points=raw_initial_points,
            initial_grid=initial_grid,
            warmup_steps=int(config.get("warmup_steps", 0)),
            target_acceptance=(
                None
                if config.get("target_acceptance") is None
                else float(config["target_acceptance"])
            ),
            adaptation_rate=float(config.get("adaptation_rate", 0.1)),
            delayed_acceptance=delayed_acceptance,
            screening_calculator_id=screening_calculator_id,
            target_calculator_id=target_calculator_id,
            asynchronous_replica_exchange=bool(config.get("asynchronous_replica_exchange", False)),
            seed=int(config.get("seed", 61453)),
        )
    raise ValueError(
        "strategy must be sequential, genetic, monte-carlo, or wang-landau"
    )


def _temperatures_from_config(
    config: Mapping[str, object],
) -> tuple[float, tuple[float, ...] | None]:
    scalar_keys = [key for key in ("temperature_hartree", "temperature_kelvin") if key in config]
    vector_keys = [key for key in ("temperatures_hartree", "temperatures_kelvin") if key in config]
    if len(scalar_keys) + len(vector_keys) > 1:
        raise ValueError("specify exactly one Monte Carlo temperature representation")
    if vector_keys:
        key = vector_keys[0]
        raw = config[key]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{key} must be a non-empty list")
        factor = BOLTZMANN_HARTREE_PER_KELVIN if key.endswith("kelvin") else 1.0
        levels = tuple(float(value) * factor for value in raw)
        return levels[0], levels
    if scalar_keys:
        key = scalar_keys[0]
        factor = BOLTZMANN_HARTREE_PER_KELVIN if key.endswith("kelvin") else 1.0
        return float(config[key]) * factor, None
    return 1.0e-3, None


def _proposal_blocks_from_config(
    config: Mapping[str, object],
    *,
    variable_labels: Sequence[str],
    width: int,
) -> tuple[ProposalBlock, ...]:
    raw_blocks = config.get("proposal_blocks", ())
    if not isinstance(raw_blocks, (list, tuple)):
        raise ValueError("proposal_blocks must be a list")
    label_to_index = {str(label): index for index, label in enumerate(variable_labels)}
    blocks = []
    for block_number, raw in enumerate(raw_blocks):
        if not isinstance(raw, dict):
            raise ValueError("each proposal block must be an object")
        if "variables" in raw and "indices" in raw:
            raise ValueError("a proposal block cannot use both variables and indices")
        if "variables" in raw:
            variables = raw["variables"]
            if not isinstance(variables, list) or not variables:
                raise ValueError("proposal block variables must be a non-empty list")
            try:
                indices = tuple(label_to_index[str(label)] for label in variables)
            except KeyError as exc:
                raise ValueError(f"unknown proposal-block variable: {exc.args[0]}") from exc
        else:
            indices = tuple(int(index) for index in raw.get("indices", ()))
        if not indices or any(index < 0 or index >= width for index in indices):
            raise ValueError("proposal block needs valid variable indices")
        blocks.append(
            ProposalBlock(
                name=str(raw.get("name", f"block-{block_number}")),
                indices=indices,
                kind=str(raw.get("kind", "linear")),
                scale=float(raw.get("scale", 0.05)),
                weight=float(raw.get("weight", 1.0)),
                period=None if raw.get("period") is None else float(raw["period"]),
                target_acceptance=(
                    None
                    if raw.get("target_acceptance") is None
                    else float(raw["target_acceptance"])
                ),
                target=tuple(float(value) for value in raw.get("target", ())),
                coefficients=tuple(float(value) for value in raw.get("coefficients", ())),
                adaptation_group=(
                    None
                    if raw.get("adaptation_group") is None
                    else str(raw["adaptation_group"])
                ),
            )
        )
    return tuple(blocks)


def _initial_grid_from_config(
    config: Mapping[str, object],
    *,
    variable_labels: Sequence[str],
    width: int,
) -> tuple[tuple[int, tuple[float, ...]], ...]:
    raw_grid = config.get("initial_grid", ())
    if not isinstance(raw_grid, (list, tuple)):
        raise ValueError("initial_grid must be a list")
    label_to_index = {str(label): index for index, label in enumerate(variable_labels)}
    axes = []
    for raw in raw_grid:
        if not isinstance(raw, dict):
            raise ValueError("each initial_grid axis must be an object")
        if "variable" in raw:
            label = str(raw["variable"])
            if label not in label_to_index:
                raise ValueError(f"unknown initial-grid variable: {label}")
            index = label_to_index[label]
        else:
            index = int(raw.get("index", -1))
        values = raw.get("values")
        if index < 0 or index >= width or not isinstance(values, list) or not values:
            raise ValueError("initial_grid axis needs a valid variable and values")
        axes.append((index, tuple(float(value) for value in values)))
    return tuple(axes)


def _genetic_initial_population_from_config(
    config: Mapping[str, object],
    *,
    reference: Sequence[float],
    bounds: Sequence[Sequence[float]],
    variable_labels: Sequence[str],
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
) -> np.ndarray | None:
    reference_array = np.asarray(reference, dtype=float)
    bounds_array = np.asarray(bounds, dtype=float)
    raw_points = config.get("initial_points")
    raw_site_candidates = config.get("site_guided_candidates")
    raw_docking_candidates = config.get("docking_candidates")
    if raw_site_candidates is not None and raw_docking_candidates is not None:
        raise ValueError(
            "site_guided_candidates and docking_candidates are mutually exclusive"
        )
    if raw_docking_candidates is not None:
        raw_site_candidates = raw_docking_candidates
    if raw_points is not None and raw_site_candidates is not None:
        raise ValueError("initial_points and site_guided_candidates are mutually exclusive")
    if raw_points is not None:
        if not isinstance(raw_points, list) or not raw_points:
            raise ValueError("initial_points must be a non-empty list")
        points = np.asarray(raw_points, dtype=float)
        if bool(config.get("initial_points_are_displacements", False)):
            points = points + reference_array
        return points
    initialization = str(config.get("initialization", "uniform")).strip().lower().replace("_", "-")
    if initialization in {
        "site-guided",
        "docking",
        "orientation-stratified",
    }:
        if not isinstance(raw_site_candidates, list) or not raw_site_candidates:
            raise ValueError(
                "docking initialization needs docking_candidates/site_guided_candidates"
            )
        candidate_values = []
        guidance_scores = []
        orientation_signatures = []
        for raw_candidate in raw_site_candidates:
            if not isinstance(raw_candidate, dict):
                raise ValueError("each docking candidate must be an object")
            values = raw_candidate.get("values")
            if not isinstance(values, list):
                raise ValueError("a site-guided candidate needs active-variable values")
            candidate_values.append(values)
            orientation_signatures.append(
                raw_candidate.get("orientation_signature", "unassigned")
            )
            raw_pairs = raw_candidate.get("site_pairs")
            if raw_pairs is None:
                score = raw_candidate.get(
                    "guidance_score",
                    raw_candidate.get("acid_base_complementarity"),
                )
                if score is None:
                    raise ValueError(
                        "a site-guided candidate needs guidance_score or site_pairs"
                    )
                guidance_scores.append(float(score))
                continue
            if not isinstance(raw_pairs, list) or not raw_pairs:
                raise ValueError("site_pairs must be a non-empty list")
            pair_scores = []
            for raw_pair in raw_pairs:
                if not isinstance(raw_pair, dict):
                    raise ValueError("each site pair must be an object")
                complementarity = float(
                    raw_pair.get(
                        "complementarity",
                        raw_pair.get("acid_base_complementarity", -1.0),
                    )
                )
                solute_accessibility = float(
                    raw_pair.get("solute_accessibility", 1.0)
                )
                solvent_accessibility = float(
                    raw_pair.get("solvent_accessibility", 1.0)
                )
                components = (
                    complementarity,
                    solute_accessibility,
                    solvent_accessibility,
                )
                if any(
                    not np.isfinite(value) or value < 0.0 or value > 1.0
                    for value in components
                ):
                    raise ValueError(
                        "site complementarity and accessibility must be in [0, 1]"
                    )
                pair_scores.append(
                    complementarity * solute_accessibility * solvent_accessibility
                )
            # A simultaneous seed is only as convincing as its weakest assigned
            # solvent. This prevents one excellent site pair from concealing a
            # molecule initialized at an inaccessible or incompatible site.
            guidance_scores.append(min(pair_scores))
        candidates = np.asarray(candidate_values, dtype=float)
        if bool(config.get("site_guided_candidates_are_displacements", False)):
            candidates = candidates + reference_array
        count = int(config.get("population_size", 16))
        rng = np.random.default_rng(int(config.get("seed", 61453)))
        selector = (
            orientation_stratified_population
            if initialization == "orientation-stratified"
            else site_guided_population
        )
        keywords = {
            "guided_fraction": float(config.get("guided_fraction", 0.75)),
            "periodic_indices": periodic_indices,
            "rotation_blocks": rotation_blocks,
        }
        return (
            selector(
                candidates,
                orientation_signatures,
                guidance_scores,
                count,
                bounds_array,
                rng,
                **keywords,
            )
            if initialization == "orientation-stratified"
            else selector(
                candidates,
                guidance_scores,
                count,
                bounds_array,
                rng,
                **keywords,
            )
        )
    if raw_site_candidates is not None:
        raise ValueError(
            "docking candidates require initialization='docking', "
            "'site-guided', or 'orientation-stratified'"
        )
    if initialization == "uniform":
        return None
    grid = _initial_grid_from_config(
        config,
        variable_labels=variable_labels,
        width=len(reference_array),
    )
    if initialization == "torsion-grid":
        if not grid:
            raise ValueError("genetic torsion-grid initialization needs initial_grid")
        from itertools import product

        population = []
        for combination in product(*(values for _index, values in grid)):
            candidate = reference_array.copy()
            for (index, _values), value in zip(grid, combination, strict=True):
                candidate[index] = value
            population.append(candidate)
        return np.asarray(population, dtype=float)
    if grid:
        raise ValueError("initial_grid requires initialization='torsion-grid'")
    if initialization not in {"latin-hypercube", "low-discrepancy"}:
        raise ValueError(
            "genetic initialization must be uniform, latin-hypercube, "
            "low-discrepancy, torsion-grid, docking, site-guided, "
            "orientation-stratified, or explicit initial_points"
        )
    count = int(config.get("population_size", 16))
    if count < 2:
        raise ValueError("genetic population_size must be at least two")
    rng = np.random.default_rng(int(config.get("seed", 61453)))
    width = len(reference_array)
    if initialization == "latin-hypercube":
        unit = np.empty((count, width), dtype=float)
        for dimension in range(width):
            unit[:, dimension] = (rng.permutation(count) + rng.random(count)) / count
    else:
        unit = np.mod(_halton_points(count, width) + rng.random(width), 1.0)
    return bounds_array[:, 0] + unit * (bounds_array[:, 1] - bounds_array[:, 0])


def _periodic_variables_from_config(
    config: Mapping[str, object],
    *,
    bounds: Sequence[Sequence[float]],
    variable_labels: Sequence[str],
    coordinate_specs: Sequence[GeneticCoordinateSpec] = (),
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    explicit = "periodic_variables" in config or "periodic_indices" in config
    raw = config.get("periodic_variables", config.get("periodic_indices", ()))
    if raw is None:
        raw = ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("periodic_variables must be a list of labels or indices")
    labels = tuple(str(label) for label in variable_labels)
    indices: list[int] = (
        [
            index
            for index, spec in enumerate(coordinate_specs)
            if spec.periodic
        ]
        if not explicit
        else []
    )
    for value in raw:
        if isinstance(value, str):
            try:
                index = labels.index(value)
            except ValueError as exc:
                raise ValueError(f"unknown periodic variable: {value}") from exc
        else:
            index = int(value)
        if index in indices:
            raise ValueError("periodic variables must be unique")
        indices.append(index)
    bounds_array = _validated_bounds(bounds)
    if any(index < 0 or index >= len(bounds_array) for index in indices):
        raise ValueError("periodic variable index is outside the active-variable vector")

    raw_periods = config.get("periodic_periods")
    if raw_periods is None:
        periods = [
            float(
                coordinate_specs[index].period
                if index < len(coordinate_specs)
                and coordinate_specs[index].period is not None
                else bounds_array[index, 1] - bounds_array[index, 0]
            )
            for index in indices
        ]
    elif isinstance(raw_periods, Mapping):
        periods = []
        for index in indices:
            keys: tuple[object, ...] = (labels[index], index, str(index))
            match = next(
                (raw_periods[key] for key in keys if key in raw_periods),
                None,
            )
            if match is None:
                raise ValueError("periodic_periods is missing a periodic variable")
            periods.append(float(match))
    elif isinstance(raw_periods, (list, tuple)):
        periods = [float(value) for value in raw_periods]
    else:
        raise ValueError("periodic_periods must be a list or mapping")
    return tuple(indices), tuple(periods)


def _rotation_blocks_from_specs(
    coordinate_specs: Sequence[GeneticCoordinateSpec],
) -> tuple[tuple[int, int, int], ...]:
    grouped: dict[str, list[int]] = {}
    ungrouped = []
    for index, spec in enumerate(coordinate_specs):
        if spec.family != "fragment-rotation":
            continue
        if spec.block:
            grouped.setdefault(spec.block, []).append(index)
        else:
            ungrouped.append(index)
    if ungrouped:
        if len(ungrouped) % 3:
            raise ValueError("ungrouped fragment-rotation variables must form triplets")
        for offset in range(0, len(ungrouped), 3):
            grouped[f"implicit-{offset // 3}"] = ungrouped[offset : offset + 3]
    blocks = []
    for name, indices in grouped.items():
        if len(indices) != 3:
            raise ValueError(
                f"fragment-rotation block {name!r} must contain exactly three variables"
            )
        blocks.append(tuple(indices))
    return tuple(blocks)  # type: ignore[return-value]


def _rigid_pose_blocks_from_specs(
    coordinate_specs: Sequence[GeneticCoordinateSpec],
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    grouped: dict[str, dict[str, list[int]]] = {}
    for index, spec in enumerate(coordinate_specs):
        if spec.family not in {"fragment-translation", "fragment-rotation"}:
            continue
        if not spec.block:
            continue
        grouped.setdefault(
            spec.block, {"fragment-translation": [], "fragment-rotation": []}
        )[spec.family].append(index)
    blocks = []
    for name, families in grouped.items():
        translation = families["fragment-translation"]
        rotation = families["fragment-rotation"]
        if not translation and not rotation:
            continue
        if len(translation) != 3 or len(rotation) != 3:
            raise ValueError(
                f"rigid-pose block {name!r} needs three translations and rotations"
            )
        blocks.append(tuple(translation + rotation))
    return tuple(blocks)  # type: ignore[return-value]


def _genetic_objectives_from_config(
    config: Mapping[str, object],
) -> tuple[GeneticObjective, ...]:
    raw_objectives = config.get("pareto_objectives")
    if raw_objectives is None:
        return ()
    if not isinstance(raw_objectives, list) or not raw_objectives:
        raise ValueError("pareto_objectives must be a non-empty list")
    objectives = []
    for index, raw in enumerate(raw_objectives):
        if not isinstance(raw, Mapping):
            raise ValueError("each Pareto objective must be an object")
        raw_weight = raw.get("weight_range", raw.get("weight", 1.0))
        if isinstance(raw_weight, (list, tuple)):
            if len(raw_weight) != 2:
                raise ValueError("a Pareto weight range needs two values")
            weight_min, weight_max = (float(value) for value in raw_weight)
        else:
            weight_min = weight_max = float(raw_weight)
        objectives.append(
            GeneticObjective(
                name=str(raw.get("name", f"objective-{index}")),
                source=str(raw.get("source", "energy")),
                sense=str(raw.get("sense", "minimize")),
                scale=float(raw.get("scale", 1.0)),
                target=(
                    None if raw.get("target") is None else float(raw["target"])
                ),
                weight_min=weight_min,
                weight_max=weight_max,
                resolution=(
                    None
                    if raw.get("resolution") is None
                    else float(raw["resolution"])
                ),
            )
        )
    return tuple(objectives)


def _normalize_coordinate_mode(value: str) -> str:
    normalized = str(value).strip().lower().replace("_", "-")
    allowed = {
        "auto",
        "fixed",
        "intermolecular-rigid",
        "intramolecular-torsional",
        "intramolecular-puckering",
        "intramolecular-staged",
        "mixed",
    }
    if normalized not in allowed:
        raise ValueError(
            "coordinate_mode must be auto, fixed, intermolecular-rigid, "
            "intramolecular-torsional, intramolecular-puckering, "
            "intramolecular-staged, or mixed"
        )
    return normalized


def _validated_bounds(bounds: Sequence[Sequence[float]]) -> np.ndarray:
    result = np.asarray(bounds, dtype=float)
    if result.ndim != 2 or result.shape[1] != 2 or result.shape[0] == 0:
        raise ValueError("bounds must have shape (variables, 2)")
    if not np.all(np.isfinite(result)) or np.any(result[:, 1] <= result[:, 0]):
        raise ValueError("every bound must be finite and strictly increasing")
    return result


def _pareto_rank_and_crowding(loss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return NSGA-II nondomination ranks and within-front crowding."""

    values = np.asarray(loss, dtype=float)
    if values.ndim != 2 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Pareto losses must be one finite two-dimensional array")
    count = len(values)
    # Rows dominate columns.  Typical GA populations are small enough for
    # this dense Boolean matrix, while NumPy removes the quadratic Python
    # loop previously executed several times per generation.
    no_worse = np.all(values[:, None, :] <= values[None, :, :], axis=2)
    strictly_better = np.any(values[:, None, :] < values[None, :, :], axis=2)
    dominance = no_worse & strictly_better
    dominates = [np.flatnonzero(row).tolist() for row in dominance]
    dominated_count = np.sum(dominance, axis=0, dtype=int)
    rank = np.full(count, -1, dtype=int)
    fronts = [np.flatnonzero(dominated_count == 0).tolist()]
    level = 0
    while fronts[level]:
        following: list[int] = []
        for source in fronts[level]:
            rank[source] = level
            for target in dominates[source]:
                dominated_count[target] -= 1
                if dominated_count[target] == 0:
                    following.append(target)
        fronts.append(following)
        level += 1

    crowding = np.zeros(count, dtype=float)
    for front in fronts[:-1]:
        indices = np.asarray(front, dtype=int)
        if len(indices) <= 2:
            crowding[indices] = np.inf
            continue
        for objective in range(values.shape[1]):
            order = indices[np.argsort(values[indices, objective], kind="stable")]
            crowding[order[[0, -1]]] = np.inf
            width = values[order[-1], objective] - values[order[0], objective]
            if width > 1.0e-15:
                crowding[order[1:-1]] += (
                    values[order[2:], objective]
                    - values[order[:-2], objective]
                ) / width
    return rank, crowding


def _radial_constraints_from_config(
    config: Mapping[str, object],
    *,
    variable_labels: Sequence[str],
    width: int,
) -> tuple[RadialConstraint, ...]:
    raw_constraints = config.get("centroid_distance_constraints", ())
    if not isinstance(raw_constraints, (list, tuple)):
        raise ValueError("centroid_distance_constraints must be a list")
    label_to_index = {str(label): index for index, label in enumerate(variable_labels)}
    constraints = []
    for raw in raw_constraints:
        if not isinstance(raw, dict):
            raise ValueError("each centroid-distance constraint must be an object")
        if "variables" in raw:
            variables = raw["variables"]
            if not isinstance(variables, list) or len(variables) != 3:
                raise ValueError("centroid-distance variables must contain three labels")
            try:
                indices = tuple(label_to_index[str(label)] for label in variables)
            except KeyError as exc:
                raise ValueError(f"unknown centroid-distance variable: {exc.args[0]}") from exc
        else:
            indices = tuple(int(index) for index in raw.get("indices", ()))
        if len(indices) != 3 or any(index < 0 or index >= width for index in indices):
            raise ValueError("centroid-distance constraint needs three valid variables")
        reference_indices = _optional_constraint_indices(
            raw,
            label_to_index=label_to_index,
            width=width,
        )
        constraints.append(
            RadialConstraint(
                indices,  # type: ignore[arg-type]
                minimum=float(raw.get("minimum", 0.0)),
                maximum=float(raw["maximum"]),
                reference_indices=reference_indices,
            )
        )
    return tuple(constraints)


def _cluster_constraints_from_config(
    config: Mapping[str, object],
    *,
    variable_labels: Sequence[str],
    width: int,
) -> tuple[ClusterConstraint, ...]:
    raw_constraints = config.get("cluster_constraints", ())
    if not isinstance(raw_constraints, (list, tuple)):
        raise ValueError("cluster_constraints must be a list")
    label_to_index = {str(label): index for index, label in enumerate(variable_labels)}
    constraints = []
    for raw in raw_constraints:
        if not isinstance(raw, dict):
            raise ValueError("each cluster constraint must be an object")
        raw_fragments = raw.get("fragments")
        if not isinstance(raw_fragments, list):
            raise ValueError("cluster constraint fragments must be a list")
        fragments = []
        for fragment in raw_fragments:
            if not isinstance(fragment, list) or len(fragment) != 3:
                raise ValueError("each cluster fragment must contain three variables")
            try:
                indices = tuple(
                    label_to_index[str(value)] if isinstance(value, str) else int(value)
                    for value in fragment
                )
            except KeyError as exc:
                raise ValueError(f"unknown cluster-centroid variable: {exc.args[0]}") from exc
            if any(index < 0 or index >= width for index in indices):
                raise ValueError("cluster-centroid variable is outside the active vector")
            fragments.append(indices)
        constraints.append(
            ClusterConstraint(
                tuple(fragments),  # type: ignore[arg-type]
                maximum_radius=float(raw.get("maximum_radius", np.inf)),
                maximum_primary_distance=float(raw.get("maximum_primary_distance", np.inf)),
                contact_distance=float(raw.get("contact_distance", np.inf)),
                primary_fragment=int(raw.get("primary_fragment", 0)),
            )
        )
    return tuple(constraints)


def _optional_constraint_indices(
    raw: Mapping[str, object],
    *,
    label_to_index: Mapping[str, int],
    width: int,
) -> tuple[int, int, int] | None:
    labels = raw.get("relative_to_variables")
    raw_indices = raw.get("relative_to_indices")
    if labels is not None and raw_indices is not None:
        raise ValueError("use relative_to_variables or relative_to_indices, not both")
    if labels is not None:
        if not isinstance(labels, list) or len(labels) != 3:
            raise ValueError("relative centroid variables must contain three labels")
        try:
            indices = tuple(label_to_index[str(label)] for label in labels)
        except KeyError as exc:
            raise ValueError(f"unknown relative centroid variable: {exc.args[0]}") from exc
    elif raw_indices is not None:
        indices = tuple(int(index) for index in raw_indices)
    else:
        return None
    if len(indices) != 3 or any(index < 0 or index >= width for index in indices):
        raise ValueError("relative centroid constraint needs three valid variables")
    return indices  # type: ignore[return-value]
