"""Reusable coordinate-aware building blocks for SENTINEL genetic searches.

The operator set incorporates ideas developed in Federico Lazzari's standalone
SENTINEL implementation (Fiorderico/SENTINEL, commit 781ea9f), rewritten here
against MATRIX's frozen LINK/SMITH/SONIC contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


COORDINATE_MODE_INTERMOLECULAR_RIGID = "intermolecular-rigid"
COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL = "intramolecular-torsional"
COORDINATE_MODE_INTRAMOLECULAR_PUCKERING = "intramolecular-puckering"
COORDINATE_MODE_INTRAMOLECULAR_STAGED = "intramolecular-staged"
COORDINATE_MODE_MIXED = "mixed"


@dataclass(frozen=True)
class GeneticCoordinateSpec:
    """Semantic description of one active LINK variable."""

    name: str
    kind: str = "sonic"
    coordinate: str = ""
    family: str = "internal"
    periodic: bool = False
    period: float | None = None
    block: str = ""


@dataclass(frozen=True)
class GeneticSearchPreset:
    """Balanced first-search budget selected from physical coordinate families."""

    profile: str
    family: str
    population_size: int
    offspring_size: int
    generations: int
    islands: int
    migration_interval: int
    migration_size: int
    initialization: str = "latin-hypercube"
    decision_path: tuple[str, ...] = ()
    coordinate_mode: str = "auto"
    stages: tuple[str, ...] = ()

    @property
    def maximum_evaluations(self) -> int:
        return self.islands * (
            self.population_size + self.generations * self.offspring_size
        )


def coordinate_specs_from_contract(
    active_variables: Mapping[str, object],
) -> tuple[GeneticCoordinateSpec, ...]:
    """Normalize optional LINK variable metadata without changing wire schema v1."""

    labels = tuple(str(value) for value in active_variables.get("variable_labels", ()))
    raw_variables = active_variables.get("variables", ())
    variables = raw_variables if isinstance(raw_variables, list) else ()
    specs = []
    for index, name in enumerate(labels):
        raw = variables[index] if index < len(variables) and isinstance(variables[index], dict) else {}
        kind = str(raw.get("kind", "sonic")).strip().lower().replace("-", "_")
        coordinate = str(raw.get("coordinate", raw.get("label", ""))).strip()
        semantic = " ".join(
            str(raw.get(key, "")) for key in ("family", "function", "semantic_type", "role")
        ).upper()
        token = f"{name} {coordinate} {semantic}".upper()
        if "FTRANS" in token or "FRAG_TRANS" in token:
            family = "fragment-translation"
        elif "FROT" in token or "FRAG_ROT" in token:
            family = "fragment-rotation"
        elif any(word in token for word in ("RING_PUCKER", "RPCK", "RING_PUCKERING")):
            family = "ring"
        elif any(word in token for word in ("TORS", "DIHED", "IMPD", "PHASE")):
            family = "torsion"
        elif kind == "normal_mode":
            family = "normal-mode"
        elif kind == "cartesian":
            family = "cartesian"
        else:
            family = "internal"
        periodic = bool(raw.get("periodic", family == "torsion"))
        period_value = raw.get("period")
        period = None if period_value is None else float(period_value)
        specs.append(
            GeneticCoordinateSpec(
                name=name,
                kind=kind,
                coordinate=coordinate,
                family=family,
                periodic=periodic,
                period=period,
                block=str(raw.get("block", raw.get("group", ""))),
            )
        )
    return tuple(specs)


def recommend_genetic_search(
    specs: Sequence[GeneticCoordinateSpec],
    *,
    objective_count: int = 1,
) -> GeneticSearchPreset:
    """Choose a first-run budget from coordinate topology, not scalar count alone."""

    families = [spec.family for spec in specs]
    translations = families.count("fragment-translation")
    rotations = families.count("fragment-rotation")
    rings = families.count("ring")
    torsions = families.count("torsion")
    pose_blocks = max(
        (translations + 2) // 3,
        (rotations + 2) // 3,
        len({spec.block for spec in specs if spec.block and spec.family.startswith("fragment-")}),
    )
    internal = len(specs) - translations - rotations
    path = (
        f"coordinates={len(specs)} torsions={torsions} rings={rings} "
        f"pose_blocks={pose_blocks}",
    )
    if pose_blocks:
        coordinate_mode = (
            COORDINATE_MODE_INTERMOLECULAR_RIGID
            if internal == 0
            else COORDINATE_MODE_MIXED
        )
        stages: tuple[str, ...] = ()
    elif rings and torsions:
        # Ring puckering is intentionally a second, more expensive stage.
        coordinate_mode = COORDINATE_MODE_INTRAMOLECULAR_STAGED
        stages = (
            COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,
            COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,
        )
    elif rings:
        coordinate_mode = COORDINATE_MODE_INTRAMOLECULAR_PUCKERING
        stages = (COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,)
    elif torsions:
        coordinate_mode = COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL
        stages = (COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,)
    else:
        coordinate_mode = "fixed"
        stages = ()
    if pose_blocks:
        family = "intermolecular"
        if pose_blocks == 1 and internal == 0:
            profile, population, generations, islands = "single-pose", 24, 40, 2
        elif pose_blocks <= 2 and internal <= 4:
            profile, population, generations, islands = "coupled-pose", 32, 50, 2
        else:
            profile, population, generations, islands = "multi-pose", 32, 60, 3
    elif rings:
        family = "ring"
        if rings <= 2 and torsions == 0:
            profile, population, generations, islands = "isolated-ring", 24, 40, 2
        elif internal <= 7:
            profile, population, generations, islands = "ring-flexible", 24, 60, 2
        else:
            profile, population, generations, islands = "ring-flexible-large", 32, 60, 2
    else:
        family = "torsional"
        dimension = max(torsions, len(specs))
        if dimension <= 3:
            profile, population, generations, islands = "torsional-small", 24, 30, 2
        elif dimension <= 6:
            profile, population, generations, islands = "torsional-medium", 24, 60, 2
        elif dimension <= 10:
            profile, population, generations, islands = "torsional-large", 32, 60, 2
        else:
            profile, population, generations, islands = "torsional-very-large", 40, 70, 3
    if objective_count >= 3:
        population = max(population, 32)
    offspring = max(1, population - max(1, round(0.25 * population)))
    return GeneticSearchPreset(
        profile=profile,
        family=family,
        population_size=population,
        offspring_size=offspring,
        generations=generations,
        islands=islands,
        migration_interval=10,
        migration_size=min(4, max(2, population // 12)),
        decision_path=path,
        coordinate_mode=coordinate_mode,
        stages=stages,
    )


def coordinate_mode_from_specs(
    specs: Sequence[GeneticCoordinateSpec],
) -> tuple[str, tuple[str, ...]]:
    """Return the physical search mode and its optional staged sequence.

    Torsions and ring puckering are separate coordinate families.  When both
    occur, the contract explicitly requests torsional exploration followed by
    a puckering refinement, rather than silently making one high-dimensional
    mixed search.  Fragment poses are classified as rigid intermolecular
    searches when no internal coordinate is active.
    """

    families = {spec.family for spec in specs}
    has_pose = bool(families & {"fragment-translation", "fragment-rotation"})
    has_torsion = "torsion" in families
    has_ring = "ring" in families
    has_internal = has_torsion or has_ring or bool(
        families & {"normal-mode", "cartesian", "internal"}
    )
    if has_pose:
        return (
            COORDINATE_MODE_INTERMOLECULAR_RIGID
            if not has_internal
            else COORDINATE_MODE_MIXED,
            (),
        )
    if has_torsion and has_ring:
        return (
            COORDINATE_MODE_INTRAMOLECULAR_STAGED,
            (
                COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,
                COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,
            ),
        )
    if has_ring:
        return COORDINATE_MODE_INTRAMOLECULAR_PUCKERING, (
            COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,
        )
    if has_torsion:
        return COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL, (
            COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,
        )
    return "fixed", ()


def latin_hypercube_population(
    count: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a stratified population in the supplied physical bounds."""

    width = len(bounds)
    unit = np.empty((count, width), dtype=float)
    for dimension in range(width):
        unit[:, dimension] = (rng.permutation(count) + rng.random(count)) / count
    return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


def maximin_population(
    count: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
    *,
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
    pool_factor: int = 20,
) -> np.ndarray:
    """Greedily select a space-filling population under the mixed genome metric."""

    pool = latin_hypercube_population(max(count, count * pool_factor), bounds, rng)
    pool = apply_haar_rotation_blocks(pool, bounds, rotation_blocks, rng)
    selected = [int(rng.integers(0, len(pool)))]
    minimum_distance = np.full(len(pool), np.inf)
    while len(selected) < count:
        distance = _scaled_distance(
            pool,
            pool[selected[-1]],
            bounds,
            periodic_indices,
            rotation_blocks,
        )
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[selected] = -1.0
        selected.append(int(np.argmax(minimum_distance)))
    return pool[selected]


def site_guided_population(
    candidates: np.ndarray,
    guidance_scores: Sequence[float],
    count: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
    *,
    guided_fraction: float = 0.75,
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
) -> np.ndarray:
    """Select chemistry-guided seeds while retaining an exploratory fraction.

    Candidate generation and chemical-site perception remain with their owner
    components. SENTINEL consumes only active-variable values and normalized
    proposal-prior scores; those scores never enter the physical energy,
    feasibility constraint, or Pareto objectives.
    """

    pool = np.asarray(candidates, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    scores = np.asarray(guidance_scores, dtype=float).reshape(-1)
    population_count = int(count)
    fraction = float(guided_fraction)
    if (
        pool.ndim != 2
        or pool.shape[1] != len(limits)
        or len(pool) != len(scores)
        or population_count < 2
        or len(pool) < population_count
        or np.any(~np.isfinite(pool))
        or np.any(pool < limits[:, 0])
        or np.any(pool > limits[:, 1])
        or np.any(~np.isfinite(scores))
        or np.any(scores < 0.0)
        or np.any(scores > 1.0)
        or not 0.0 <= fraction <= 1.0
    ):
        raise ValueError("invalid site-guided genetic candidate pool")

    guided_count = min(
        population_count,
        max(0, int(round(fraction * population_count))),
    )
    selected: list[int] = []
    available = np.ones(len(pool), dtype=bool)
    minimum_distance = np.full(len(pool), np.inf)

    if guided_count:
        maximum = float(np.max(scores))
        tied = np.flatnonzero(np.isclose(scores, maximum, rtol=0.0, atol=1.0e-15))
        first = int(tied[int(rng.integers(0, len(tied)))])
        selected.append(first)
        available[first] = False
        while len(selected) < guided_count:
            distance = _scaled_distance(
                pool,
                pool[selected[-1]],
                limits,
                periodic_indices,
                rotation_blocks,
            )
            minimum_distance = np.minimum(minimum_distance, distance)
            diversity = minimum_distance / max(
                float(np.max(minimum_distance[available])),
                1.0e-15,
            )
            utility = scores * (0.25 + 0.75 * diversity)
            utility[~available] = -1.0
            chosen = int(np.argmax(utility))
            selected.append(chosen)
            available[chosen] = False

    while len(selected) < population_count:
        if selected:
            distance = _scaled_distance(
                pool,
                pool[selected[-1]],
                limits,
                periodic_indices,
                rotation_blocks,
            )
            minimum_distance = np.minimum(minimum_distance, distance)
            utility = minimum_distance.copy()
            utility[~available] = -1.0
            chosen = int(np.argmax(utility))
        else:
            chosen = int(rng.choice(np.flatnonzero(available)))
        selected.append(chosen)
        available[chosen] = False

    return pool[selected]


def orientation_stratified_population(
    candidates: np.ndarray,
    orientation_signatures: Sequence[object],
    guidance_scores: Sequence[float],
    count: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
    *,
    guided_fraction: float = 0.75,
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
) -> np.ndarray:
    """Select a soft, basin-stratified initial population.

    At most the guided fraction is reserved for declared interaction basins.
    One high-quality representative per basin is considered before additional
    guided candidates.  Remaining slots are filled only by mixed-coordinate
    maximin diversity, preserving an unguided exploration channel.  Basin
    labels affect neither energy nor feasibility.
    """

    pool = np.asarray(candidates, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    scores = np.asarray(guidance_scores, dtype=float).reshape(-1)
    signatures = tuple(_canonical_signature(value) for value in orientation_signatures)
    population_count = int(count)
    fraction = float(guided_fraction)
    if (
        pool.ndim != 2
        or pool.shape[1] != len(limits)
        or len(pool) != len(scores)
        or len(pool) != len(signatures)
        or population_count < 2
        or len(pool) < population_count
        or np.any(~np.isfinite(pool))
        or np.any(pool < limits[:, 0])
        or np.any(pool > limits[:, 1])
        or np.any(~np.isfinite(scores))
        or np.any(scores < 0.0)
        or np.any(scores > 1.0)
        or not 0.0 <= fraction <= 1.0
    ):
        raise ValueError("invalid orientation-stratified genetic candidate pool")

    guided_count = min(
        population_count,
        max(0, int(round(fraction * population_count))),
    )
    selected: list[int] = []
    available = np.ones(len(pool), dtype=bool)
    minimum_distance = np.full(len(pool), np.inf)

    groups: dict[object, list[int]] = {}
    for index, signature in enumerate(signatures):
        if signature not in {"", "inactive", "unassigned", "no-fragments"}:
            groups.setdefault(signature, []).append(index)
    basin_representatives = [
        max(indices, key=lambda index: (scores[index], -index))
        for _signature, indices in sorted(groups.items(), key=lambda item: repr(item[0]))
    ]
    basin_representatives.sort(key=lambda index: (-scores[index], repr(signatures[index]), index))
    if len(basin_representatives) > guided_count:
        # When basins outnumber guided slots, retain geometry diversity rather
        # than privileging lexicographic labels after the best-scoring seed.
        chosen = [basin_representatives[0]]
        remaining = set(basin_representatives[1:])
        representative_indices = np.asarray(basin_representatives, dtype=int)
        representative_position = {
            index: position
            for position, index in enumerate(basin_representatives)
        }
        minimum_representative_distance = np.full(
            len(basin_representatives), np.inf, dtype=float
        )
        while len(chosen) < guided_count and remaining:
            distance = _scaled_distance(
                pool[representative_indices],
                pool[chosen[-1]],
                limits,
                periodic_indices,
                rotation_blocks,
            )
            minimum_representative_distance = np.minimum(
                minimum_representative_distance, distance
            )
            candidate = max(
                remaining,
                key=lambda index: (
                    float(
                        minimum_representative_distance[
                            representative_position[index]
                        ]
                    ),
                    scores[index],
                    -index,
                ),
            )
            chosen.append(candidate)
            remaining.remove(candidate)
        basin_representatives = chosen
    for index in basin_representatives:
        selected.append(index)
        available[index] = False

    while len(selected) < guided_count:
        if selected:
            distance = _scaled_distance(
                pool,
                pool[selected[-1]],
                limits,
                periodic_indices,
                rotation_blocks,
            )
            minimum_distance = np.minimum(minimum_distance, distance)
            maximum = max(float(np.max(minimum_distance[available])), 1.0e-15)
            diversity = minimum_distance / maximum
            represented = {signatures[index] for index in selected}
            novelty = np.asarray(
                [0.0 if signature in represented else 1.0 for signature in signatures]
            )
            utility = scores * (0.20 + 0.55 * diversity + 0.25 * novelty)
            utility[~available] = -1.0
            chosen = int(np.argmax(utility))
        else:
            chosen = int(np.argmax(scores))
        selected.append(chosen)
        available[chosen] = False

    while len(selected) < population_count:
        if selected:
            distance = _scaled_distance(
                pool,
                pool[selected[-1]],
                limits,
                periodic_indices,
                rotation_blocks,
            )
            minimum_distance = np.minimum(minimum_distance, distance)
            utility = minimum_distance.copy()
            utility[~available] = -1.0
            chosen = int(np.argmax(utility))
        else:
            chosen = int(rng.choice(np.flatnonzero(available)))
        selected.append(chosen)
        available[chosen] = False
    return pool[selected]


def incremental_block_population(
    previous_population: np.ndarray,
    added_block_candidates: np.ndarray,
    independent_population: np.ndarray,
    count: int,
    rng: np.random.Generator,
    *,
    inherited_fraction: float = 0.50,
) -> np.ndarray:
    """Seed a larger genome without pretending that its optimum must be nested.

    A declared fraction of the returned population copies one complete genome
    from the smaller-composition search and appends one or more candidate
    blocks. The
    remaining members come from an independently generated population at the
    larger composition. Thus the GA can follow ``n -> n + 1`` solvent
    lineages, but it can still discover shell reorganizations that are not
    descendants of the smaller cluster.
    """

    previous = np.asarray(previous_population, dtype=float)
    additions = np.asarray(added_block_candidates, dtype=float)
    independent = np.asarray(independent_population, dtype=float)
    population_count = int(count)
    fraction = float(inherited_fraction)
    if (
        previous.ndim != 2
        or additions.ndim != 2
        or independent.ndim != 2
        or previous.shape[1] + additions.shape[1] != independent.shape[1]
        or not len(previous)
        or not len(additions)
        or population_count < 2
        or len(independent) < population_count
        or not 0.0 <= fraction <= 1.0
        or np.any(~np.isfinite(previous))
        or np.any(~np.isfinite(additions))
        or np.any(~np.isfinite(independent))
    ):
        raise ValueError("invalid incremental genetic population")

    inherited_count = min(
        population_count,
        max(0, int(round(fraction * population_count))),
    )
    if inherited_count:
        parent_indices = rng.choice(
            len(previous),
            size=inherited_count,
            replace=inherited_count > len(previous),
        )
        addition_indices = rng.choice(
            len(additions),
            size=inherited_count,
            replace=inherited_count > len(additions),
        )
        inherited = np.hstack(
            (previous[parent_indices], additions[addition_indices])
        )
    else:
        inherited = np.empty((0, independent.shape[1]), dtype=float)
    exploratory = independent[: population_count - inherited_count].copy()
    population = np.vstack((inherited, exploratory))
    return population[rng.permutation(population_count)]


def _canonical_signature(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _canonical_signature(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, np.ndarray):
        return _canonical_signature(value.tolist())
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_canonical_signature(item) for item in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return repr(value)


def mixed_sbx_child(
    first: np.ndarray,
    second: np.ndarray,
    bounds: np.ndarray,
    rng: np.random.Generator,
    *,
    periodic_periods: Mapping[int, float],
    rotation_blocks: Sequence[Sequence[int]] = (),
    eta: float = 15.0,
) -> np.ndarray:
    """Apply simulated-binary crossover to bounded and circular coordinates."""

    child = np.empty_like(first, dtype=float)
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        low, high = bounds[index]
        if index in periodic_periods:
            period = periodic_periods[index]
            delta = (right - left + 0.5 * period) % period - 0.5 * period
            relative = _bounded_sbx_scalar(0.0, delta, -0.5 * period, 0.5 * period, eta, rng)
            child[index] = low + (left + relative - low) % period
        else:
            child[index] = _bounded_sbx_scalar(left, right, low, high, eta, rng)
    for block in rotation_blocks:
        indices = tuple(int(index) for index in block)
        child[list(indices)] = slerp_rotation_vectors(
            first[list(indices)],
            second[list(indices)],
            float(rng.random()),
        )
    return child


def apply_haar_rotation_blocks(
    population: np.ndarray,
    bounds: np.ndarray,
    rotation_blocks: Sequence[Sequence[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace SO(3) blocks by unbiased Haar rotations inside their charts."""

    result = np.asarray(population, dtype=float).copy()
    for block in rotation_blocks:
        indices = tuple(int(index) for index in block)
        accepted = 0
        attempts = 0
        while accepted < len(result) and attempts < 200 * len(result):
            quaternion = rng.normal(size=4)
            quaternion /= np.linalg.norm(quaternion)
            if quaternion[0] < 0.0:
                quaternion *= -1.0
            vector = _rotation_vector_from_quaternion(quaternion)
            attempts += 1
            if np.all(vector >= bounds[list(indices), 0]) and np.all(
                vector <= bounds[list(indices), 1]
            ):
                result[accepted, list(indices)] = vector
                accepted += 1
        if accepted < len(result):
            # Narrow user charts are sampled locally and remain explicit in
            # provenance; rejection never loops indefinitely.
            result[accepted:, list(indices)] = rng.uniform(
                bounds[list(indices), 0],
                bounds[list(indices), 1],
                size=(len(result) - accepted, 3),
            )
    return result


def slerp_rotation_vectors(
    first: Sequence[float],
    second: Sequence[float],
    fraction: float,
) -> np.ndarray:
    """Interpolate two exponential-map rotations on the shortest SO(3) arc."""

    left = _quaternion_from_rotation_vector(np.asarray(first, dtype=float))
    right = _quaternion_from_rotation_vector(np.asarray(second, dtype=float))
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right = -right
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 1.0 - 1.0e-10:
        quaternion = left + float(fraction) * (right - left)
        quaternion /= np.linalg.norm(quaternion)
    else:
        angle = float(np.arccos(dot))
        denominator = np.sin(angle)
        quaternion = (
            np.sin((1.0 - fraction) * angle) / denominator * left
            + np.sin(fraction * angle) / denominator * right
        )
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return _rotation_vector_from_quaternion(quaternion)


def oscillating_operator_probabilities(
    generation: int,
    generations: int,
    *,
    mutation_weight: float,
    crossover_weight: float,
    mutation_amplitude: float = 0.0,
    crossover_amplitude: float = 0.0,
    oscillations: int = 2,
) -> tuple[float, float]:
    """Return normalized counter-phase mutation/crossover probabilities."""

    phase = np.pi * int(oscillations) * generation / max(1, generations - 1)
    sine = float(np.sin(phase))
    mutation = max(0.0, mutation_weight + mutation_amplitude * sine)
    crossover = max(0.0, crossover_weight - crossover_amplitude * sine)
    total = mutation + crossover
    if total <= 0.0:
        raise ValueError("genetic operator schedule has zero total weight")
    return mutation / total, crossover / total


def repair_genome(
    values: np.ndarray,
    bounds: np.ndarray,
    periodic_periods: Mapping[int, float],
) -> np.ndarray:
    """Wrap periodic coordinates and reflect bounded ones without edge pile-up."""

    result = np.asarray(values, dtype=float).copy()
    for index, (low, high) in enumerate(bounds):
        if index in periodic_periods:
            result[index] = low + (result[index] - low) % periodic_periods[index]
        else:
            width = high - low
            folded = (result[index] - low) % (2.0 * width)
            result[index] = low + (folded if folded <= width else 2.0 * width - folded)
    return result


def population_diversity(
    population: np.ndarray,
    bounds: np.ndarray,
    periodic_indices: Sequence[int],
    rotation_blocks: Sequence[Sequence[int]] = (),
) -> float:
    """RMS pair separation in a dimensionless mixed-coordinate metric."""

    values = np.asarray(population, dtype=float)
    if len(values) < 2:
        return 0.0
    spans = np.asarray(bounds, dtype=float)[:, 1] - np.asarray(
        bounds, dtype=float
    )[:, 0]
    rotation_indices = {
        int(index) for block in rotation_blocks for index in block
    }
    periodic_set = {int(index) for index in periodic_indices}
    ordinary = [
        index for index in range(values.shape[1])
        if index not in rotation_indices
    ]
    component_count = len(ordinary)
    pair_count = len(values) * (len(values) - 1) // 2
    squared_sum = 0.0

    # For ordinary non-periodic coordinates, the sum over all unordered
    # squared pair separations has an exact O(ND) form.  Periodic and
    # rotational components need pair matrices, but never an N x N x D
    # tensor, keeping the shared diagnostic memory-bounded in dimension.
    linear = [index for index in ordinary if index not in periodic_set]
    if linear:
        scaled = values[:, linear] / spans[linear]
        squared_sum += float(
            np.sum(
                len(values) * np.sum(scaled * scaled, axis=0)
                - np.sum(scaled, axis=0) ** 2
            )
        )
    pairs = np.triu_indices(len(values), k=1)
    for index in ordinary:
        if index not in periodic_set:
            continue
        scaled = values[:, index] / spans[index]
        delta = scaled[:, None] - scaled[None, :]
        delta = (delta + 0.5) % 1.0 - 0.5
        squared_sum += float(np.sum(delta[pairs] ** 2))

    for block in rotation_blocks:
        indices = [int(index) for index in block]
        vectors = values[:, indices]
        angles = np.linalg.norm(vectors, axis=1)
        quaternions = np.empty((len(values), 4), dtype=float)
        small = angles <= 1.0e-12
        quaternions[small, 0] = 1.0
        quaternions[small, 1:] = 0.5 * vectors[small]
        regular = ~small
        half_angles = 0.5 * angles[regular]
        quaternions[regular, 0] = np.cos(half_angles)
        quaternions[regular, 1:] = (
            np.sin(half_angles)[:, None]
            * vectors[regular]
            / angles[regular, None]
        )
        dot = np.clip(np.abs(quaternions @ quaternions.T), 0.0, 1.0)
        angular = 2.0 * np.arccos(dot[pairs]) / np.pi
        squared_sum += float(np.sum(angular * angular))
        component_count += 1
    if component_count == 0:
        return 0.0
    return float(np.sqrt(squared_sum / (pair_count * component_count)))


def _scaled_distance(
    population: np.ndarray,
    point: np.ndarray,
    bounds: np.ndarray,
    periodic_indices: Sequence[int],
    rotation_blocks: Sequence[Sequence[int]] = (),
) -> np.ndarray:
    difference = (population - point) / (bounds[:, 1] - bounds[:, 0])
    rotation_indices = {
        int(index) for block in rotation_blocks for index in block
    }
    for index in periodic_indices:
        difference[:, index] = (difference[:, index] + 0.5) % 1.0 - 0.5
    components = [
        difference[:, index : index + 1]
        for index in range(difference.shape[1])
        if index not in rotation_indices
    ]
    for block in rotation_blocks:
        indices = [int(index) for index in block]
        reference = _quaternion_from_rotation_vector(point[indices])
        quaternions = np.asarray(
            [
                _quaternion_from_rotation_vector(vector)
                for vector in population[:, indices]
            ]
        )
        dot = np.clip(np.abs(quaternions @ reference), 0.0, 1.0)
        components.append((2.0 * np.arccos(dot) / np.pi)[:, None])
    metric = np.column_stack(components)
    return np.sqrt(np.mean(metric * metric, axis=1))


def _bounded_sbx_scalar(
    first: float,
    second: float,
    lower: float,
    upper: float,
    eta: float,
    rng: np.random.Generator,
) -> float:
    if first > second:
        first, second = second, first
    if abs(second - first) <= 1.0e-14:
        return 0.5 * (first + second)
    draw = float(rng.random())
    beta = 1.0 + 2.0 * (first - lower) / (second - first)
    alpha = 2.0 - beta ** (-(eta + 1.0))
    beta_q = (
        (draw * alpha) ** (1.0 / (eta + 1.0))
        if draw <= 1.0 / alpha
        else (1.0 / (2.0 - draw * alpha)) ** (1.0 / (eta + 1.0))
    )
    child_one = 0.5 * ((first + second) - beta_q * (second - first))
    beta = 1.0 + 2.0 * (upper - second) / (second - first)
    alpha = 2.0 - beta ** (-(eta + 1.0))
    beta_q = (
        (draw * alpha) ** (1.0 / (eta + 1.0))
        if draw <= 1.0 / alpha
        else (1.0 / (2.0 - draw * alpha)) ** (1.0 / (eta + 1.0))
    )
    child_two = 0.5 * ((first + second) + beta_q * (second - first))
    return float(np.clip(child_one if rng.random() < 0.5 else child_two, lower, upper))


def _quaternion_from_rotation_vector(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle <= 1.0e-12:
        return np.asarray((1.0, 0.5 * vector[0], 0.5 * vector[1], 0.5 * vector[2]))
    return np.concatenate(
        (
            np.asarray((np.cos(0.5 * angle),)),
            np.sin(0.5 * angle) * vector / angle,
        )
    )


def _rotation_vector_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=float)
    value /= np.linalg.norm(value)
    scalar = float(np.clip(value[0], -1.0, 1.0))
    sine = float(np.linalg.norm(value[1:]))
    if sine <= 1.0e-12:
        return 2.0 * value[1:]
    angle = 2.0 * float(np.arctan2(sine, scalar))
    return angle * value[1:] / sine
