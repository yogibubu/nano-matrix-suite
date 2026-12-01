"""Count-preserving conformer grouping with an explicit population error bound."""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import logsumexp

from .network import ChemicalMasterEquation
from .states import StateMeasure


@dataclass(frozen=True)
class ConformerReduction:
    equation: ChemicalMasterEquation
    projection: object
    embedding: object
    leakage_norm_s1: float
    population_error_bound: float
    qualified: bool


def lump_conformers(equation, groups, *, observation_time_s, error_budget=0.01):
    """Aggregate equivalent energy/J grains across declared conformer families.

    R sums populations; L distributes them by microcanonical state counts.
    K=R M L preserves positivity, conservation and thermal detailed balance.
    For the stated initial preparation p(0)=L P(0), the L1 population error
    is bounded by t ||M L-L K||_1 for normalized initial population. This
    conservative bound does not imply arbitrary preparations equilibrate
    instantly, nor justify counting a torsional well both as DVR and conformer.
    """
    if (
        not np.isfinite(observation_time_s)
        or observation_time_s < 0
        or not np.isfinite(error_budget)
        or not 0 < error_budget < 1
    ):
        raise ValueError("finite nonnegative observation time and error budget in (0,1) required")
    names = [name for family in groups.values() for name in family]
    if len(names) != len(set(names)) or set(names) != {b.well for b in equation.blocks}:
        raise ValueError("conformer groups must partition all wells exactly once")
    lookup = {
        b.well: (b, sum(x.size for x in equation.blocks[:i])) for i, b in enumerate(equation.blocks)
    }
    rows, cols, embedding_weights, coarse_blocks = [], [], [], []
    coarse_offset = 0
    for label, family in groups.items():
        if not family or not label:
            raise ValueError("nonempty named conformer families required")
        buckets = {}
        first = lookup[family[0]][0]
        for name in family:
            block, offset = lookup[name]
            if (
                block.reference != first.reference
                or block.sectors != first.sectors
                or block.kind != first.kind
            ):
                raise ValueError("conformer state references and included sectors must agree")
            for i in range(block.size):
                key = (
                    block.energy_cm[i],
                    block.width_cm[i],
                    None if block.j is None else block.j[i],
                )
                buckets.setdefault(key, []).append((offset + i, block.log_counts[i]))
        energy, width, counts, angular = [], [], [], []
        for i, (key, members) in enumerate(sorted(buckets.items())):
            total = logsumexp([value for _, value in members])
            for index, value in members:
                rows.append(coarse_offset + i)
                cols.append(index)
                embedding_weights.append(np.exp(value - total))
            energy.append(key[0])
            width.append(key[1])
            counts.append(total)
            angular.append(key[2])
        coarse_blocks.append(
            StateMeasure(
                label,
                energy,
                width,
                counts,
                first.reference,
                first.sectors,
                None if first.j is None else angular,
                kind=first.kind,
            )
        )
        coarse_offset += len(buckets)
    projection = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(coarse_offset, equation.size)
    ).tocsc()
    embedding = coo_matrix(
        (embedding_weights, (cols, rows)), shape=(equation.size, coarse_offset)
    ).tocsc()
    # Materialize only a bounded number of coarse columns for matrix-free M.
    from scipy.sparse import issparse, csc_matrix

    if issparse(equation.generator):
        lifted = equation.generator @ embedding
    else:
        if coarse_offset > 512:
            raise ValueError("matrix-free grouping qualification limited to 512 coarse states")
        lifted = csc_matrix(equation.generator @ embedding.toarray())
    generator = (projection @ lifted).tocsc()
    defect = lifted - embedding @ generator
    leakage = float(np.max(np.asarray(abs(defect).sum(axis=0))))
    sinks = {
        name: np.asarray(rates @ embedding).ravel() for name, rates in equation.sink_rates.items()
    }
    coarse = ChemicalMasterEquation(tuple(coarse_blocks), generator, sinks, equation.temperature_K)
    bound = observation_time_s * leakage
    return ConformerReduction(coarse, projection, embedding, leakage, bound, bound <= error_budget)


@dataclass(frozen=True)
class AutomaticConformerReduction:
    groups: dict
    reduction: ConformerReduction
    candidate_evaluations: int
    search_complete: bool


def group_conformers(
    equation, *, observation_time_s, error_budget=0.01, maximum_candidates=256, minimum_groups=1
):
    """Greedy automatic merges under the same rigorous finite-time error bound.

    Every candidate is assessed against the original microscopic generator,
    so errors are not accumulated from successive approximations. Only
    qualified merges are accepted. This bounded policy seeks compression; it
    does not claim the globally optimal partition or the MESS grouping policy.
    """
    if (
        isinstance(maximum_candidates, bool)
        or not isinstance(maximum_candidates, int)
        or maximum_candidates < 1
        or isinstance(minimum_groups, bool)
        or not isinstance(minimum_groups, int)
        or not 1 <= minimum_groups <= len(equation.blocks)
    ):
        raise ValueError("positive finite search budget and feasible minimum group count required")
    families = [(block.well,) for block in equation.blocks]

    def named(groups):
        return {"+".join(family): family for family in groups}

    best = lump_conformers(
        equation, named(families), observation_time_s=observation_time_s, error_budget=error_budget
    )
    evaluated = 0
    complete = True
    while len(families) > minimum_groups:
        candidates = []
        for i in range(len(families) - 1):
            for j in range(i + 1, len(families)):
                if evaluated >= maximum_candidates:
                    complete = False
                    break
                grouped = [family for k, family in enumerate(families) if k not in (i, j)]
                grouped.append(tuple(sorted(families[i] + families[j])))
                grouped.sort()
                evaluated += 1
                try:
                    trial = lump_conformers(
                        equation,
                        named(grouped),
                        observation_time_s=observation_time_s,
                        error_budget=error_budget,
                    )
                except ValueError:
                    continue  # incompatible grain/statistical families cannot be merged
                if trial.qualified:
                    candidates.append((trial.population_error_bound, grouped, trial))
            if not complete:
                break
        if not candidates:
            break
        _, families, best = min(candidates, key=lambda item: (item[0], item[1]))
        if not complete:
            break
    return AutomaticConformerReduction(named(families), best, evaluated, complete)
