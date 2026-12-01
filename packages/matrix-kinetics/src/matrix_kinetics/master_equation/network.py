"""Sparse conservative/open chemical master equations in E or (E,J).

Columns are source states; M[target, source] is a rate in s-1. A reservoir
source is specified separately from the linear generator. Bimolecular reagent
depletion requires an outer concentration model, not this linear equation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .states import StateMeasure, equilibrium_population, rates_from_crp


@dataclass(frozen=True)
class StationaryFlux:
    population: np.ndarray
    sink_flux: dict[str, float]
    source_total: float
    relative_residual: float
    active_states: int | None = None
    representation: str = "direct population"
    thermal_population: np.ndarray | None = None
    nonequilibrium_population: np.ndarray | None = None


@dataclass(frozen=True)
class ChemicalMasterEquation:
    blocks: tuple[StateMeasure, ...]
    generator: csc_matrix
    sink_rates: dict[str, np.ndarray]
    temperature_K: float

    @property
    def size(self):
        return self.generator.shape[0]

    def diagnostics(self):
        equilibrium = equilibrium_population(self.blocks, self.temperature_K)
        diagonal = self.generator.diagonal()
        transfer = self.generator - diags(diagonal)
        sink_total = sum(self.sink_rates.values(), np.zeros(self.size))
        conservation = np.asarray(self.generator.sum(axis=0)).ravel() + sink_total
        scale = max(float(np.max(-diagonal)), np.finfo(float).tiny)
        flux = transfer @ diags(equilibrium)
        defect = flux - flux.T
        flux_scale = max(float(np.max(np.abs(flux.data), initial=0)), np.finfo(float).tiny)
        return dict(
            states=self.size,
            nonzeros=self.generator.nnz,
            minimum_transfer_rate=float(np.min(transfer.data, initial=0)),
            conservation_relative=float(np.max(np.abs(conservation)) / scale),
            detailed_balance_relative=float(np.max(np.abs(defect.data), initial=0) / flux_scale),
            closed=not bool(np.any(sink_total)),
        )

    def stationary(self, source):
        """Solve an open injected network; report physically resolved sink fluxes.

        Every connected transient component must have an exit. No diagonal
        regularization or clipping of a failed population is performed.
        """
        source = _nonnegative(source, self.size, "source")
        if not np.any(source):
            raise ValueError("a nonzero source is required")
        graph = self.generator - diags(self.generator.diagonal())
        active = _reachable_states(graph, source)
        graph = graph[active][:, active]
        graph.eliminate_zeros()
        components, labels = connected_components(graph, directed=True, connection="strong")
        sinks = sum(self.sink_rates.values(), np.zeros(self.size))[active]
        # Every terminal strongly connected component needs a sink.
        if components == 1:
            nonterminal = set()
        else:
            edges = graph.tocoo()
            nonterminal = set(labels[edges.col[labels[edges.row] != labels[edges.col]]])
        for component in range(components):
            if component not in nonterminal and not np.any(sinks[labels == component] > 0):
                raise ValueError("stationary problem contains a non-decaying closed component")
        population = np.zeros(self.size)
        matrix = self.generator[active][:, active]
        from .reversible import reversible_dense_factor
        # Sparse direct solution has less overhead for tiny problems and
        # preserves the established exact scalar/subset solutions.
        factor = None
        if len(active) >= 128:
            weights = equilibrium_population(self.blocks, self.temperature_K)[active]
            factor = reversible_dense_factor(matrix, weights)
        if factor is None:
            population[active] = spsolve(-matrix, source[active])
        else:
            population[active] = factor.solve_population(source[active])
            if not np.all(np.isfinite(population)) or np.any(population < 0):
                population[active] = spsolve(-matrix, source[active])
        if not np.all(np.isfinite(population)) or np.any(population < 0):
            raise FloatingPointError("stationary population is nonfinite or negative")
        residual = float(
            np.linalg.norm(self.generator @ population + source, ord=1) / np.sum(source)
        )
        if factor is not None and (not np.isfinite(residual) or residual > 1e-8):
            # Preserve the generic solver when reversible factorization cannot
            # satisfy the ORIGINAL operator at this precision.
            population[active] = spsolve(-matrix, source[active])
            residual = float(np.linalg.norm(self.generator @ population + source, 1) / source.sum())
        if not np.all(np.isfinite(population)) or np.any(population < 0):
            raise FloatingPointError("stationary population is nonfinite or negative")
        if not np.isfinite(residual) or residual > 1e-8:
            raise FloatingPointError(f"stationary relative residual {residual:g} exceeds 1e-8")
        return StationaryFlux(
            population,
            {name: float(rates @ population) for name, rates in self.sink_rates.items()},
            float(np.sum(source)),
            residual,
            len(active),
        )

    def propagate(self, initial, times_s, *, source=None, method="auto"):
        """Common population propagation and integrated named product yields.

        Optional constant injection is explicit. Resolved energy/photon
        counters are available through the same core's evolve interface.
        """
        from .dynamics import evolve

        trajectory = evolve(self, initial, times_s, source=source, method=method)
        return trajectory.populations, {
            name: trajectory.integrated_observables[name][:, 0] for name in self.sink_rates
        }


def _nonnegative(values, size, name):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must contain {size} nonnegative finite values")
    return values


def _reachable_states(graph, source):
    """States reachable from injection; unpopulated disconnected classes stay zero."""
    graph = graph.tocsc()
    if np.all(source > 0):
        return np.arange(graph.shape[0])
    seen = np.zeros(graph.shape[0], bool)
    stack = np.flatnonzero(source > 0).tolist()
    seen[stack] = True
    while stack:
        column = stack.pop()
        for position in range(graph.indptr[column], graph.indptr[column + 1]):
            target = graph.indices[position]
            if graph.data[position] > 0 and not seen[target]:
                seen[target] = True
                stack.append(target)
    return np.flatnonzero(seen)


class MasterEquationBuilder:
    """Assemble providers without assuming all chemical channels are reversible.

    Chemical grain maps must coincide in both energy interval and J. Energy
    interpolation between incompatible grids is intentionally not implicit.
    """

    def __init__(self, blocks, temperature_K):
        self.blocks = tuple(blocks)
        self.population = equilibrium_population(self.blocks, temperature_K)
        if len({b.well for b in self.blocks}) != len(self.blocks):
            raise ValueError("unique well identifiers required")
        if len({b.j is None for b in self.blocks}) != 1:
            raise ValueError("cannot mix J-resolved and J-summed state measures")
        self.temperature_K = temperature_K
        self.offsets = np.r_[0, np.cumsum([b.size for b in self.blocks])]
        self.lookup = {b.well: i for i, b in enumerate(self.blocks)}
        self.rows, self.columns, self.values = [], [], []
        self._transfer_chunks = []
        self.sinks = {}

    @property
    def size(self):
        return int(self.offsets[-1])

    def _block(self, well):
        index = self.lookup[well]
        return self.blocks[index], int(self.offsets[index])

    def _transfer(self, source, target, rates):
        rates = _nonnegative(rates, len(source), "transfer rates")
        active = rates > 0
        if np.any(active):
            self._transfer_chunks.append((np.asarray(target)[active],
                                          np.asarray(source)[active], rates[active]))

    def add_isomerization(self, first, second, first_indices, second_indices, crp, *, degeneracy=1):
        """Use one CRP for both directions; conservation and reciprocity follow."""
        if first == second:
            raise ValueError("isomerization requires two distinct wells")
        a, offset_a = self._block(first)
        b, offset_b = self._block(second)
        ia, ib = np.asarray(first_indices), np.asarray(second_indices)
        if (
            ia.ndim != 1
            or ib.shape != ia.shape
            or ia.size == 0
            or ia.dtype.kind not in "iu"
            or ib.dtype.kind not in "iu"
            or np.any(ia < 0)
            or np.any(ia >= a.size)
            or np.any(ib < 0)
            or np.any(ib >= b.size)
            or len(np.unique(ia)) != len(ia)
            or len(np.unique(ib)) != len(ib)
        ):
            raise ValueError("one-to-one valid grain indices required")
        if (
            not np.allclose(a.energy_cm[ia], b.energy_cm[ib], rtol=0, atol=1e-10)
            or not np.allclose(a.width_cm[ia], b.width_cm[ib], rtol=0, atol=1e-10)
            or (a.j is not None and not np.array_equal(a.j[ia], b.j[ib]))
        ):
            raise ValueError("reaction requires matching absolute energy grains and J")

        # Build restricted measures to preserve one owner for CRP normalization.
        def selected(block, indices):
            return StateMeasure(
                block.well,
                block.energy_cm[indices],
                block.width_cm[indices],
                block.log_counts[indices],
                block.reference,
                block.sectors,
                None if block.j is None else block.j[indices],
                kind=block.kind,
            )

        self._transfer(
            ia + offset_a,
            ib + offset_b,
            rates_from_crp(selected(a, ia), crp, degeneracy=degeneracy),
        )
        self._transfer(
            ib + offset_b,
            ia + offset_a,
            rates_from_crp(selected(b, ib), crp, degeneracy=degeneracy),
        )
        return self

    def add_sink(self, well, name, rates_s1):
        block, offset = self._block(well)
        rates = _nonnegative(rates_s1, block.size, "sink rates")
        if not name:
            raise ValueError("a product/reservoir name is required")
        self.sinks.setdefault(name, np.zeros(self.size))[offset : offset + block.size] += rates
        return self

    def add_directed_transitions(
        self, source_well, target_well, source_indices, target_indices, rates_s1
    ):
        """Add supplied directed transitions, including nonequilibrium radiation.

        Rates include the specified physical driving field or reservoir. No
        reverse rates or thermal balance are inferred for a directed process.
        Population transfer remains exactly conservative by construction.
        """
        source, source_offset = self._block(source_well)
        target, target_offset = self._block(target_well)
        a, b = np.asarray(source_indices), np.asarray(target_indices)
        if (
            a.ndim != 1
            or not a.size
            or b.shape != a.shape
            or a.dtype.kind not in "iu"
            or b.dtype.kind not in "iu"
            or np.any(a < 0)
            or np.any(a >= source.size)
            or np.any(b < 0)
            or np.any(b >= target.size)
            or (source_well == target_well and np.any(a == b))
        ):
            raise ValueError("valid distinct directed transition endpoints required")
        self._transfer(a + source_offset, b + target_offset, rates_s1)
        return self

    def add_thermal_pairs(self, well, lower, upper, downward_rates_s1):
        """Add a qualified collision kernel; reverse rates obey thermal balance.

        The supplied per-pair rates already include bath number density.
        Pairs can change E and J, enabling full E,J transfer. No tails or
        angular couplings are invented/truncated by the assembler.
        """
        block, offset = self._block(well)
        lower, upper = np.asarray(lower), np.asarray(upper)
        if (
            lower.ndim != 1
            or upper.shape != lower.shape
            or not lower.size
            or lower.dtype.kind not in "iu"
            or upper.dtype.kind not in "iu"
            or np.any(lower < 0)
            or np.any(upper >= block.size)
            or np.any(upper < 0)
            or np.any(lower >= block.size)
            or np.any(lower == upper)
            or np.any(block.energy_cm[lower] > block.energy_cm[upper])
        ):
            raise ValueError("valid distinct energy-ordered collision pairs required")
        down = _nonnegative(downward_rates_s1, lower.size, "downward rates")
        log_pi = block.thermal_log_weights(self.temperature_K)
        up = np.zeros_like(down)
        positive = down > 0
        with np.errstate(over="raise", invalid="raise"):
            up[positive] = np.exp(
                np.log(down[positive]) + log_pi[upper[positive]] - log_pi[lower[positive]]
            )
        self._transfer(upper + offset, lower + offset, down)
        self._transfer(lower + offset, upper + offset, up)
        return self

    def build(self):
        rows = np.concatenate([np.asarray(self.rows, dtype=np.int64),
                               *[r for r, _, _ in self._transfer_chunks]])
        columns = np.concatenate([np.asarray(self.columns, dtype=np.int64),
                                  *[c for _, c, _ in self._transfer_chunks]])
        values = np.concatenate([np.asarray(self.values, dtype=float),
                                 *[v for _, _, v in self._transfer_chunks]])
        transfer = coo_matrix(
            (values, (rows, columns)), shape=(self.size, self.size)
        ).tocsc()
        sinks = {key: value.copy() for key, value in self.sinks.items()}
        loss = np.asarray(transfer.sum(axis=0)).ravel() + sum(sinks.values(), np.zeros(self.size))
        generator = transfer - diags(loss, format="csc")
        if not np.all(np.isfinite(generator.data)):
            raise FloatingPointError("generator overflow")
        return ChemicalMasterEquation(self.blocks, generator, sinks, self.temperature_K)
