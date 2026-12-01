"""Reusable sparse constrained source responses on an explicit population grid.

One factorization serves all entrances. Population constraints have only one
entry per state. Intrawell transfers cancel analytically in well balances;
no collisional tail, state or chemical exit is discarded.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import bmat, coo_matrix, csc_matrix, issparse
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class SourceResponses:
    source_totals: np.ndarray
    well_fluxes: np.ndarray
    sink_fluxes: dict[str, np.ndarray]
    relative_residuals: np.ndarray
    responses: np.ndarray | None


class ConstrainedSourceSolver:
    """Factor an unchanged finite generator once, then solve batched sources.

    This returns the zero-frequency relaxation response with zero net
    population in each well. It does not compute decay eigenmodes.
    """

    def __init__(self, equation, *, ordering_cache=None):
        if not issparse(equation.generator):
            raise ValueError("an explicit sparse population generator is required")
        self.matrix = csc_matrix(equation.generator, copy=False)
        self.offsets = np.r_[0, np.cumsum([b.size for b in equation.blocks])]
        self.size = int(self.offsets[-1])
        self.wells = len(equation.blocks)
        if self.matrix.shape != (self.size, self.size):
            raise ValueError("generator and state measures differ")
        if not np.all(np.isfinite(self.matrix.data)):
            raise ValueError("finite generator required")
        self.sinks = equation.sink_rates
        self.labels = np.repeat(np.arange(self.wells), np.diff(self.offsets))
        self.probability = np.empty(self.size)
        for i, block in enumerate(equation.blocks):
            logs = block.thermal_log_weights(equation.temperature_K)
            p = np.exp(logs - np.max(logs))
            self.probability[self.offsets[i]:self.offsets[i+1]] = p / p.sum()
        R = coo_matrix((np.ones(self.size), (self.labels, np.arange(self.size))),
                       shape=(self.wells, self.size)).tocsc()
        self.embedding = R.T.multiply(self.probability[:, None]).tocsc()
        self.scale = float(np.max(-self.matrix.diagonal()))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("positive finite departure scale required")
        # Sum cross-well transfers and sinks, rather than subtracting fast
        # intrawell collision gains and losses in the population projection.
        edges = self.matrix.tocoo()
        cross = self.labels[edges.row] != self.labels[edges.col]
        target, source, rates = edges.row[cross], edges.col[cross], edges.data[cross]
        if np.any(rates < 0):
            raise ValueError("cross-well population transfers must be nonnegative")
        losses = sum(self.sinks.values(), np.zeros(self.size))
        self.population_operator = coo_matrix((np.r_[rates, -rates, -losses],
            (np.r_[self.labels[target], self.labels[source], self.labels],
             np.r_[source, source, np.arange(self.size)])),
            shape=(self.wells, self.size)).tocsr()
        augmented = bmat([[self.matrix / self.scale, self.embedding], [R, None]], format='csc')
        augmented.sort_indices()
        self.order = ordering_cache.get(augmented) if ordering_cache is not None else None
        if self.order is None:
            self.factor = splu(augmented, permc_spec="MMD_AT_PLUS_A")
            if ordering_cache is not None:
                ordering_cache.remember(augmented, self.factor)
        else:
            self.factor = splu(augmented[self.order,:][:,self.order], permc_spec="NATURAL")
        self.factor_storage_bytes = sum(a.nbytes for m in (self.factor.L, self.factor.U)
                                        for a in (m.data, m.indices, m.indptr))

    def _solve_factor(self, rhs):
        if self.order is None:
            return self.factor.solve(rhs)
        solution = np.empty_like(rhs)
        solution[self.order] = self.factor.solve(rhs[self.order])
        return solution

    def solve(self, sources, *, return_responses=False, residual_tolerance=1e-10):
        sources = np.asarray(sources, dtype=float)
        if sources.ndim == 1:
            sources = sources[:, None]
        if (sources.ndim != 2 or sources.shape[0] != self.size or not sources.shape[1]
                or not np.all(np.isfinite(sources)) or np.any(sources < 0)):
            raise ValueError("finite nonnegative sources matching the state grid required")
        totals = sources.sum(axis=0)
        if np.any(totals <= 0) or not np.all(np.isfinite(totals)):
            raise ValueError("each source must have a positive finite total")
        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
            raise ValueError("positive finite residual tolerance required")
        rhs = np.zeros((self.size + self.wells, sources.shape[1]), order='F')
        rhs[:self.size] = -sources / totals
        solved = self._solve_factor(rhs)
        residual_matrix = self.matrix
        residual_embedding = self.embedding
        wide_residual = False
        for refinement in range(3):
            normalized = solved[:self.size]
            error = residual_matrix @ normalized / self.scale + residual_embedding @ solved[self.size:] - rhs[:self.size]
            constraint = np.add.reduceat(normalized, self.offsets[:-1], axis=0)
            residual = np.sqrt(np.sum(error**2, axis=0) + np.sum(constraint**2, axis=0)) / np.linalg.norm(rhs, axis=0)
            if (np.any(residual > residual_tolerance) and not wide_residual
                    and np.finfo(np.longdouble).eps < np.finfo(float).eps):
                residual_matrix = self.matrix.astype(np.longdouble)
                residual_embedding = self.embedding.astype(np.longdouble)
                wide_residual = True
                error = residual_matrix @ normalized / self.scale + residual_embedding @ solved[self.size:] - rhs[:self.size]
                constraint = np.add.reduceat(normalized, self.offsets[:-1], axis=0, dtype=np.longdouble)
                residual = np.sqrt(np.sum(error**2, axis=0) + np.sum(constraint**2, axis=0)) / np.linalg.norm(rhs, axis=0)
            if np.all(residual <= residual_tolerance) or refinement == 2:
                break
            # Improve the original equations with the existing factorization.
            solved -= self._solve_factor(np.asarray(np.vstack((error, constraint)),dtype=float))
        if not np.all(np.isfinite(solved)) or np.any(residual > residual_tolerance):
            raise FloatingPointError(f"constrained source response fails its residual criterion: {residual.tolist()}")
        response = normalized * (totals / self.scale)
        well_fluxes = np.add.reduceat(sources, self.offsets[:-1], axis=0) + self.population_operator @ response
        sinks = {name: row @ response for name, row in self.sinks.items()}
        return SourceResponses(totals, well_fluxes, sinks, residual,
                               response if return_responses else None)
