"""Observable-controlled E,J grouping with explicit transient populations."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags, eye, issparse
from scipy.special import logsumexp

from .dynamics import evolve
from .network import ChemicalMasterEquation, _nonnegative, _reachable_states
from .states import HC_OVER_KB_CM_K, StateMeasure


@dataclass(frozen=True)
class AdaptiveGrainResult:
    equation: ChemicalMasterEquation
    groups: tuple
    response: object
    error_bound: float
    qualified: bool
    history: tuple


def _initial_groups(equation, max_group_grains, openings):
    groups = []
    offset = 0
    for block in equation.blocks:
        labels = np.zeros(block.size) if block.j is None else block.j
        for j in np.unique(labels):
            indices = np.flatnonzero(labels == j)
            order = indices[np.argsort(block.energy_cm[indices], kind="stable")] + offset
            boundaries = np.flatnonzero(np.any(openings[:, order[1:]] != openings[:, order[:-1]], axis=0)) + 1
            for sector in np.split(order, boundaries):
                groups.extend(sector[i:i + max_group_grains]
                              for i in range(0, len(sector), max_group_grains))
        offset += block.size
    return groups


def _project(equation, matrix, groups):
    n, m = equation.size, len(groups)
    row = np.repeat(np.arange(m), [len(group) for group in groups])
    col = np.concatenate(groups)
    thermal = np.concatenate([b.thermal_log_weights(equation.temperature_K) for b in equation.blocks])
    log_counts = np.concatenate([b.log_counts for b in equation.blocks])
    log_z = np.array([logsumexp(thermal[g]) for g in groups])
    log_count = np.array([logsumexp(log_counts[g]) for g in groups])
    weights = np.exp(thermal[col] - log_z[row])
    projection = coo_matrix((np.ones(n), (row, col)), shape=(m, n)).tocsc()
    lift = coo_matrix((weights, (col, row)), shape=(n, m)).tocsc()
    if issparse(matrix):
        coarse_matrix = (projection @ matrix @ lift).tocsc()
    else:
        # Apply the original matrix-free operator with only one fine work vector.
        coarse_matrix = csc_matrix(np.column_stack([
            projection @ (matrix @ lift[:, i].toarray().ravel()) for i in range(m)
        ]))
    sinks = {name: np.asarray(rate @ lift).ravel() for name, rate in equation.sink_rates.items()}
    if np.any((coarse_matrix - diags(coarse_matrix.diagonal())).data < 0):
        raise FloatingPointError("the projected operator contains negative population transfers")
    # Effective level energies reproduce each aggregate partition sum at this temperature.
    levels = (log_count - log_z) * equation.temperature_K / HC_OVER_KB_CM_K
    blocks = []
    first = 0
    offset = 0
    for block in equation.blocks:
        stop = first
        while stop < m and groups[stop][0] < offset + block.size:
            stop += 1
        selected = slice(first, stop)
        angular = None if block.j is None else [block.j[g[0] - offset] for g in groups[selected]]
        blocks.append(StateMeasure(block.well, levels[selected], np.ones(stop-first),
                                   log_count[selected], block.reference, block.sectors,
                                   angular, kind="levels"))
        first, offset = stop, offset + block.size
    coarse = ChemicalMasterEquation(tuple(blocks), coarse_matrix, sinks, equation.temperature_K)
    return coarse, projection, lift


def _transient_defect(matrix, coarse, lift, residence):
    bound = 0.
    residual = np.zeros(lift.shape[0])
    priority = np.zeros_like(residual)
    for i in np.flatnonzero(residence > 0):
        defect = (matrix @ lift[:, i].toarray().ravel()
                  - lift @ coarse.generator[:, i].toarray().ravel())
        defect *= residence[i]
        bound += np.linalg.norm(defect, 1)
        residual += defect
        priority += abs(defect)
    return bound, residual, priority


def _split(groups, residual, priority, remaining):
    candidates = [i for i, group in enumerate(groups) if len(group) > 1]
    if not candidates:
        return False
    candidates.sort(key=lambda j: (priority[groups[j]].sum(),
                                    np.linalg.norm(residual[groups[j]], 1), len(groups[j])),
                    reverse=True)
    count = min(remaining, max(1, (len(groups)+15)//16))
    for i in sorted(candidates[:count], reverse=True):
        group = groups[i]
        contrast = residual[group] - np.mean(residual[group])
        split = int(np.argmax(abs(np.cumsum(contrast)[:-1]))) + 1 if np.any(contrast) else len(group)//2
        groups[i:i+1] = [group[:split], group[split:]]
    return True


def adaptive_grain_response(equation, *, tolerance, max_groups, max_group_grains=16,
                            source=None, initial=None, times_s=None, method="auto",
                            focus_channel=None):
    """Refine a fixed qualified grid by splitting within wells and J sectors.

    Stationary tolerance is an absolute branching bound. Transient tolerance
    is an absolute probability bound through the final requested time.
    An unqualified budget returns diagnostics and no reduced prediction.
    """
    if (not np.isfinite(tolerance) or not 0 < tolerance < 1
            or type(max_groups) is not int or not 1 <= max_groups <= 512
            or type(max_group_grains) is not int or max_group_grains < 1):
        raise ValueError("positive finite error budget and at most 512 reduced populations required")
    transient = initial is not None or times_s is not None
    if focus_channel is not None and (transient or focus_channel not in equation.sink_rates):
        raise ValueError("a focus channel must name a sink in a stationary calculation")
    n = equation.size
    injection = np.zeros(n) if source is None else _nonnegative(source, n, "source")
    if transient:
        times = np.asarray(times_s, float)
        initial = _nonnegative(initial, n, "initial population")
        if (times.ndim != 1 or not times.size or not np.all(np.isfinite(times))
                or np.any(times < 0) or np.any(np.diff(times) <= 0)):
            raise ValueError("increasing finite nonnegative propagation times required")
        preparation = initial
    else:
        if not np.any(injection):
            raise ValueError("stationary refinement requires nonzero injection")
        active = _reachable_states(equation.connectivity, injection)
        equation._check_transience(active)
        preparation = injection
    openings = np.vstack([preparation > 0, *(r > 0 for r in equation.sink_rates.values())])
    groups = _initial_groups(equation, max_group_grains, openings)
    if len(groups) > max_groups:
        raise ValueError("population budget does not cover the separate well, J and threshold regions")
    history = []
    matrix = equation.generator if equation.baths else equation.chemical.generator
    while True:
        coarse, projection, lift = _project(equation, matrix, groups)
        if transient:
            coarse_initial = projection @ initial
            coarse_source = projection @ injection
            initial_error = initial - lift @ coarse_initial
            source_error = injection - lift @ coarse_source
            t = times[-1]
            counter = "group_residence"
            while counter in coarse.sink_rates:
                counter += "_"
            ledger = evolve(coarse, coarse_initial, [t], source=coarse_source,
                            observables={counter: eye(coarse.size, format="csc")}, method=method)
            residence = ledger.integrated_observables[counter][-1]
            defect, residual, priority = _transient_defect(matrix, coarse, lift, residence)
            # The original generator with product counters is L1-contractive.
            bound = .5 * (np.linalg.norm(initial_error, 1) + t*np.linalg.norm(source_error, 1)
                          + defect)
            residual += initial_error + t * source_error
            priority += abs(initial_error) + t * abs(source_error)
            response = None
        else:
            response = coarse.stationary(projection @ injection)
            residual = equation.generator @ (lift @ response.population) + injection
            # Each sink committor lies in [0,1]; each signed residual part
            # independently bounds its contribution to the sink flux.
            bound = max(np.maximum(residual, 0).sum(), -np.minimum(residual, 0).sum()) / injection.sum()
            priority = abs(residual)
        history.append((len(groups), float(bound)))
        if bound <= tolerance:
            if transient:
                response = evolve(coarse, projection @ initial, times,
                                  source=projection @ injection, method=method)
            return AdaptiveGrainResult(coarse, tuple(groups), response, float(bound), True, tuple(history))
        if len(groups) == max_groups:
            return AdaptiveGrainResult(coarse, tuple(groups), None, float(bound), False, tuple(history))
        if focus_channel is not None:
            from .solvers import BathCoupledEquation

            try:
                _, z = BathCoupledEquation(coarse, []).stationary_flux_influence(
                    projection @ injection, focus_channel
                )
            except FloatingPointError:
                # The focus heuristic is optional; the fine residual still bounds every flux.
                pass
            else:
                defect = (equation.generator.rmatvec(projection.T @ z)
                          + equation.sink_rates[focus_channel])
                rate = -equation.diagonal_rates
                correction = np.divide(defect, rate, out=np.zeros_like(defect), where=rate > 0)
                priority = abs(residual * correction)
        if not _split(groups, residual, priority, max_groups - len(groups)):
            return AdaptiveGrainResult(coarse, tuple(groups), None, float(bound), False, tuple(history))
