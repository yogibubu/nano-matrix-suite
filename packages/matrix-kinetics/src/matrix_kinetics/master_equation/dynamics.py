"""Common driven population dynamics and resolved counting observables.

The same generator supplies initial-value dynamics, continuous injection,
resolved products, photon counts and eventual absorption. Probability yields
at a stated observation time remain distinct from eventual steady yields.
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csc_matrix, diags, issparse, vstack
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import logsumexp
from .network import _nonnegative


@dataclass(frozen=True)
class PopulationTrajectory:
    times_s: np.ndarray
    populations: np.ndarray
    integrated_observables: dict[str, np.ndarray]
    injected_population: np.ndarray
    maximum_conservation_error: float
    minimum_population: float
    propagation_method: str = "taylor exponential"
    maximum_linear_residual: float = 0.0
    shifted_solve_iterations: int = 0

    def well_populations(self, blocks):
        offsets = np.r_[0, np.cumsum([b.size for b in blocks])]
        if offsets[-1] != self.populations.shape[1]:
            raise ValueError("trajectory and well state measures differ")
        return {
            b.well: self.populations[:, offsets[i] : offsets[i + 1]].sum(axis=1)
            for i, b in enumerate(blocks)
        }


def _observable_matrix(value, n):
    if issparse(value):
        if np.iscomplexobj(value.data):
            raise ValueError("observable rates must be real")
        result = csc_matrix(value, dtype=float)
    else:
        if np.iscomplexobj(value):
            raise ValueError("observable rates must be real")
        array = np.asarray(value, float)
        if array.ndim == 1:
            array = array[None, :]
        result = csc_matrix(array)
    if (
        result.shape[1] != n
        or not result.shape[0]
        or np.iscomplexobj(result.data)
        or not np.all(np.isfinite(result.data))
        or np.any(result.data < 0)
    ):
        raise ValueError(
            "finite nonnegative observable rate rows matching state dimension required"
        )
    return result


def evolve(
    equation,
    initial,
    times_s,
    *,
    source=None,
    observables=None,
    resolved_products=(),
    probability_tolerance=1e-8,
    method="auto",
    linear_tolerance=2e-12,
):
    """Krylov exponential evolution with affine injection and sparse counters.

    R_l p integrates any supplied nonnegative rate observable without changing
    the physical generator. Product energy distributions retain the source
    grain's E,J; no unavailable product-state allocation is invented. A dense
    counter-by-state matrix is never required. Sources are constant over this
    call; piecewise schedules can be chained using the returned endpoint.
    """
    if (
        method not in {"auto", "taylor", "rational"}
        or not np.isfinite(linear_tolerance)
        or linear_tolerance <= 0
    ):
        raise ValueError(
            "explicit auto/taylor/rational method and positive linear tolerance required"
        )
    n = equation.size
    initial = _nonnegative(initial, n, "initial population")
    times = np.asarray(times_s, float)
    if (
        times.ndim != 1
        or not times.size
        or not np.all(np.isfinite(times))
        or np.any(times < 0)
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(probability_tolerance)
        or probability_tolerance <= 0
    ):
        raise ValueError(
            "increasing finite nonnegative times and positive probability tolerance required"
        )
    injection = np.zeros(n) if source is None else _nonnegative(source, n, "source")
    names = list(equation.sink_rates)
    counters = {name: csc_matrix(rate[None, :]) for name, rate in equation.sink_rates.items()}
    for name, value in (observables or {}).items():
        if not isinstance(name, str) or not name or name in counters:
            raise ValueError("nonempty unique counting observable names required")
        counters[name] = _observable_matrix(value, n)
    if len(set(resolved_products)) != len(resolved_products):
        raise ValueError("resolved product names must be unique")
    for name in resolved_products:
        if name not in equation.sink_rates:
            raise ValueError("unknown resolved product " + name)
        label = "resolved:" + name
        if label in counters:
            raise ValueError("resolved product observable name collision")
        counters[label] = diags(equation.sink_rates[name], format="csc")
    labels = tuple(counters)
    edges = np.r_[0, np.cumsum([matrix.shape[0] for matrix in counters.values()])]
    rows = vstack(tuple(counters.values()), format="csc") if counters else csc_matrix((0, n))
    m = rows.shape[0]
    affine = bool(np.any(injection))
    dimension = n + m + int(affine)
    matrix = equation.generator

    def action(value):
        value = np.asarray(value).reshape(-1)
        population = value[:n]
        derivative = matrix @ population
        if affine:
            derivative = derivative + injection * value[-1]
        return (
            np.r_[derivative, rows @ population, 0.0]
            if affine
            else np.r_[derivative, rows @ population]
        )

    def transpose(value):
        value = np.asarray(value).reshape(-1)
        part = value[n : n + m]
        derivative = (
            matrix.T @ value[:n] if issparse(matrix) else matrix.rmatvec(value[:n])
        ) + rows.T @ part
        return (
            np.r_[derivative, np.zeros(m), injection @ value[:n]]
            if affine
            else np.r_[derivative, np.zeros(m)]
        )

    operator = LinearOperator(
        (dimension, dimension),
        dtype=float,
        matvec=action,
        rmatvec=transpose,
        matmat=lambda x: np.column_stack([action(v) for v in x.T]),
    )
    trace = (
        float(matrix.diagonal().sum())
        if issparse(matrix)
        else float(np.sum(equation.diagonal_rates))
    )
    state = np.r_[initial, np.zeros(m), 1.0] if affine else np.r_[initial, np.zeros(m)]
    intervals = np.diff(np.r_[0.0, times])
    stiffness = max(
        0.0, -float(np.min(matrix.diagonal() if issparse(matrix) else equation.diagonal_rates))
    ) * float(max(intervals))
    selected = (
        "rational" if method == "rational" or (method == "auto" and stiffness > 1000) else "taylor"
    )
    details = dict(
        method="taylor exponential", maximum_linear_residual=0.0, shifted_solve_iterations=0
    )
    if selected == "rational":
        from .rational_propagation import rational_evolution

        values, details = rational_evolution(
            equation, initial, times, injection, rows, relative_tolerance=linear_tolerance
        )
    else:
        saved = []
        previous = 0.0
        for time in times:
            interval = float(time - previous)
            if interval:
                state = expm_multiply(operator * interval, state, traceA=trace * interval)
            saved.append(state.copy())
            previous = time
        values = np.stack(saved)
    population = values[:, :n]
    accumulated = {
        name: values[:, n + edges[i] : n + edges[i + 1]] for i, name in enumerate(labels)
    }
    absorbed = sum((accumulated[name][:, 0] for name in names), np.zeros(len(times)))
    expected = initial.sum() + times * injection.sum()
    defect = np.abs(population.sum(axis=1) + absorbed - expected)
    scale = np.maximum(1.0, expected)
    error = float(np.max(defect / scale))
    minimum = float(np.min(values[:, : n + m], initial=0))
    if (
        not np.all(np.isfinite(values))
        or error > probability_tolerance
        or np.any(np.min(values[:, : n + m], axis=1) < -probability_tolerance * scale)
    ):
        raise FloatingPointError(
            "population/count evolution lost finiteness, probability or positivity"
        )
    return PopulationTrajectory(
        times.copy(),
        population,
        accumulated,
        times * injection.sum(),
        error,
        minimum,
        details["method"],
        details["maximum_linear_residual"],
        details["shifted_solve_iterations"],
    )


def prepare_population(
    blocks, *, temperature_K=None, well_weights=None, energy_window_cm=None, j_values=None
):
    """Canonical or finite-window microcanonical preparation in supplied grains.

    Without a temperature weights are the state counts within the window.
    Window bounds select grain centers as [lower, upper), with no invented
    sub-grain spectrum. Optional well weights give normalized conditional
    populations, not an extra conformer/statistical multiplicity factor.
    """
    blocks = tuple(blocks)
    if (
        not blocks
        or len({b.well for b in blocks}) != len(blocks)
        or len({b.reference for b in blocks}) != 1
    ):
        raise ValueError("unique wells with a common energy reference required")
    if energy_window_cm is not None:
        lower, upper = np.asarray(energy_window_cm, float)
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError("finite ordered energy window required")
    if j_values is not None and any(b.j is None for b in blocks):
        raise ValueError("J selection requires J-resolved state measures")
    logs = []
    for block in blocks:
        weights = (
            block.log_counts.copy()
            if temperature_K is None
            else block.thermal_log_weights(temperature_K).copy()
        )
        mask = np.ones(block.size, bool)
        if energy_window_cm is not None:
            mask &= (block.energy_cm >= lower) & (block.energy_cm < upper)
        if j_values is not None:
            mask &= np.isin(block.j, j_values)
        weights[~mask] = -np.inf
        logs.append(weights)
    if well_weights is None:
        all_logs = np.concatenate(logs)
        normal = logsumexp(all_logs)
        if not np.isfinite(normal):
            raise ValueError("preparation window contains no available states")
        return np.exp(all_logs - normal)
    if set(well_weights) - {b.well for b in blocks}:
        raise ValueError("unknown well in initial preparation")
    probabilities = np.array([well_weights.get(b.well, 0) for b in blocks], float)
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("well preparation probabilities must sum to one")
    output = []
    for weights, probability in zip(logs, probabilities):
        norm = logsumexp(weights)
        if probability and not np.isfinite(norm):
            raise ValueError("a populated well has no available preparation states")
        output.append(
            probability * np.exp(weights - norm) if probability else np.zeros(len(weights))
        )
    return np.concatenate(output)


def absorption_probabilities(equation, initial):
    """Eventual named sink probabilities and total residence for a preparation."""
    initial = _nonnegative(initial, equation.size, "initial population")
    total = float(initial.sum())
    if total <= 0:
        raise ValueError("nonzero initial preparation required")
    result = equation.stationary(initial / total)
    closure = abs(sum(result.sink_flux.values()) - 1)
    if closure > 1e-8:
        raise FloatingPointError("eventual absorption probabilities do not close")
    return dict(
        probabilities=result.sink_flux,
        mean_residence_time_s=float(result.population.sum()),
        integrated_residence_by_state_s=result.population,
        closure=closure,
        stationary_relative_residual=result.relative_residual,
    )


def resolved_product_observable(equation, product, conditional_distribution):
    """Compose a supplied product-state/energy distribution with sink flux.

    Columns refer to source grains; each active column must sum to one. The
    supplied distribution owns its product-state energetics and provenance.
    Summing rows reproduces the scalar product rate exactly.
    """
    if product not in equation.sink_rates:
        raise ValueError("unknown product channel")
    distribution = _observable_matrix(conditional_distribution, equation.size)
    rate = equation.sink_rates[product]
    normal = np.asarray(distribution.sum(axis=0)).ravel()
    if not np.allclose(normal[rate > 0], 1, rtol=0, atol=1e-12):
        raise ValueError("active product allocation columns must sum to one")
    return distribution @ diags(rate, format="csc")


def bound_population(equation, trajectory, dissociation_thresholds_cm):
    """Finite-time populations below supplied absolute dissociation thresholds.

    These populations are not silently declared permanent absorbing products.
    Subsequent thermal or radiative activation remains part of the dynamics.
    """
    if set(dissociation_thresholds_cm) - {b.well for b in equation.blocks}:
        raise ValueError("unknown well in dissociation thresholds")
    result = {}
    offset = 0
    for block in equation.blocks:
        if block.well in dissociation_thresholds_cm:
            threshold = dissociation_thresholds_cm[block.well]
            if not np.isfinite(threshold):
                raise ValueError("finite absolute dissociation thresholds required")
            index = np.flatnonzero(block.energy_cm < threshold) + offset
            result[block.well] = trajectory.populations[:, index].sum(axis=1)
        offset += block.size
    if trajectory.populations.shape[1] != offset:
        raise ValueError("trajectory and kinetic state inventories differ")
    return result
