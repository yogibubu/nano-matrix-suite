"""General E/E,J network requests using the shared microscopic owners.

Preparation, driving and analysis are explicit. A JSON request never creates
molecular data or replaces failed physical qualification with rate fitting.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from threadpoolctl import threadpool_limits
from .states import StateMeasure, rates_from_crp
from .network import MasterEquationBuilder
from .collisions import ResolvedBath
from .solvers import BathCoupledEquation
from .dynamics import evolve, prepare_population, absorption_probabilities, bound_population
from .driving import add_radiative_transitions, add_vibronic_radiation, add_association_reservoir
from .reductions import low_eigenvalue_reduction
from .workflow import _execution_plan, _bath_templates

SCHEMA = "matrix.kinetics.master_equation.network_request.v1"
_WORKER = None
_LIMIT = None


def _initialize(request, threads):
    global _WORKER, _LIMIT
    _WORKER = request
    _LIMIT = threadpool_limits(limits=threads)


def _worker(block):
    return _pressure_block(_WORKER, *block)


def _json(value):
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


def _pressure_block(request, temperature, pressures):
    from .checkpoint import cached_condition

    prepared = None

    def calculate(pressure):
        nonlocal prepared
        if prepared is None:
            prepared = _prepare_temperature(request, temperature)
        return _calculate_condition(request, temperature, pressure, prepared)

    return [
        cached_condition(request, temperature, pressure, lambda: calculate(pressure))
        for pressure in pressures
    ]


def _prepare_temperature(request, temperature):
    blocks = tuple(
        StateMeasure(
            w["well"],
            w["energy_cm"],
            w["width_cm"],
            w["log_counts"],
            request["energy_reference"],
            tuple(w["included_sectors"]),
            w.get("J"),
            w.get("kind", "grains"),
        )
        for w in request["wells"]
    )
    builder = MasterEquationBuilder(blocks, temperature)
    lookup = {b.well: b for b in blocks}
    source = np.asarray(request.get("source", np.zeros(builder.size)), float)
    if source.shape != (builder.size,) or not np.all(np.isfinite(source)) or np.any(source < 0):
        raise ValueError("finite nonnegative source matching full state dimension required")
    for channel in request.get("isomerizations", []):
        builder.add_isomerization(
            channel["first"],
            channel["second"],
            channel["first_indices"],
            channel["second_indices"],
            channel["crp"],
            degeneracy=channel.get("degeneracy", 1),
        )
    for channel in request.get("product_channels", []):
        rates = (
            rates_from_crp(
                lookup[channel["well"]], channel["crp"], degeneracy=channel.get("degeneracy", 1)
            )
            if "crp" in channel
            else channel["rates_s1"]
        )
        builder.add_sink(channel["well"], channel["name"], rates)
    for channel in request.get("directed_transitions", []):
        builder.add_directed_transitions(
            channel["source_well"],
            channel["target_well"],
            channel["source_indices"],
            channel["target_indices"],
            channel["rates_s1"],
        )
    for channel in request.get("thermal_pairs", []):
        builder.add_thermal_pairs(
            channel["well"],
            channel["first_indices"],
            channel["second_indices"],
            channel["rates_s1"],
        )
    observables = dict(request.get("observables", {}))
    for channel in request.get("radiation", []):
        parameters = dict(channel)
        label = parameters.pop("name")
        attach = add_vibronic_radiation if "vibronic_result" in parameters else add_radiative_transitions
        coupling = attach(builder, **parameters)
        for suffix, row in (
            ("emission", coupling.emission_observable),
            ("absorption", coupling.absorption_observable),
        ):
            name = label + ":" + suffix
            if name in observables:
                raise ValueError("radiative observable name collision")
            observables[name] = row
    for channel in request.get("reservoirs", []):
        if channel["partition_energy_reference"] != request["energy_reference"]:
            raise ValueError("reservoir and network energy references must agree")
        parameters = {k: v for k, v in channel.items() if k != "partition_energy_reference"}
        source = source + add_association_reservoir(builder, **parameters).source_cm3_s
    chemical = builder.build()
    templates = _bath_templates(request, blocks, temperature)
    return chemical, templates, source, observables


def _calculate_condition(request, temperature, pressure, prepared):
    chemical, templates, source, observables = prepared
    blocks = chemical.blocks
    providers = [
        (
            well,
            ResolvedBath(
                b.operator * pressure,
                b.diagonal_rates * pressure,
                b.connectivity if pressure else b.connectivity * 0,
                temperature,
                b.states,
                b.model,
            ),
        )
        for well, b in templates
    ]
    equation = BathCoupledEquation(chemical, providers)
    analysis = request["analysis"]
    kind = analysis["kind"]
    row = dict(
        temperature_K=float(temperature),
        pressure_Pa=float(pressure),
        analysis=kind,
        diagnostics=equation.diagnostics(),
    )
    if kind in {"time_evolution", "adaptive_time_evolution", "absorption"}:
        preparation = request.get("preparation", {})
        if "population" in preparation:
            initial = np.asarray(preparation["population"], float)
        else:
            settings = dict(preparation)
            canonical = settings.pop("canonical", True)
            if canonical:
                settings["temperature_K"] = temperature
            initial = prepare_population(blocks, **settings)
    if kind in {"adaptive_stationary", "adaptive_time_evolution"}:
        from .adaptive_grains import adaptive_grain_response

        if kind == "adaptive_time_evolution" and (
            observables or analysis.get("resolved_products") or analysis.get("dissociation_thresholds_cm")
        ):
            raise ValueError("adaptive propagation currently qualifies populations and named product yields")
        propagation = (
            dict(initial=initial, times_s=analysis["times_s"],
                 method=analysis.get("propagation_method", "auto"))
            if kind == "adaptive_time_evolution" else {}
        )
        reduced = adaptive_grain_response(
            equation, source=source, tolerance=analysis["absolute_probability_tolerance"],
            max_groups=analysis["max_groups"], max_group_grains=analysis.get("max_group_grains", 16),
            focus_channel=analysis.get("focus_channel"),
            **propagation,
        )
        row.update(qualified=reduced.qualified, error_bound=reduced.error_bound,
                   groups=reduced.groups, refinement_history=reduced.history)
        if reduced.qualified:
            result = reduced.response
            if kind == "adaptive_stationary":
                row.update(population=result.population, sink_flux=result.sink_flux,
                           source_total=result.source_total)
            else:
                row.update(times_s=result.times_s, populations=result.populations,
                           well_populations=result.well_populations(reduced.equation.blocks),
                           integrated_observables=result.integrated_observables,
                           maximum_conservation_error=result.maximum_conservation_error)
    elif kind == "time_evolution":
        trajectory = evolve(
            equation,
            initial,
            analysis["times_s"],
            source=source,
            observables=observables,
            resolved_products=analysis.get("resolved_products", ()),
            method=analysis.get("propagation_method", "auto"),
        )
        row.update(
            times_s=trajectory.times_s,
            populations=trajectory.populations,
            well_populations=trajectory.well_populations(blocks),
            integrated_observables=trajectory.integrated_observables,
            injected_population=trajectory.injected_population,
            maximum_conservation_error=trajectory.maximum_conservation_error,
            propagation_method=trajectory.propagation_method,
            maximum_linear_residual=trajectory.maximum_linear_residual,
            shifted_solve_iterations=trajectory.shifted_solve_iterations,
        )
        if "dissociation_thresholds_cm" in analysis:
            row["finite_time_bound_population"] = bound_population(
                equation, trajectory, analysis["dissociation_thresholds_cm"]
            )
    elif kind == "stationary":
        result = equation.stationary(source)
        row.update(
            population=result.population,
            sink_flux=result.sink_flux,
            source_total=result.source_total,
            relative_residual=result.relative_residual,
        )
    elif kind == "absorption":
        if np.any(source):
            raise ValueError(
                "eventual absorption requires a finite preparation, without continuous injection"
            )
        row.update(absorption_probabilities(equation, initial))
    elif kind in {"chemical_modes", "low_eigenvalue"}:
        if np.any(source):
            raise ValueError("homogeneous chemical reduction excludes continuous injection")
        settings = {k: v for k, v in analysis.items() if k != "kind"}
        result = (
            equation.chemical_modes(**settings)
            if kind == "chemical_modes"
            else low_eigenvalue_reduction(equation, **settings)
        )
        row.update(
            valid=result.valid,
            reason=result.reason,
            rates_s1=result.rates_s1,
            product_rates_s1=result.product_rates_s1,
            eigenvalues_s1=result.eigenvalues_s1,
        )
    else:
        raise ValueError("unknown network analysis")
    return _json(row)


def run_network_request(request):
    if request.get("schema") != SCHEMA:
        raise ValueError("unsupported network request schema")
    temperatures = np.asarray(request["temperatures_K"], float)
    pressures = np.asarray(request["pressures_Pa"], float)
    if (
        temperatures.ndim != 1
        or pressures.ndim != 1
        or not temperatures.size
        or not pressures.size
        or np.any(temperatures <= 0)
        or np.any(pressures < 0)
        or not np.all(np.isfinite(temperatures))
        or not np.all(np.isfinite(pressures))
    ):
        raise ValueError("positive temperatures and nonnegative pressures required")
    mode = request.get("mode", "production")
    if mode not in {"production", "numerical_diagnostic"}:
        raise ValueError("unknown qualification mode")
    required = ["state_inventory", "chemical_fluxes", "energy_domain"]
    if request.get("bath_gases"):
        required += ["collision_parameters"]
    if request.get("radiation"):
        required += ["radiative_rates"]
    if request.get("reservoirs"):
        required += ["reactant_thermochemistry", "capture_flux"]
    certificates = request.get("qualification", {})
    missing = [
        name
        for name in required
        if not (
            certificates.get(name, {}).get("qualified") is True
            and certificates[name].get("source")
            and certificates[name].get("evidence_sha256")
        )
    ]
    if mode == "production" and missing:
        raise ValueError("production input qualification missing: " + ", ".join(missing))
    plan = _execution_plan(request)
    chunks = min(len(pressures), (plan["workers"] + len(temperatures) - 1) // len(temperatures))
    edges = np.linspace(0, len(pressures), chunks + 1, dtype=int)
    blocks = [
        (float(t), pressures[first:last])
        for t in temperatures
        for first, last in zip(edges[:-1], edges[1:])
    ]
    with threadpool_limits(limits=plan["threads_per_worker"]):
        if plan["workers"] == 1:
            rows = [row for block in blocks for row in _pressure_block(request, *block)]
        else:
            with ProcessPoolExecutor(
                max_workers=plan["workers"],
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize,
                initargs=(request, plan["threads_per_worker"]),
            ) as pool:
                rows = [row for group in pool.map(_worker, blocks) for row in group]
    return dict(
        schema="matrix.kinetics.master_equation.network_result.v1",
        rows=rows,
        energy_reference=request["energy_reference"],
        mode=mode,
        physical_inputs_qualified=not missing,
        missing_input_qualifications=missing,
        execution=plan,
        provenance=request.get("provenance", {}),
    )
