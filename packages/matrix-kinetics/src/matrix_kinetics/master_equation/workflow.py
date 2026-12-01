"""Explicit shared-state requests for pressure-dependent chemical kinetics.

No electronic backend is invoked. Qualified DOS, CRP and reactant partition
densities are consumed independently of the backend that produced them.
"""

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .states import StateMeasure, rates_from_crp, association_from_shared_crp
from .network import MasterEquationBuilder
from .collisions import (
    bath_collision_frequency, resolved_bath_operator, tabulated_joint_bath_operator, ResolvedBath,
)
from .solvers import BathCoupledEquation
from .collision_models import lennard_jones_collision_frequency
from .driving import add_radiative_transitions

REQUEST_SCHEMA = "matrix.kinetics.master_equation.request.v1"
REQUIRED_CERTIFICATES = (
    "complex_statistics",
    "capture_flux",
    "tight_channel_fluxes",
    "reactant_thermochemistry",
    "collision_parameters",
    "energy_domain",
)


_WORKER_REQUEST = None
_WORKER_THREAD_LIMIT = None


def _initialize_worker(request, threads):
    global _WORKER_REQUEST, _WORKER_THREAD_LIMIT
    _WORKER_REQUEST = request
    # Keep the controller alive for the worker lifetime. This also controls
    # already-loaded BLAS libraries in a spawned interpreter.
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=threads)


def _temperature_worker(task):
    index, first_pressure, last_pressure = task
    request = dict(_WORKER_REQUEST)
    request["temperatures_K"] = [request["temperatures_K"][index]]
    request["pressures_Pa"] = request["pressures_Pa"][first_pressure:last_pressure]
    request["capture"] = dict(request["capture"])
    request["capture"]["reactant_log_partition_per_cm3"] = [
        request["capture"]["reactant_log_partition_per_cm3"][index]
    ]
    return _run_request(request)["rows"]


def _execution_plan(request):
    settings = request.get("execution", {})

    def positive_integer(name, default):
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(name + " must be a positive integer")
        return value

    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    budget = positive_integer("cpu_budget", available)
    threads = positive_integer("threads_per_worker", 1)
    if budget > available or threads > budget:
        raise ValueError("CPU budget exceeds available CPUs or threads exceed budget")
    workers = settings.get("workers", "auto")
    count = len(request.get("temperatures_K", [])) * len(request.get("pressures_Pa", []))
    if workers == "auto":
        grain_work = (
            sum(len(well.get("energy_cm", [])) for well in request.get("wells", [])) * count
        )
        minimum_work = positive_integer("minimum_state_conditions_per_worker", 65536)
        workers = min(
            max(1, count),
            positive_integer("max_workers", 8),
            budget // threads,
            max(1, grain_work // minimum_work),
        )
    elif isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer or auto")
    if workers * threads > budget:
        raise ValueError("workers times threads_per_worker exceeds CPU budget")
    return dict(workers=min(workers, max(1, count)), threads_per_worker=threads, cpu_budget=budget)


def run_request(request):
    """Run serially or in bounded spawned temperature workers.

    Set execution.workers to an integer or ``auto``. Prefer whole temperature
    blocks to reuse operators over pressures; split pressure blocks if there
    are fewer temperatures than workers. Output order is independent of
    scheduling; numerical tolerances do not change.
    """
    if request.get("schema") == "matrix.kinetics.master_equation.network_request.v1":
        from .network_workflow import run_network_request

        return run_network_request(request)
    if request.get('execution',{}).get('independent_angular_blocks',False):
        from .angular_blocks import run_independent_angular_capture
        return run_independent_angular_capture(request)
    plan = _execution_plan(request)
    with threadpool_limits(limits=plan["threads_per_worker"]):
        result = _run_request(request, plan)
    result["execution"] = plan
    return result


def _run_request(request, plan=None):
    """Calculate k(T,p,x) and branching from common-energy microscopic inputs.

    A capture source and its reverse dissociation always share one CRP. A
    reactant-pair partition density at every T fixes the absolute association
    normalization. Absorbing stabilization/radiative channels must be supplied
    explicitly; a low-energy complex is not silently converted into a sink.
    """
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError("unsupported chemical master-equation request schema")
    mode = request.get("mode", "production")
    if mode not in {"production", "numerical_diagnostic"}:
        raise ValueError("mode must be production or numerical_diagnostic")
    certificates = request.get("qualification", {})
    missing = [
        name
        for name in REQUIRED_CERTIFICATES
        if not (
            certificates.get(name, {}).get("qualified") is True
            and certificates[name].get("source")
            and certificates[name].get("evidence_sha256")
        )
    ]
    if request.get("radiation") and not (
        certificates.get("radiative_rates", {}).get("qualified") is True
        and certificates["radiative_rates"].get("source")
        and certificates["radiative_rates"].get("evidence_sha256")
    ):
        missing.append("radiative_rates")
    if mode == "production" and missing:
        raise ValueError("production input qualification missing: " + ", ".join(missing))
    reference = request["energy_reference"]
    blocks = tuple(
        StateMeasure(
            item["well"],
            item["energy_cm"],
            item["width_cm"],
            item["log_counts"],
            reference,
            tuple(item["included_sectors"]),
            item.get("J"),
        )
        for item in request["wells"]
    )
    lookup = {b.well: b for b in blocks}
    temperatures = np.asarray(request["temperatures_K"], float)
    pressures = np.asarray(request["pressures_Pa"], float)
    if (
        temperatures.ndim != 1
        or not temperatures.size
        or pressures.ndim != 1
        or not pressures.size
        or np.any(temperatures <= 0)
        or np.any(pressures < 0)
        or not np.all(np.isfinite(temperatures))
        or not np.all(np.isfinite(pressures))
    ):
        raise ValueError("positive temperatures and nonnegative pressures required")
    baths = request.get("bath_gases", [])
    if baths and not np.isclose(sum(b["mole_fraction"] for b in baths), 1, rtol=0, atol=1e-12):
        raise ValueError("bath mole fractions must sum to one")
    capture = request["capture"]
    if capture["partition_energy_reference"] != reference:
        raise ValueError(
            "reactant thermochemistry and complex must have the same absolute energy reference"
        )
    partitions = np.asarray(capture["reactant_log_partition_per_cm3"], float)
    if partitions.shape != temperatures.shape:
        raise ValueError("one reactant partition density required per temperature")
    if plan and plan["workers"] > 1:
        chunks = min(len(pressures), (plan["workers"] + len(temperatures) - 1) // len(temperatures))
        edges = np.linspace(0, len(pressures), chunks + 1, dtype=int)
        tasks = [
            (ti, int(first), int(last))
            for ti in range(len(temperatures))
            for first, last in zip(edges[:-1], edges[1:])
        ]
        with ProcessPoolExecutor(
            max_workers=plan["workers"],
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(request, plan["threads_per_worker"]),
        ) as pool:
            results = [row for rows in pool.map(_temperature_worker, tasks) for row in rows]
        return _result(request, reference, mode, missing, results)
    capture_block = lookup[capture["well"]]
    offset = sum(
        b.size for b in blocks[: next(i for i, b in enumerate(blocks) if b is capture_block)]
    )
    results = []
    for ti, temperature in enumerate(temperatures):
        builder = MasterEquationBuilder(blocks, temperature)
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
            block = lookup[channel["well"]]
            rates = rates_from_crp(block, channel["crp"], degeneracy=channel.get("degeneracy", 1))
            builder.add_sink(block.well, channel["name"], rates)
        kcapture, incoming, reverse = association_from_shared_crp(
            capture_block,
            capture["crp"],
            temperature,
            reactant_log_partition_per_cm3=partitions[ti],
        )
        if kcapture <= 0:
            raise ValueError("capture flux vanishes on the supplied energy domain")
        builder.add_sink(capture_block.well, "return_to_reactants", reverse)
        for channel in request.get("radiation", []):
            parameters = {key: value for key, value in channel.items() if key != "name"}
            add_radiative_transitions(builder, **parameters)
        chemical = builder.build()
        source = np.zeros(chemical.size)
        source[offset : offset + capture_block.size] = incoming
        templates = _bath_templates(request, blocks, temperature)
        from .checkpoint import cached_condition

        for pressure in pressures:
            results.append(
                cached_condition(
                    request,
                    temperature,
                    pressure,
                    lambda: _association_condition(
                        chemical, templates, temperature, pressure, source, kcapture
                    ),
                )
            )
    return _result(request, reference, mode, missing, results)


def _result(request, reference, mode, missing, results):
    has_joint_transfer = any(
        parameters.get(bath["name"], {}).get("energy_model") == "tabulated_joint_ej"
        for parameters in request.get("well_bath_parameters", {}).values()
        for bath in request.get("bath_gases", [])
    )
    return dict(
        schema="matrix.kinetics.master_equation.result.v1",
        rows=results,
        energy_reference=reference,
        provenance=request.get("provenance", {}),
        mode=mode,
        physical_inputs_qualified=not missing,
        missing_input_qualifications=missing,
        bath_model=(
            "explicit collision frequency and transfer providers with tabulated joint E,J transfer"
            if has_joint_transfer else
            "explicit exponential-down normalization and frequency providers; optional separate E and J transfer"
        ),
    )


def run_file(input_path, output_path):
    source = Path(input_path)
    from .xyzin import load_request, publish_result

    request = load_request(source)
    result = run_request(request)
    result["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return publish_result(source, output_path, result)


def _bath_templates(request, blocks, temperature):
    """Build the collision operators per pascal for one temperature.

    For energy_model="tabulated_joint_ej", joint_transfer contains one record
    per requested temperature, with zero-based lower_indices and upper_indices
    in the well's grain order and downward_probabilities per bath encounter.
    For collision_model="trajectory" the table also supplies the bimolecular
    encounter_rate_cm3_molecule_s for the same incident ensemble.
    """
    baths = request.get("bath_gases", [])
    if baths and not np.isclose(sum(b["mole_fraction"] for b in baths), 1, rtol=0, atol=1e-12):
        raise ValueError("bath mole fractions must sum to one")
    templates = []
    if not baths:
        return templates
    for block in blocks:
        parameters = request["well_bath_parameters"][block.well]
        for bath in baths:
            item = parameters[bath["name"]]
            frequency_model = item.get("collision_model", "hard_sphere")
            joint = item.get("energy_model") == "tabulated_joint_ej"
            if joint:
                if item.get("angular_frequency_fraction", 0) != 0:
                    raise ValueError("a joint collision table already accounts for angular transfer")
                tables = [
                    table for table in item["joint_transfer"]
                    if table["temperature_K"] == temperature
                ]
                if len(tables) != 1:
                    raise ValueError(
                        f"exactly one joint collision table required for {block.well}, "
                        f"{bath['name']} at {temperature:g} K"
                    )
                table = tables[0]
            if frequency_model == "hard_sphere":
                frequency = bath_collision_frequency(
                    temperature,
                    1.0,
                    bath["mole_fraction"],
                    well_mass_amu=item["well_mass_amu"],
                    bath_mass_amu=bath["mass_amu"],
                    collision_diameter_angstrom=item["collision_diameter_angstrom"],
                )
            elif frequency_model in {"lennard_jones", "lennard_jones_tumme_2023"}:
                frequency = lennard_jones_collision_frequency(
                    temperature,
                    1.0,
                    bath["mole_fraction"],
                    well_mass_amu=item["well_mass_amu"],
                    bath_mass_amu=bath["mass_amu"],
                    transport_model="tumme_2023"
                    if frequency_model.endswith("tumme_2023")
                    else "neufeld",
                    **{
                        name: item[name]
                        for name in (
                            "well_sigma_angstrom",
                            "bath_sigma_angstrom",
                            "well_epsilon_K",
                            "bath_epsilon_K",
                        )
                    },
                )
            elif frequency_model == "trajectory" and joint:
                from scipy.constants import Boltzmann

                encounter = table["encounter_rate_cm3_molecule_s"]
                if not np.isfinite(encounter) or encounter <= 0:
                    raise ValueError("positive finite trajectory encounter coefficient required")
                frequency = encounter * bath["mole_fraction"] * 1e-6 / (Boltzmann * temperature)
            else:
                raise ValueError("unknown collision frequency model")
            if joint:
                templates.append((block.well, tabulated_joint_bath_operator(
                    block, temperature, frequency_s1=frequency,
                    lower_indices=table["lower_indices"],
                    upper_indices=table["upper_indices"],
                    downward_probabilities=table["downward_probabilities"],
                )))
                continue
            alpha = np.asarray(item["alpha_300_cm"]) * (temperature / 300) ** np.asarray(
                item.get("alpha_exponent", 0)
            )
            if item.get("energy_model", "").startswith("energy_dependent"):
                alpha = (
                    item["alpha_300_cm"]
                    + item.get("energy_slope", 0) * (block.energy_cm - item["energy_origin_cm"])
                ) * (temperature / 300) ** item.get("alpha_exponent", 0)
            angular_fraction = item.get("angular_frequency_fraction", 0)
            if not 0 <= angular_fraction <= 1:
                raise ValueError("angular collision frequency fraction must be in [0,1]")
            templates.append(
                (
                    block.well,
                    resolved_bath_operator(
                        block,
                        temperature,
                        alpha_cm=alpha,
                        energy_frequency_s1=frequency * (1 - angular_fraction),
                        angular_frequency_s1=frequency * angular_fraction,
                        angular_width=item.get("angular_width", 1),
                        energy_model=item.get("energy_model", "bin_integrated"),
                        exponential_fractions=item.get("exponential_fractions"),
                    ),
                )
            )
    return templates


def _association_condition(chemical, templates, temperature, pressure, source, kcapture):
    providers = [
        (
            well,
            ResolvedBath(
                bath.operator * pressure,
                bath.diagonal_rates * pressure,
                bath.connectivity if pressure else bath.connectivity * 0,
                temperature,
                bath.states,
                bath.model,
            ),
        )
        for well, bath in templates
    ]
    equation = BathCoupledEquation(chemical, providers)
    stationary = equation.stationary(source)
    branching = stationary.sink_flux
    closure = abs(sum(branching.values()) - 1)
    if closure > 1e-8:
        raise FloatingPointError("capture/product/return fluxes do not close")
    return dict(
        temperature_K=float(temperature),
        pressure_Pa=float(pressure),
        capture_rate_cm3_molecule_s=kcapture,
        branching=branching,
        rates_cm3_molecule_s={name: kcapture * value for name, value in branching.items()},
        mean_residence_time_s=float(sum(stationary.population)),
        source_reachable_states=stationary.active_states,
        population_representation=stationary.representation,
        stationary_relative_residual=stationary.relative_residual,
        flux_closure=closure,
        diagnostics=equation.diagnostics(),
    )
