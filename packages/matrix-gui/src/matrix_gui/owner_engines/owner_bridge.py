"""Executable KEYMAKER bridges to the scientific sampler owners.

The bridge is intentionally thin: SENTINEL owns proposal/acceptance state,
while a configured LINK/ZAFF engine owns realization and energies.  The
engine factory contract is ``module:callable``; the factory receives its JSON
settings and returns an object implementing::

    evaluate_batch(points, *, request, active_variables) -> sequence[mapping]

Every result must contain ``energy_hartree`` and ``coordinates_angstrom``.
This prevents the GUI layer from inventing a potential or Cartesian geometry.
"""

from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from matrix_chem import atomic_mass
from matrix_chem.topology.elements import atomic_number
from matrix_cypher import reduce_molecular_structural_ensemble
from matrix_core import atomic_output_path
from matrix_mifune import (
    EllipsoidCellState,
    EllipsoidMoveTuner,
    EllipsoidVolumeShapeMove,
    RigidBodyBAOABLangevin,
    RigidBodyCollisionGuard,
    RigidBodyEllipsoidalReflectingBoundary,
    RigidBodyState,
    RigidBodyVelocityVerlet,
    ellipsoid_surface_area_bohr2,
    run_configured_dynamics,
    run_dynamics,
    validate_rigid_body_restart,
)
from ..atomic_io import atomic_json_write
from matrix_sentinel import (
    GeneticObjective,
    GeneticStrategy,
    MonteCarloStrategy,
    PointEvaluation,
)
from matrix_epoc import (
    ellipsoidal_molecular_constraint_violation,
    is_boundary_record,
)

from .simulation_boundary import (
    ANGSTROM_TO_BOHR,
    assembled_molecular_instances,
    boundary_signature,
    resolve_boundary_contract,
    validate_solution_md_boundary,
    variable_cell_boundary_contract,
)


ENGINE_CONFIG_SCHEMA = "matrix.keymaker.engine_configuration.v1"
ENGINE_ACK_SCHEMA = "matrix.keymaker.engine_boundary_acknowledgement.v1"
HARTREE_TO_KCAL_MOL = 627.5094740631
ATMOSPHERE_TO_HARTREE_PER_BOHR3 = 3.443966366783219e-9
MILLNEWTON_PER_METER_TO_HARTREE_PER_BOHR2 = 6.42304855861641e-7


def run_sentinel_bridge(request_path: Path | str) -> Path:
    """Run a GA/MC request with SENTINEL and a real LINK/ZAFF engine."""

    request = _request(request_path)
    sampler = str(request["sampler"])
    if sampler not in {"GENETIC_ALGORITHM", "MONTE_CARLO"}:
        raise ValueError("the SENTINEL bridge accepts only GA or MC requests")
    variables = _active_variable_contract(request)
    engine, engine_record = _load_engine_for_request("SENTINEL", request)
    bounds = [item["bounds"] for item in variables]
    parameters = dict(request.get("parameters", {}))
    if sampler == "GENETIC_ALGORITHM":
        objective_contract = list(dict(request.get("analysis", {})).get("pareto_objectives", []))
        objectives = tuple(
            GeneticObjective(
                str(item["name"]),
                source=str(item["source"]),
                sense=str(item.get("sense", "minimize")),
                scale=float(item.get("scale", 1.0)),
            )
            for item in objective_contract
            if isinstance(item, Mapping)
        )
        strategy: Any = GeneticStrategy(
            bounds,
            population_size=int(parameters.get("population_size", 64)),
            offspring_size=int(
                parameters.get(
                    "offspring_size",
                    parameters.get("population_size", 64),
                )
            ),
            generations=int(parameters.get("generations", 100)),
            islands=int(parameters.get("islands", 1)),
            migration_interval=(
                max(1, int(parameters.get("migration_interval", 10)))
                if int(parameters.get("islands", 1)) > 1
                else 0
            ),
            initialization="maximin",
            crossover_operator="mixed-sbx",
            periodic_indices=_periodic_indices(variables),
            rotation_blocks=_rotation_blocks(variables),
            objectives=objectives,
            seed=int(parameters.get("seed", 61453)),
        )
    else:
        temperature = float(parameters.get("temperature_kelvin", 298.15))
        strategy = MonteCarloStrategy(
            np.mean(np.asarray(bounds, dtype=float), axis=1),
            bounds,
            walkers=int(parameters.get("walkers", 1)),
            steps=int(parameters.get("steps", 10000)),
            temperature_hartree=temperature * 3.166811563e-6,
            proposal_scale=float(parameters.get("proposal_scale", 0.05)),
            seed=int(parameters.get("seed", 61453)),
        )
    samples: list[np.ndarray] = []
    energies: list[float] = []
    violations: list[float] = []
    structures: list[np.ndarray] = []
    objective_values: list[tuple[float, ...]] = []
    objective_loss_values: list[tuple[float, ...]] = []
    feature_network_signatures: list[str] = []
    elements: tuple[str, ...] | None = None
    boundary = _resolved_boundary(request)
    engine_ack = _configure_engine_boundary(engine, request, boundary, "SENTINEL")
    checkpoint = Path(request_path).resolve().parent / "sentinel-checkpoint.json"
    while not strategy.complete:
        proposals = strategy.propose()
        if not proposals:
            raise RuntimeError("SENTINEL returned no proposals before completion")
        points = np.asarray([item.values for item in proposals], dtype=float)
        raw = engine.evaluate_batch(
            points,
            request=request,
            active_variables=variables,
        )
        results = tuple(raw)
        if len(results) != len(proposals):
            raise ValueError("LINK/ZAFF engine returned the wrong batch size")
        evaluations = []
        for proposal, point, result in zip(proposals, points, results, strict=True):
            if not isinstance(result, Mapping):
                raise TypeError("LINK/ZAFF engine results must be mappings")
            energy = float(result["energy_hartree"])
            coordinates = np.asarray(result["coordinates_angstrom"], dtype=float)
            result_elements = tuple(str(value) for value in result["elements"])
            if (
                not np.isfinite(energy)
                or coordinates.ndim != 2
                or coordinates.shape[1] != 3
                or coordinates.shape[0] != len(result_elements)
                or np.any(~np.isfinite(coordinates))
            ):
                raise ValueError("LINK/ZAFF engine returned invalid scientific data")
            if elements is None:
                elements = result_elements
            elif result_elements != elements:
                raise ValueError("LINK/ZAFF engine changed the atom contract")
            violation = _constraint_violation(result, coordinates, boundary)
            result_features = {
                str(name): float(value) for name, value in dict(result.get("features", {})).items()
            }
            feature_network_signatures.append(
                "|".join(
                    sorted(
                        name
                        for name, value in result_features.items()
                        if value >= 0.5
                    )
                )
                or "NONE"
            )
            evaluation_features = tuple(
                (name, value, 0.0) for name, value in result_features.items()
            )
            evaluations.append(
                PointEvaluation(
                    proposal.point_id,
                    energy,
                    physical_energy_hartree=energy,
                    features=evaluation_features,
                    constraint_violation=violation,
                )
            )
            samples.append(point.copy())
            energies.append(energy)
            violations.append(violation)
            structures.append(coordinates.copy())
            raw_objectives = tuple(
                energy
                if objective.source in {"energy", "objective-energy", "physical-energy"}
                else result_features.get(objective.source.partition(":")[2], 0.0)
                for objective in getattr(strategy, "objectives", ())
            ) or (energy,)
            objective_values.append(raw_objectives)
            objective_loss_values.append(
                tuple(
                    objective.loss(value)
                    for objective, value in zip(
                        getattr(strategy, "objectives", ()),
                        raw_objectives,
                        strict=True,
                    )
                )
                if getattr(strategy, "objectives", ())
                else raw_objectives
            )
        if sampler == "MONTE_CARLO":
            batch_violations = np.asarray(
                [item.constraint_violation for item in evaluations], dtype=float
            )
            if np.any(np.isnan(strategy.energies)) and np.any(batch_violations > 0.0):
                raise ValueError("the initial Monte Carlo population violates the NPBC boundary")
            strategy.hard_rejected |= batch_violations > 0.0
        strategy.update(evaluations)
        _write_json(
            checkpoint,
            {
                "schema": "matrix.keymaker.sentinel_checkpoint.v1",
                "sampler": sampler,
                "engine": engine_record,
                "strategy_state": strategy.state_dict(),
                "structures_produced": len(samples),
                "constraint_violations": int(np.count_nonzero(violations)),
                "boundary_signature": boundary_signature(boundary),
                "engine_boundary_acknowledgement": engine_ack,
                "random_seed": int(parameters.get("seed", 61453)),
            },
        )
        current = (
            len(strategy.generation_best_energy_hartree)
            if sampler == "GENETIC_ALGORITHM"
            else int(strategy.step)
        )
        total = int(
            parameters.get(
                "generations" if sampler == "GENETIC_ALGORITHM" else "steps",
                current,
            )
        )
        accepted = int(getattr(strategy, "accepted", len(samples)))
        feasible_energies = [
            energy
            for energy, violation in zip(energies, violations, strict=True)
            if violation <= 0.0
        ]
        print(
            "MATRIX_PROGRESS "
            + json.dumps(
                {
                    "current": min(current, total),
                    "total": total,
                    "structures_produced": len(samples),
                    "accepted": accepted,
                    "best_energy": (min(feasible_energies) if feasible_energies else None),
                    "constraint_violations": int(np.count_nonzero(violations)),
                    "detail": "SENTINEL + LINK/ZAFF",
                },
                sort_keys=True,
            ),
            flush=True,
        )
    assert elements is not None
    reduction_contract = dict(dict(request.get("analysis", {})).get("structural_reduction", {}))
    structural_archive = (
        _cypher_structural_reduction_fields(
            elements,
            np.asarray(structures, dtype=float),
            np.asarray(energies, dtype=float),
            request,
            eligible_mask=np.asarray(violations, dtype=float) <= 0.0,
            feature_network_signatures=feature_network_signatures,
        )
        if reduction_contract.get("stage") == "preclustering-structural-reduction"
        else {}
    )
    output = Path(request_path).resolve().parent / "ensemble.npz"
    np.savez_compressed(
        output,
        schema=np.asarray("matrix.keymaker.owner_ensemble.v1"),
        sampler=np.asarray(sampler),
        active_variable_values=np.asarray(samples, dtype=float),
        bounds=np.asarray(bounds, dtype=float),
        energy_kcal_per_mol=np.asarray(energies, dtype=float) * HARTREE_TO_KCAL_MOL,
        energy_hartree=np.asarray(energies, dtype=float),
        constraint_violation=np.asarray(violations, dtype=float),
        elements=np.asarray(elements, dtype="U"),
        coordinates_angstrom=np.asarray(structures, dtype=float),
        objective_values=np.asarray(objective_values, dtype=float),
        objective_loss_values=np.asarray(objective_loss_values, dtype=float),
        objective_names=np.asarray(
            [objective.name for objective in getattr(strategy, "objectives", ())]
            or ["physical-energy"],
            dtype="U",
        ),
        objective_senses=np.asarray(
            [objective.sense for objective in getattr(strategy, "objectives", ())] or ["minimize"],
            dtype="U",
        ),
        **structural_archive,
        engine_factory=np.asarray(engine_record["factory"]),
        boundary_signature=np.asarray(boundary_signature(boundary)),
        engine_boundary_acknowledgement=np.asarray(json.dumps(engine_ack, sort_keys=True)),
        random_seed=np.asarray(int(parameters.get("seed", 61453))),
    )
    return output


def run_mifune_bridge(request_path: Path | str) -> Path:
    """Translate a KEYMAKER MD request into the native MIFUNE workflow."""

    request = _request(request_path)
    if request["sampler"] != "MOLECULAR_DYNAMICS":
        raise ValueError("the MIFUNE bridge accepts only MD requests")
    engine, engine_record = _load_engine("MIFUNE")
    if not callable(getattr(engine, "energy_gradient", None)):
        raise TypeError("MIFUNE engine must implement analytic energy_gradient")
    run_dir = Path(request_path).resolve().parent
    initial_state = run_dir / "mifune-initial-state.npz"
    elements, coordinates, masses = _assembled_initial_geometry(request)
    boundary = _resolved_boundary(request)
    anchored_solution = _is_anchored_solution_boundary(boundary)
    engine_ack = _configure_engine_boundary(engine, request, boundary, "MIFUNE")
    atom_mobility = np.ones(len(elements), dtype=bool)
    if anchored_solution:
        solute_atoms = len(boundary["packing"]["instances"][0]["elements"])
        atom_mobility[:solute_atoms] = False
    np.savez_compressed(
        initial_state,
        coordinates_bohr=coordinates / 0.529177210903,
        velocities_bohr_per_atomic_time=np.zeros_like(coordinates),
        masses_electron=masses * 1822.888486209,
        mobile_atoms=atom_mobility,
        elements=np.asarray(elements, dtype="U"),
    )
    parameters = dict(request.get("parameters", {}))
    ensemble = str(parameters.get("ensemble", "NVT")).strip().upper()
    if ensemble not in {"NVE", "NVT", "NPT"}:
        raise ValueError("MIFUNE ensemble must be NVE, NVT or NPT")
    search = dict(request.get("search", {}))
    fixed_intramolecular = str(search.get("intramolecular_geometry", "")).lower() == "fixed"
    event_options = dict(dict(request.get("analysis", {})).get("connectivity_events", {}))
    detect_events = event_options.get("enabled", False) is True
    if detect_events:
        if not callable(getattr(engine, "bond_order_matrix", None)):
            raise TypeError("MIFUNE connectivity events require native engine bond orders")
        if ensemble == "NPT" or ((fixed_intramolecular or anchored_solution) and int(request.get("molecule_count", 0)) > 1):
            raise ValueError("MIFUNE connectivity events require flexible Cartesian dynamics")
    if ensemble == "NPT":
        if not fixed_intramolecular and not anchored_solution:
            raise ValueError("MIFUNE NPT requires fixed intramolecular geometry and rigid bodies")
        if boundary.get("kind") == "none":
            raise ValueError("MIFUNE NPT requires an explicit sphere or ellipsoid NPBC")
        return _run_rigid_npt_mifune(
            request,
            run_dir,
            elements,
            coordinates,
            masses,
            parameters,
            engine,
            engine_record,
            engine_ack,
        )
    if (fixed_intramolecular or anchored_solution) and int(request.get("molecule_count", 0)) > 1:
        return _run_rigid_mifune(
            request,
            run_dir,
            elements,
            coordinates,
            masses,
            parameters,
            engine,
            engine_record,
            engine_ack,
        )
    steps = int(parameters.get("steps", 100000))
    timestep_fs = float(parameters.get("timestep_femtosecond", 0.5))
    temperature = float(parameters.get("temperature_kelvin", 298.15))
    if ensemble == "NVE":
        integrator: dict[str, Any] = {
            "kind": "velocity-verlet",
            "time_step_atomic": timestep_fs * 41.34137333518211,
        }
    else:
        integrator = {
            "kind": "baoab",
            "time_step_atomic": timestep_fs * 41.34137333518211,
            "temperature_kelvin": temperature,
            "friction_per_atomic_time": float(parameters.get("friction_per_femtosecond", 0.01))
            / 41.34137333518211,
            "seed": int(parameters.get("seed", 61453)),
        }
    config = {
        "steps": steps,
        "resume_horizon": "total",
        "sample_every": int(parameters.get("sample_every", max(1, min(100, steps // 1000 or 1)))),
        "checkpoint_every_steps": int(parameters.get("checkpoint_every_steps", 500)),
        "integrator": integrator,
        "requirements": {
            "persistent_long_range": bool(parameters.get("persistent_long_range", False)),
            "dynamic_pair_list": bool(parameters.get("dynamic_pair_list", False)),
            "thread_safe": False,
        },
        "evaluator": engine_record,
        "boundary": boundary,
        "engine_boundary_acknowledgement": engine_ack,
        "random_seed": int(parameters.get("seed", 61453)),
        "checkpoint_metadata": {
            "schema": "matrix.keymaker.mifune_cartesian_checkpoint_metadata.v1",
            "boundary_signature": boundary_signature(boundary),
            "engine_boundary_acknowledgement": engine_ack,
            "random_seed": int(parameters.get("seed", 61453)),
        },
    }
    if detect_events:
        config["connectivity_events"] = {
            "atoms": list(elements),
            "formed_threshold": float(event_options.get("formed_threshold", 0.30)),
            "broken_threshold": float(event_options.get("broken_threshold", 0.20)),
            "persistence": int(event_options.get("persistence", 2)),
            "dedup_window": int(event_options.get("dedup_window", 25)),
        }
        config["checkpoint_metadata"]["connectivity_events"] = config["connectivity_events"]
    config_path = run_dir / "mifune-config.json"
    _write_json(config_path, config)
    trajectory_path = run_dir / "mifune-trajectory.npz"
    checkpoint_path = run_dir / "mifune-checkpoint.json"
    result = run_configured_dynamics(
        initial_state,
        trajectory_path,
        config,
        engine,
        checkpoint_path=checkpoint_path,
        resume=bool(parameters.get("resume", False) and checkpoint_path.is_file()),
        progress=_cartesian_progress_reporter(
            steps,
            checkpoint_path,
            time.monotonic(),
        ),
    )
    with np.load(trajectory_path, allow_pickle=False) as trajectory:
        frames = np.asarray(trajectory["frames_bohr"], dtype=float) * 0.529177210903
        energies = np.asarray(
            trajectory[
                "sampled_potential_energy_hartree"
                if "sampled_potential_energy_hartree" in trajectory.files
                else "potential_energy_hartree"
            ],
            dtype=float,
        )
        sample_steps = np.asarray(trajectory["sample_steps"], dtype=np.int64)
        event_records = (
            [json.loads(str(value)) for value in trajectory["events_json"]]
            if detect_events else []
        )
        event_frame_count = (
            len(trajectory["event_frames_bohr"]) if detect_events else 0
        )
    if detect_events:
        if len(event_records) != event_frame_count:
            raise ValueError("MIFUNE event records and frames differ")
        events_path = run_dir / "mifune-events.json"
        _write_json(events_path, {
            "schema": "matrix.mifune.connectivity_events.v1",
            "atoms": list(elements),
            "trajectory": str(trajectory_path),
            "events": [
                {**record, "event_frame_index": index}
                for index, record in enumerate(event_records)
            ],
        })
    values = frames.reshape(len(frames), -1)
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    upper = np.where(upper > lower + 1.0e-12, upper, lower + 1.0e-12)
    structural_archive = _cypher_structural_reduction_fields(
        elements,
        frames,
        energies,
        request,
    )
    output = run_dir / "ensemble.npz"
    np.savez_compressed(
        output,
        schema=np.asarray("matrix.keymaker.owner_ensemble.v1"),
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        active_variable_values=values,
        bounds=np.column_stack((lower, upper)),
        energy_kcal_per_mol=energies * HARTREE_TO_KCAL_MOL,
        energy_hartree=energies,
        elements=np.asarray(elements, dtype="U"),
        coordinates_angstrom=frames,
        sample_steps=sample_steps,
        **structural_archive,
        engine_factory=np.asarray(engine_record["factory"]),
        checkpoint=np.asarray(str(checkpoint_path)),
        boundary_signature=np.asarray(boundary_signature(boundary)),
        engine_boundary_acknowledgement=np.asarray(json.dumps(engine_ack, sort_keys=True)),
        random_seed=np.asarray(int(parameters.get("seed", 61453))),
        **({
            "connectivity_events_path": np.asarray(str(events_path)),
            "connectivity_event_count": np.asarray(len(event_records)),
        } if detect_events else {}),
    )
    print(
        "MATRIX_PROGRESS "
        + json.dumps(
            {
                "current": result.completed_steps,
                "total": steps,
                "structures_produced": result.sampled_frames,
                "accepted": result.sampled_frames,
                "best_energy": float(np.min(energies)),
                "connectivity_events": len(event_records) if detect_events else None,
                "detail": "MIFUNE + analytic LINK/ZAFF E+G",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return output


def _cartesian_progress_reporter(
    total_steps: int,
    checkpoint_path: Path,
    started_at: float,
) -> Callable[[Any, Any, int, Any], None]:
    def report(
        state: Any,
        trajectory: Any,
        sampled_frames: int,
        propagator: Any,
    ) -> None:
        elapsed = max(time.monotonic() - started_at, 1.0e-12)
        rate = int(state.step) / elapsed
        latest = trajectory.diagnostics[-1] if trajectory.diagnostics else None
        wall = getattr(propagator, "reflecting_boundary", None)
        print(
            "MATRIX_PROGRESS "
            + json.dumps(
                {
                    "current": int(state.step),
                    "total": int(total_steps),
                    "structures_produced": int(sampled_frames),
                    "accepted": int(sampled_frames),
                    "best_energy": (
                        None
                        if not trajectory.diagnostics
                        else float(
                            min(item.potential_energy_hartree for item in trajectory.diagnostics)
                        )
                    ),
                    "potential_energy": (
                        None if latest is None else float(latest.potential_energy_hartree)
                    ),
                    "temperature_kelvin": (
                        None if latest is None else float(latest.instantaneous_temperature_kelvin)
                    ),
                    "wall_collisions": (None if wall is None else int(wall.collision_count)),
                    "steps_per_second": rate,
                    "eta_seconds": (
                        None if rate <= 0.0 else max(0.0, (total_steps - int(state.step)) / rate)
                    ),
                    "checkpoint": str(checkpoint_path),
                    "detail": "MIFUNE flexible Cartesian dynamics",
                },
                sort_keys=True,
            ),
            flush=True,
        )

    return report


def _resolved_boundary(request: Mapping[str, Any]) -> dict[str, Any]:
    boundary = dict(request.get("boundary", {}))
    molecules = [item for item in request.get("molecules", []) if isinstance(item, Mapping)]
    sampler = str(request.get("sampler", ""))
    if is_boundary_record(boundary):
        resolved = boundary
    else:
        resolved = resolve_boundary_contract(boundary, molecules, sampler)
    validate_solution_md_boundary(resolved, molecules, sampler)
    return resolved


def _is_anchored_solution_boundary(boundary: Mapping[str, Any]) -> bool:
    packing = boundary.get("packing")
    return bool(
        isinstance(packing, Mapping)
        and packing.get("schema") == "matrix.keymaker.solvated_ellipsoid.v1"
        and packing.get("solute_body_indices") == [0]
    )


def _configure_engine_boundary(
    engine: Any,
    request: Mapping[str, Any],
    boundary: Mapping[str, Any],
    owner: str,
) -> dict[str, Any]:
    """Require a signed engine acknowledgement for every active NPBC wall."""

    if boundary.get("kind") == "none":
        configure = getattr(engine, "configure_keymaker_simulation", None)
        if getattr(engine, "configure_for_isolated", False) and callable(configure):
            configure(request=dict(request), boundary=dict(boundary))
        return {
            "schema": ENGINE_ACK_SCHEMA,
            "owner": owner,
            "boundary_signature": "",
            "status": "not-required-isolated",
        }
    configure = getattr(engine, "configure_keymaker_simulation", None)
    if not callable(configure):
        raise TypeError(f"{owner} LINK/ZAFF engine must acknowledge the KEYMAKER NPBC contract")
    acknowledgement = configure(request=dict(request), boundary=dict(boundary))
    if not isinstance(acknowledgement, Mapping):
        raise TypeError("engine boundary acknowledgement must be a mapping")
    record = dict(acknowledgement)
    expected_signature = boundary_signature(boundary)
    expected_factory = str(dict(boundary.get("mean_field_potential", {})).get("factory", ""))
    if (
        record.get("schema") != ENGINE_ACK_SCHEMA
        or str(record.get("owner", "")).upper() != owner
        or str(record.get("boundary_signature", "")) != expected_signature
        or str(record.get("mean_field_potential_factory", "")) != expected_factory
        or record.get("strictly_repulsive") is not True
        or record.get("analytic_gradient") is not True
    ):
        raise ValueError(f"{owner} LINK/ZAFF engine did not acknowledge the exact NPBC wall")
    record["owner"] = owner
    record["status"] = "verified"
    return record


def _constraint_violation(
    result: Mapping[str, Any],
    coordinates_angstrom: np.ndarray,
    boundary: Mapping[str, Any],
) -> float:
    supplied = result.get("constraint_violation")
    if boundary.get("kind") == "none":
        return 0.0 if supplied is None else max(0.0, float(supplied))
    if supplied is None:
        violation = ellipsoidal_molecular_constraint_violation(
            coordinates_angstrom * ANGSTROM_TO_BOHR,
            np.asarray(boundary["center_bohr"], dtype=float),
            np.asarray(boundary["semiaxes_bohr"], dtype=float),
            np.asarray(boundary["rotation"], dtype=float),
            safety_fraction=float(
                dict(boundary.get("wall", {})).get("constraint_safety_fraction", 5.0e-4)
            ),
        )
    else:
        violation = float(supplied)
    if not np.isfinite(violation) or violation < 0.0:
        raise ValueError("LINK/ZAFF returned an invalid boundary constraint violation")
    return float(violation)


def _run_rigid_npt_mifune(
    request: Mapping[str, Any],
    run_dir: Path,
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    masses: np.ndarray,
    parameters: Mapping[str, Any],
    engine: Any,
    engine_record: Mapping[str, Any],
    engine_ack: Mapping[str, Any],
) -> Path:
    """Run restart-complete rigid NPT with a breathing ellipsoidal NPBC."""

    del coordinates, masses
    base_boundary = _resolved_boundary(request)
    base_signature = boundary_signature(base_boundary)
    body_coordinates, body_masses = _assembled_rigid_bodies(request)
    initial = RigidBodyState.from_body_geometries(
        tuple(value * ANGSTROM_TO_BOHR for value in body_coordinates),
        tuple(value * 1822.888486209 for value in body_masses),
        mobile_bodies=_mobile_rigid_bodies(request, len(body_coordinates)),
        rng_stream=0,
    )
    _validate_fixed_solute_state(initial, base_boundary)
    settings = _npt_configuration(parameters)
    total_steps = int(parameters.get("steps", 100000))
    checkpoint_path = run_dir / "mifune-checkpoint.json"
    trajectory_path = run_dir / "mifune-trajectory.npz"
    resume = bool(parameters.get("resume", False) and checkpoint_path.is_file())
    frames: list[np.ndarray] = []
    energies: list[float] = []
    sample_steps: list[int] = []
    axes_samples: list[np.ndarray] = []
    volume_samples: list[float] = []
    completed_wall_collisions = 0
    if resume:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("schema") != "matrix.keymaker.mifune_npt_checkpoint.v1":
            raise ValueError("unsupported MIFUNE NPT checkpoint")
        if str(saved.get("base_boundary_signature", "")) != base_signature:
            raise ValueError("MIFUNE NPT checkpoint boundary signature does not match")
        if dict(saved.get("npt_configuration", {})) != settings:
            raise ValueError("MIFUNE NPT controls differ from the restart checkpoint")
        if dict(saved.get("engine", {})).get("factory") != engine_record.get("factory"):
            raise ValueError("MIFUNE NPT engine differs from the restart checkpoint")
        state = RigidBodyState.from_state_dict(dict(saved["state"]))
        cell_record = dict(saved["cell"])
        cell = EllipsoidCellState(
            np.asarray(cell_record["center_bohr"], dtype=float),
            np.asarray(cell_record["semiaxes_bohr"], dtype=float),
            dict(cell_record["rng_state"]),
            attempted_moves=int(cell_record["attempted_moves"]),
            accepted_moves=int(cell_record["accepted_moves"]),
            rotation=np.asarray(cell_record["rotation"], dtype=float),
        )
        tuner = EllipsoidMoveTuner(**dict(saved["cell_tuner"]))
        active_boundary = dict(saved["active_boundary"])
        if not np.allclose(
            np.asarray(active_boundary["semiaxes_bohr"], dtype=float),
            cell.semiaxes_bohr,
            atol=0.0,
            rtol=0.0,
        ):
            raise ValueError("MIFUNE NPT checkpoint cell and boundary differ")
        if (
            not np.allclose(
                np.asarray(active_boundary["center_bohr"], dtype=float),
                cell.center_bohr,
                atol=0.0,
                rtol=0.0,
            )
            or not np.allclose(
                np.asarray(active_boundary["rotation"], dtype=float),
                cell.rotation,
                atol=0.0,
                rtol=0.0,
            )
        ):
            raise ValueError("MIFUNE NPT checkpoint cell frame and boundary differ")
        active_signature = boundary_signature(active_boundary)
        expected_variable_boundary = variable_cell_boundary_contract(
            base_boundary,
            center_bohr=cell.center_bohr,
            semiaxes_bohr=cell.semiaxes_bohr,
            rotation=cell.rotation,
        )
        cell_matches_base = (
            np.array_equal(
                cell.center_bohr,
                np.asarray(base_boundary["center_bohr"], dtype=float),
            )
            and np.array_equal(
                cell.semiaxes_bohr,
                np.asarray(base_boundary["semiaxes_bohr"], dtype=float),
            )
            and np.array_equal(
                cell.rotation,
                np.asarray(base_boundary["rotation"], dtype=float),
            )
        )
        if not (
            (active_signature == base_signature and cell_matches_base)
            or active_signature == boundary_signature(expected_variable_boundary)
        ):
            raise ValueError("MIFUNE NPT active boundary signature is invalid")
        engine = _fresh_mifune_engine(engine, engine_record)
        engine_ack = _configure_engine_boundary(engine, request, active_boundary, "MIFUNE")
        state = validate_rigid_body_restart(state, engine)
        _validate_fixed_solute_state(state, base_boundary)
        completed_wall_collisions = int(saved.get("completed_wall_collisions", 0))
        (
            previous_frames,
            previous_energies,
            previous_steps,
            previous_axes,
            previous_volumes,
        ) = _previous_npt_trajectory(
            trajectory_path,
            base_signature,
        )
        frames.extend(previous_frames)
        energies.extend(previous_energies)
        sample_steps.extend(previous_steps)
        axes_samples.extend(previous_axes)
        volume_samples.extend(previous_volumes)
        run_start_step = int(state.step)
    else:
        state = initial
        cell = EllipsoidCellState.from_axes(
            np.asarray(base_boundary["semiaxes_bohr"], dtype=float),
            center_bohr=np.asarray(base_boundary["center_bohr"], dtype=float),
            rotation=np.asarray(base_boundary["rotation"], dtype=float),
            seed=int(parameters.get("seed", 61453)) + 1,
        )
        active_boundary = dict(base_boundary)
        tuner = EllipsoidMoveTuner(
            maximum_log_volume_step=settings["maximum_log_volume_step"],
            maximum_log_shape_step=settings["maximum_log_shape_step"],
            target_volume_acceptance=settings["target_volume_acceptance"],
            target_shape_acceptance=settings["target_shape_acceptance"],
        )
        run_start_step = 0

    surface_tension = (
        settings["surface_tension_millinewton_per_meter"]
        * MILLNEWTON_PER_METER_TO_HARTREE_PER_BOHR2
    )

    def cell_energy(active_axes: np.ndarray) -> float:
        return surface_tension * ellipsoid_surface_area_bohr2(active_axes)

    volume_move = EllipsoidVolumeShapeMove(
        temperature_kelvin=settings["temperature_kelvin"],
        external_pressure_hartree_per_bohr3=(
            settings["pressure_atm"] * ATMOSPHERE_TO_HARTREE_PER_BOHR3
        ),
        maximum_log_volume_step=tuner.maximum_log_volume_step,
        maximum_log_shape_step=tuner.maximum_log_shape_step,
        shape_move_probability=settings["shape_move_probability"],
    )

    def make_propagator(
        active_cell: EllipsoidCellState,
        collision_count: int = 0,
    ) -> RigidBodyBAOABLangevin:
        wall_options = dict(active_boundary.get("wall", {}))
        wall = RigidBodyEllipsoidalReflectingBoundary(
            active_cell.center_bohr,
            active_cell.semiaxes_bohr,
            active_cell.rotation,
            safety_clearance_bohr=float(wall_options.get("safety_clearance_bohr", 1.0e-6)),
            restitution=float(wall_options.get("restitution", 1.0)),
            maximum_collisions_per_drift=int(wall_options.get("maximum_collisions_per_drift", 8)),
        )
        wall.collision_count = int(collision_count)
        return RigidBodyBAOABLangevin.from_femtoseconds(
            settings["timestep_femtosecond"],
            settings["temperature_kelvin"],
            settings["friction_per_femtosecond"],
            settings["friction_per_femtosecond"],
            initial_seed=int(parameters.get("seed", 61453)),
            reflecting_boundary=wall,
        )

    propagator = make_propagator(
        cell,
        int(saved.get("active_wall_collision_count", 0)) if resume else 0,
    )
    prepared_cell_engine: dict[tuple[float, ...], tuple[Any, dict[str, Any], dict[str, Any]]] = {}

    def evaluator_factory(proposed_axes: np.ndarray) -> Any:
        proposed_boundary = variable_cell_boundary_contract(
            base_boundary,
            center_bohr=cell.center_bohr,
            semiaxes_bohr=proposed_axes,
            rotation=cell.rotation,
        )
        proposed_engine = _fresh_mifune_engine(engine, engine_record)
        proposed_ack = _configure_engine_boundary(
            proposed_engine,
            request,
            proposed_boundary,
            "MIFUNE",
        )
        prepared_cell_engine[tuple(np.asarray(proposed_axes, dtype=float))] = (
            proposed_engine,
            proposed_boundary,
            proposed_ack,
        )
        return proposed_engine

    sample_every = settings["sample_every"]
    checkpoint_every = settings["checkpoint_every_steps"]
    cell_move_every = settings["cell_move_every_steps"]
    started_at = time.monotonic()
    while int(state.step) < total_steps:
        state, diagnostics = propagator.step(state, engine)
        if int(state.step) % cell_move_every == 0:
            previous_engine = engine
            state, cell, engine, report = volume_move.attempt(
                state,
                cell,
                engine,
                evaluator_factory,
                cell_energy_hartree=cell_energy,
            )
            if int(state.step) <= settings["cell_equilibration_steps"]:
                tuner = tuner.update(report)
                volume_move = tuner.apply(volume_move)
            if engine is not previous_engine:
                completed_wall_collisions += int(propagator.reflecting_boundary.collision_count)
                key = tuple(cell.semiaxes_bohr)
                engine, active_boundary, engine_ack = prepared_cell_engine[key]
                propagator = make_propagator(cell)
            prepared_cell_engine.clear()
        _validate_fixed_solute_state(state, base_boundary)
        if int(state.step) % sample_every == 0 or int(state.step) == total_steps:
            frames.append(state.atomic_coordinates_bohr().copy())
            energies.append(float(state.energy_hartree))
            sample_steps.append(int(state.step))
            axes_samples.append(cell.semiaxes_bohr.copy())
            volume_samples.append(cell.volume_bohr3)
        if int(state.step) % checkpoint_every == 0 or int(state.step) == total_steps:
            _write_npt_trajectory(
                trajectory_path,
                base_signature,
                frames,
                energies,
                sample_steps,
                axes_samples,
                volume_samples,
            )
            _write_json(
                checkpoint_path,
                _npt_checkpoint_payload(
                    state,
                    cell,
                    tuner,
                    base_signature,
                    active_boundary,
                    engine_record,
                    engine_ack,
                    settings,
                    completed_wall_collisions,
                    int(propagator.reflecting_boundary.collision_count),
                    int(parameters.get("seed", 61453)),
                ),
            )
            elapsed = max(time.monotonic() - started_at, 1.0e-12)
            completed_this_run = max(0, int(state.step) - run_start_step)
            rate = completed_this_run / elapsed
            print(
                "MATRIX_PROGRESS "
                + json.dumps(
                    {
                        "current": int(state.step),
                        "total": total_steps,
                        "structures_produced": len(frames),
                        "accepted": int(cell.accepted_moves),
                        "best_energy": float(np.min(energies)),
                        "potential_energy": float(state.energy_hartree),
                        "temperature_kelvin": float(diagnostics.instantaneous_temperature_kelvin),
                        "cell_moves": int(cell.attempted_moves),
                        "cell_acceptance_fraction": cell.acceptance_fraction,
                        "volume_bohr3": cell.volume_bohr3,
                        "wall_collisions": (
                            completed_wall_collisions
                            + int(propagator.reflecting_boundary.collision_count)
                        ),
                        "steps_per_second": rate,
                        "eta_seconds": (
                            None
                            if rate <= 0.0
                            else max(0.0, (total_steps - int(state.step)) / rate)
                        ),
                        "checkpoint": str(checkpoint_path),
                        "detail": "MIFUNE rigid variable-cell NPT",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    frames_bohr = np.asarray(frames, dtype=float)
    energy_array = np.asarray(energies, dtype=float)
    step_array = np.asarray(sample_steps, dtype=np.int64)
    frame_angstrom = frames_bohr / ANGSTROM_TO_BOHR
    values = frame_angstrom.reshape(len(frame_angstrom), -1)
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    upper = np.where(upper > lower + 1.0e-12, upper, lower + 1.0e-12)
    structural_archive = _cypher_structural_reduction_fields(
        elements,
        frame_angstrom,
        energy_array,
        request,
    )
    collision_count = completed_wall_collisions + int(
        propagator.reflecting_boundary.collision_count
    )
    output = run_dir / "ensemble.npz"
    np.savez_compressed(
        output,
        schema=np.asarray("matrix.keymaker.owner_ensemble.v1"),
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        ensemble=np.asarray("NPT"),
        dynamics_mode=np.asarray("rigid-variable-cell-npt"),
        active_variable_values=values,
        bounds=np.column_stack((lower, upper)),
        energy_kcal_per_mol=energy_array * HARTREE_TO_KCAL_MOL,
        energy_hartree=energy_array,
        elements=np.asarray(elements, dtype="U"),
        coordinates_angstrom=frame_angstrom,
        sample_steps=step_array,
        axes_samples_angstrom=(np.asarray(axes_samples, dtype=float) / ANGSTROM_TO_BOHR),
        volume_samples_angstrom3=(np.asarray(volume_samples, dtype=float) / ANGSTROM_TO_BOHR**3),
        final_axes_angstrom=cell.semiaxes_bohr / ANGSTROM_TO_BOHR,
        pressure_atm=np.asarray(settings["pressure_atm"]),
        surface_tension_millinewton_per_meter=np.asarray(
            settings["surface_tension_millinewton_per_meter"]
        ),
        cell_moves_attempted=np.asarray(cell.attempted_moves),
        cell_moves_accepted=np.asarray(cell.accepted_moves),
        cell_acceptance_fraction=np.asarray(cell.acceptance_fraction),
        **structural_archive,
        engine_factory=np.asarray(engine_record["factory"]),
        checkpoint=np.asarray(str(checkpoint_path)),
        base_boundary_signature=np.asarray(base_signature),
        boundary_signature=np.asarray(boundary_signature(active_boundary)),
        engine_boundary_acknowledgement=np.asarray(json.dumps(dict(engine_ack), sort_keys=True)),
        random_seed=np.asarray(int(parameters.get("seed", 61453))),
        collision_count=np.asarray(collision_count),
    )
    return output


def _npt_configuration(parameters: Mapping[str, Any]) -> dict[str, Any]:
    steps = int(parameters.get("steps", 100000))
    sample_every = int(parameters.get("sample_every", max(1, min(100, steps // 1000 or 1))))
    requested_checkpoint_every = int(parameters.get("checkpoint_every_steps", 500))
    checkpoint_every = max(sample_every, requested_checkpoint_every)
    checkpoint_every -= checkpoint_every % sample_every
    checkpoint_every = max(sample_every, checkpoint_every)
    cell_move_every = int(parameters.get("cell_move_every_steps", 10))
    equilibration_steps = int(parameters.get("cell_equilibration_steps", 0))
    configuration = {
        "temperature_kelvin": float(parameters.get("temperature_kelvin", 298.15)),
        "pressure_atm": float(parameters.get("pressure_atm", 1.0)),
        "surface_tension_millinewton_per_meter": float(
            parameters.get("surface_tension_millinewton_per_meter", 0.0)
        ),
        "timestep_femtosecond": float(parameters.get("timestep_femtosecond", 0.5)),
        "friction_per_femtosecond": float(parameters.get("friction_per_femtosecond", 0.01)),
        "sample_every": sample_every,
        "checkpoint_every_steps": checkpoint_every,
        "cell_move_every_steps": cell_move_every,
        "cell_equilibration_steps": equilibration_steps,
        "maximum_log_volume_step": float(parameters.get("maximum_log_volume_step", 0.002)),
        "maximum_log_shape_step": float(parameters.get("maximum_log_shape_step", 0.002)),
        "shape_move_probability": float(parameters.get("shape_move_probability", 0.5)),
        "target_volume_acceptance": float(parameters.get("target_volume_acceptance", 0.44)),
        "target_shape_acceptance": float(parameters.get("target_shape_acceptance", 0.35)),
        "random_seed": int(parameters.get("seed", 61453)),
    }
    finite_controls = np.asarray(
        [
            value
            for key, value in configuration.items()
            if key
            not in {
                "sample_every",
                "checkpoint_every_steps",
                "cell_move_every_steps",
                "cell_equilibration_steps",
                "random_seed",
            }
        ],
        dtype=float,
    )
    if (
        steps < 1
        or np.any(~np.isfinite(finite_controls))
        or configuration["temperature_kelvin"] <= 0.0
        or configuration["pressure_atm"] < 0.0
        or configuration["surface_tension_millinewton_per_meter"] < 0.0
        or configuration["timestep_femtosecond"] <= 0.0
        or configuration["friction_per_femtosecond"] < 0.0
        or sample_every < 1
        or sample_every > steps
        or requested_checkpoint_every < 1
        or cell_move_every < 1
        or cell_move_every > steps
        or not 0 <= equilibration_steps <= steps
        or configuration["maximum_log_volume_step"] <= 0.0
        or configuration["maximum_log_shape_step"] < 0.0
        or not 0.0 <= configuration["shape_move_probability"] <= 1.0
        or not 0.0 < configuration["target_volume_acceptance"] < 1.0
        or not 0.0 < configuration["target_shape_acceptance"] < 1.0
    ):
        raise ValueError("MIFUNE NPT controls are invalid")
    return configuration


def _fresh_mifune_engine(engine: Any, engine_record: Mapping[str, Any]) -> Any:
    clone = getattr(engine, "clone_for_keymaker_boundary", None)
    if callable(clone):
        candidate = clone()
    else:
        specification = str(engine_record.get("factory", ""))
        module_name, separator, attribute = specification.partition(":")
        if not separator or not module_name or not attribute:
            raise TypeError(
                "variable-cell MIFUNE engine needs a rebuildable factory or "
                "clone_for_keymaker_boundary()"
            )
        settings: Mapping[str, Any] = {}
        source = Path(str(engine_record.get("source", ""))).expanduser()
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8"))
            record = dict(payload.get("engines", {})).get("MIFUNE", {})
            if isinstance(record, Mapping):
                raw_settings = record.get("settings", {})
                if isinstance(raw_settings, Mapping):
                    settings = raw_settings
        factory = getattr(import_module(module_name), attribute)
        candidate = factory(settings)
    if not callable(getattr(candidate, "energy_gradient", None)):
        raise TypeError("rebuilt MIFUNE engine lacks analytic energy_gradient")
    if candidate is engine:
        raise TypeError("variable-cell MIFUNE engine cloning returned the active engine")
    return candidate


def _write_npt_trajectory(
    path: Path,
    base_signature: str,
    frames: Sequence[np.ndarray],
    energies: Sequence[float],
    steps: Sequence[int],
    axes: Sequence[np.ndarray],
    volumes: Sequence[float],
) -> None:
    with atomic_output_path(path) as temporary:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                schema=np.asarray("matrix.keymaker.mifune_npt_trajectory.v1"),
                frames_bohr=np.asarray(frames, dtype=float),
                potential_energy_hartree=np.asarray(energies, dtype=float),
                sample_steps=np.asarray(steps, dtype=np.int64),
                semiaxes_bohr=np.asarray(axes, dtype=float),
                volume_bohr3=np.asarray(volumes, dtype=float),
                base_boundary_signature=np.asarray(base_signature),
            )


def _previous_npt_trajectory(
    path: Path,
    base_signature: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"NPT resume checkpoint exists without trajectory: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["schema"].item()) != "matrix.keymaker.mifune_npt_trajectory.v1"
            or str(archive["base_boundary_signature"].item()) != base_signature
        ):
            raise ValueError("stored NPT trajectory contract differs from resume")
        frames = np.asarray(archive["frames_bohr"], dtype=float)
        energies = np.asarray(archive["potential_energy_hartree"], dtype=float)
        steps = np.asarray(archive["sample_steps"], dtype=np.int64)
        axes = np.asarray(archive["semiaxes_bohr"], dtype=float)
        volumes = np.asarray(archive["volume_bohr3"], dtype=float)
    if (
        frames.ndim != 3
        or energies.shape != (len(frames),)
        or steps.shape != (len(frames),)
        or axes.shape != (len(frames), 3)
        or volumes.shape != (len(frames),)
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(energies))
        or np.any(~np.isfinite(axes))
        or np.any(~np.isfinite(volumes))
        or np.any(np.diff(steps) <= 0)
    ):
        raise ValueError("stored NPT trajectory is invalid")
    return frames, energies, steps, axes, volumes


def _npt_checkpoint_payload(
    state: RigidBodyState,
    cell: EllipsoidCellState,
    tuner: EllipsoidMoveTuner,
    base_signature: str,
    active_boundary: Mapping[str, Any],
    engine_record: Mapping[str, Any],
    engine_ack: Mapping[str, Any],
    settings: Mapping[str, Any],
    completed_wall_collisions: int,
    active_wall_collision_count: int,
    random_seed: int,
) -> dict[str, Any]:
    return {
        "schema": "matrix.keymaker.mifune_npt_checkpoint.v1",
        "mode": "rigid-variable-cell-npt",
        "base_boundary_signature": base_signature,
        "active_boundary": dict(active_boundary),
        "state": state.state_dict(),
        "cell": {
            "center_bohr": cell.center_bohr.tolist(),
            "semiaxes_bohr": cell.semiaxes_bohr.tolist(),
            "rotation": cell.rotation.tolist(),
            "rng_state": cell.rng_state,
            "attempted_moves": int(cell.attempted_moves),
            "accepted_moves": int(cell.accepted_moves),
        },
        "cell_tuner": tuner.to_dict(),
        "completed_steps": int(state.step),
        "npt_configuration": dict(settings),
        "completed_wall_collisions": int(completed_wall_collisions),
        "active_wall_collision_count": int(active_wall_collision_count),
        "engine": dict(engine_record),
        "engine_boundary_acknowledgement": dict(engine_ack),
        "random_seed": int(random_seed),
    }


def _run_rigid_mifune(
    request: Mapping[str, Any],
    run_dir: Path,
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    masses: np.ndarray,
    parameters: Mapping[str, Any],
    engine: Any,
    engine_record: Mapping[str, Any],
    engine_ack: Mapping[str, Any],
) -> Path:
    """Run fixed-intramolecular MD with restart-safe rigid reflection."""

    del coordinates, masses
    boundary = _resolved_boundary(request)
    signature = boundary_signature(boundary)
    body_coordinates, body_masses = _assembled_rigid_bodies(request)
    initial = RigidBodyState.from_body_geometries(
        tuple(value * ANGSTROM_TO_BOHR for value in body_coordinates),
        tuple(value * 1822.888486209 for value in body_masses),
        mobile_bodies=_mobile_rigid_bodies(request, len(body_coordinates)),
        rng_stream=0,
    )
    _validate_fixed_solute_state(initial, boundary)
    checkpoint_path = run_dir / "mifune-checkpoint.json"
    trajectory_path = run_dir / "mifune-trajectory.npz"
    resume = bool(parameters.get("resume", False) and checkpoint_path.is_file())
    previous_collision_count = 0
    previous_rejected_trials = 0
    previous_rescued_steps = 0
    previous_deepest_subdivision = 0
    ordinary_resume = False
    legacy_upgraded = False
    if resume:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        allow_upgrade = bool(
            dict(boundary.get("checkpoint_policy", {})).get("allow_legacy_upgrade", False)
        )
        if saved.get("schema") != "matrix.keymaker.mifune_checkpoint.v2":
            if not allow_upgrade or boundary.get("kind") == "none":
                raise ValueError(
                    "legacy MIFUNE checkpoint needs explicit boundary-upgrade authorization"
                )
            initial = _upgrade_cartesian_checkpoint(
                saved,
                tuple(value * 1822.888486209 for value in body_masses),
            )
            legacy_upgraded = True
        elif str(saved.get("boundary_signature", "")) != signature:
            raise ValueError("MIFUNE checkpoint boundary signature does not match")
        else:
            initial = RigidBodyState.from_state_dict(dict(saved["state"]))
            previous_collision_count = int(saved.get("collision_count", 0))
            previous_rejected_trials = int(saved.get("numerical_collisions_eliminated", 0))
            previous_rescued_steps = int(saved.get("rescued_steps", 0))
            previous_deepest_subdivision = int(
                saved.get("deepest_collision_subdivision", 0)
            )
            ordinary_resume = True
    _validate_fixed_solute_state(initial, boundary)
    wall: RigidBodyEllipsoidalReflectingBoundary | None = None
    if boundary.get("kind") != "none":
        wall_options = dict(boundary.get("wall", {}))
        wall = RigidBodyEllipsoidalReflectingBoundary(
            np.asarray(boundary["center_bohr"], dtype=float),
            np.asarray(boundary["semiaxes_bohr"], dtype=float),
            np.asarray(boundary["rotation"], dtype=float),
            safety_clearance_bohr=float(wall_options.get("safety_clearance_bohr", 1.0e-6)),
            restitution=float(wall_options.get("restitution", 1.0)),
            maximum_collisions_per_drift=int(wall_options.get("maximum_collisions_per_drift", 8)),
        )
        wall.collision_count = previous_collision_count
    steps = int(parameters.get("steps", 100000))
    timestep_fs = float(parameters.get("timestep_femtosecond", 0.5))
    timestep_atomic = timestep_fs * 41.34137333518211
    temperature = float(parameters.get("temperature_kelvin", 298.15))
    ensemble = str(parameters.get("ensemble", "NVT")).strip().upper()
    if ensemble == "NVE":
        propagator: Any = RigidBodyVelocityVerlet(
            timestep_atomic,
            reflecting_boundary=wall,
        )
    else:
        friction = float(parameters.get("friction_per_femtosecond", 0.01))
        propagator = RigidBodyBAOABLangevin(
            timestep_atomic,
            temperature,
            friction / 41.34137333518211,
            friction / 41.34137333518211,
            initial_seed=int(parameters.get("seed", 61453)),
            reflecting_boundary=wall,
        )
    collision_guard: RigidBodyCollisionGuard | None = None
    if bool(parameters.get("collision_guard", True)):
        collision_guard = RigidBodyCollisionGuard(
            propagator,
            minimum_interbody_distance_bohr=float(
                parameters.get("minimum_interbody_distance_angstrom", 1.0)
            )
            * ANGSTROM_TO_BOHR,
            maximum_temperature_kelvin=float(
                parameters.get(
                    "maximum_instantaneous_temperature_kelvin",
                    max(5.0 * temperature, temperature + 1000.0),
                )
            ),
            maximum_total_energy_increase_hartree=float(
                parameters.get("maximum_total_energy_increase_hartree", 0.25)
            ),
            maximum_subdivisions=int(parameters.get("maximum_collision_subdivisions", 5)),
            rejected_trial_count=previous_rejected_trials,
            rescued_step_count=previous_rescued_steps,
            deepest_subdivision=previous_deepest_subdivision,
        )
        propagator = collision_guard
    sample_every = int(parameters.get("sample_every", max(1, min(100, steps // 1000 or 1))))
    requested_checkpoint_every = int(
        parameters.get("checkpoint_every_steps", max(sample_every, 500))
    )
    checkpoint_every = max(sample_every, requested_checkpoint_every)
    checkpoint_every -= checkpoint_every % sample_every
    checkpoint_every = max(sample_every, checkpoint_every)
    state = initial
    previous_frames, previous_energies, previous_steps = _previous_rigid_trajectory(
        trajectory_path,
        signature,
        ordinary_resume,
    )
    collected_frames: list[np.ndarray] = list(previous_frames)
    collected_energies: list[float] = list(previous_energies)
    collected_steps: list[int] = list(previous_steps)
    started_at = time.monotonic()
    previous_reported_collisions = 0 if wall is None else int(wall.collision_count)
    while int(state.step) < steps:
        chunk_start = int(state.step)
        chunk_steps = min(checkpoint_every, steps - chunk_start)
        trajectory = run_dynamics(
            state,
            propagator,
            engine,
            steps=chunk_steps,
            sample_every=sample_every,
        )
        chunk_frames = list(trajectory.sampled_coordinates_bohr)
        chunk_records = trajectory.diagnostics[sample_every - 1 :: sample_every]
        collected_frames.extend(chunk_frames)
        collected_energies.extend(
            float(record.potential_energy_hartree) for record in chunk_records
        )
        collected_steps.extend(
            chunk_start + sample_every * (index + 1) for index in range(len(chunk_frames))
        )
        state = trajectory.final_state
        _validate_fixed_solute_state(state, boundary)
        _write_json(
            checkpoint_path,
            _rigid_checkpoint_payload(
                state,
                boundary,
                signature,
                wall,
                engine_record,
                engine_ack,
                checkpoint_every,
                int(parameters.get("seed", 61453)),
                collision_guard,
            ),
        )
        collision_count = 0 if wall is None else int(wall.collision_count)
        elapsed = max(time.monotonic() - started_at, 1.0e-12)
        completed_this_run = max(0, int(state.step) - int(initial.step))
        rate = completed_this_run / elapsed
        eta = None if rate <= 0.0 else max(0.0, (steps - int(state.step)) / rate)
        latest = trajectory.diagnostics[-1] if trajectory.diagnostics else None
        print(
            "MATRIX_PROGRESS "
            + json.dumps(
                {
                    "current": int(state.step),
                    "total": steps,
                    "structures_produced": len(collected_frames),
                    "accepted": len(collected_frames),
                    "best_energy": (
                        None if not collected_energies else float(np.min(collected_energies))
                    ),
                    "potential_energy": (
                        None if latest is None else float(latest.potential_energy_hartree)
                    ),
                    "temperature_kelvin": (
                        None if latest is None else float(latest.instantaneous_temperature_kelvin)
                    ),
                    "wall_collisions": collision_count,
                    "wall_collisions_since_update": (
                        collision_count - previous_reported_collisions
                    ),
                    "numerical_collisions_eliminated": (
                        0 if collision_guard is None else collision_guard.rejected_trial_count
                    ),
                    "rescued_steps": (
                        0 if collision_guard is None else collision_guard.rescued_step_count
                    ),
                    "deepest_collision_subdivision": (
                        0 if collision_guard is None else collision_guard.deepest_subdivision
                    ),
                    "steps_per_second": rate,
                    "eta_seconds": eta,
                    "checkpoint": str(checkpoint_path),
                    "detail": "MIFUNE rigid + event-driven NPBC reflection",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        previous_reported_collisions = collision_count
    frames_bohr = np.asarray(collected_frames, dtype=float)
    energies = np.asarray(collected_energies, dtype=float)
    sample_steps = np.asarray(collected_steps, dtype=np.int64)
    if not len(frames_bohr):
        frames_bohr = state.atomic_coordinates_bohr()[None, :, :]
        evaluation = engine.energy_gradient(frames_bohr[0])
        energies = np.asarray([float(evaluation.energy_hartree)], dtype=float)
        sample_steps = np.asarray([int(state.step)], dtype=np.int64)
    np.savez_compressed(
        trajectory_path,
        schema=np.asarray("matrix.keymaker.mifune_rigid_trajectory.v1"),
        frames_bohr=frames_bohr,
        potential_energy_hartree=energies,
        sample_steps=sample_steps,
        collision_count=np.asarray(0 if wall is None else wall.collision_count),
        numerical_collisions_eliminated=np.asarray(
            0 if collision_guard is None else collision_guard.rejected_trial_count
        ),
        rescued_steps=np.asarray(
            0 if collision_guard is None else collision_guard.rescued_step_count
        ),
        deepest_collision_subdivision=np.asarray(
            0 if collision_guard is None else collision_guard.deepest_subdivision
        ),
        boundary_signature=np.asarray(signature),
    )
    if legacy_upgraded or not checkpoint_path.is_file():
        _write_json(
            checkpoint_path,
            _rigid_checkpoint_payload(
                state,
                boundary,
                signature,
                wall,
                engine_record,
                engine_ack,
                checkpoint_every,
                int(parameters.get("seed", 61453)),
                collision_guard,
            ),
        )
    frames = frames_bohr / ANGSTROM_TO_BOHR
    values = frames.reshape(len(frames), -1)
    lower = np.min(values, axis=0)
    upper = np.max(values, axis=0)
    upper = np.where(upper > lower + 1.0e-12, upper, lower + 1.0e-12)
    structural_archive = _cypher_structural_reduction_fields(
        elements,
        frames,
        energies,
        request,
    )
    output = run_dir / "ensemble.npz"
    np.savez_compressed(
        output,
        schema=np.asarray("matrix.keymaker.owner_ensemble.v1"),
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        dynamics_mode=np.asarray("rigid-fixed-intramolecular"),
        active_variable_values=values,
        bounds=np.column_stack((lower, upper)),
        energy_kcal_per_mol=energies * HARTREE_TO_KCAL_MOL,
        energy_hartree=energies,
        elements=np.asarray(elements, dtype="U"),
        coordinates_angstrom=frames,
        sample_steps=sample_steps,
        **structural_archive,
        engine_factory=np.asarray(engine_record["factory"]),
        checkpoint=np.asarray(str(checkpoint_path)),
        boundary_signature=np.asarray(signature),
        engine_boundary_acknowledgement=np.asarray(json.dumps(dict(engine_ack), sort_keys=True)),
        random_seed=np.asarray(int(parameters.get("seed", 61453))),
        collision_count=np.asarray(0 if wall is None else wall.collision_count),
        numerical_collisions_eliminated=np.asarray(
            0 if collision_guard is None else collision_guard.rejected_trial_count
        ),
        rescued_steps=np.asarray(
            0 if collision_guard is None else collision_guard.rescued_step_count
        ),
    )
    if int(initial.step) >= steps:
        print(
            "MATRIX_PROGRESS "
            + json.dumps(
                {
                    "current": int(state.step),
                    "total": steps,
                    "structures_produced": len(frames),
                    "accepted": len(frames),
                    "best_energy": float(np.min(energies)),
                    "wall_collisions": (0 if wall is None else int(wall.collision_count)),
                    "eta_seconds": 0.0,
                    "checkpoint": str(checkpoint_path),
                    "detail": "MIFUNE rigid checkpoint already complete",
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return output


def _previous_rigid_trajectory(
    path: Path,
    signature: str,
    resume: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not resume:
        return (
            np.empty((0, 0, 3), dtype=float),
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
        )
    if not path.is_file():
        raise FileNotFoundError(f"rigid resume checkpoint exists without trajectory: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["schema"].item()) != "matrix.keymaker.mifune_rigid_trajectory.v1"
            or str(archive["boundary_signature"].item()) != signature
        ):
            raise ValueError("stored rigid trajectory contract differs from resume")
        frames = np.asarray(archive["frames_bohr"], dtype=float)
        energies = np.asarray(archive["potential_energy_hartree"], dtype=float).reshape(-1)
        steps = (
            np.asarray(archive["sample_steps"], dtype=np.int64).reshape(-1)
            if "sample_steps" in archive.files
            else np.arange(1, len(frames) + 1, dtype=np.int64)
        )
    if (
        frames.ndim != 3
        or len(energies) != len(frames)
        or len(steps) != len(frames)
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(energies))
        or np.any(np.diff(steps) <= 0)
    ):
        raise ValueError("stored rigid trajectory is invalid")
    return frames, energies, steps


def _rigid_checkpoint_payload(
    state: RigidBodyState,
    boundary: Mapping[str, Any],
    signature: str,
    wall: RigidBodyEllipsoidalReflectingBoundary | None,
    engine_record: Mapping[str, Any],
    engine_ack: Mapping[str, Any],
    checkpoint_every: int,
    random_seed: int,
    collision_guard: RigidBodyCollisionGuard | None,
) -> dict[str, Any]:
    return {
        "schema": "matrix.keymaker.mifune_checkpoint.v2",
        "mode": "rigid-fixed-intramolecular",
        "boundary_signature": signature,
        "boundary": dict(boundary),
        "state": state.state_dict(),
        "completed_steps": int(state.step),
        "checkpoint_every_steps": int(checkpoint_every),
        "collision_count": 0 if wall is None else int(wall.collision_count),
        "numerical_collisions_eliminated": (
            0 if collision_guard is None else collision_guard.rejected_trial_count
        ),
        "rescued_steps": (
            0 if collision_guard is None else collision_guard.rescued_step_count
        ),
        "deepest_collision_subdivision": (
            0 if collision_guard is None else collision_guard.deepest_subdivision
        ),
        "engine": dict(engine_record),
        "engine_boundary_acknowledgement": dict(engine_ack),
        "random_seed": int(random_seed),
    }


def _upgrade_cartesian_checkpoint(
    checkpoint: Mapping[str, Any],
    body_masses_electron: tuple[np.ndarray, ...],
) -> RigidBodyState:
    """Project a legacy Cartesian restart onto rigid bodies, resetting its clock."""

    if checkpoint.get("schema") != "matrix.mifune.workflow_checkpoint.v1":
        raise ValueError("unsupported legacy MIFUNE checkpoint for boundary upgrade")
    state = checkpoint.get("state")
    if not isinstance(state, Mapping) or state.get("schema") != (
        "matrix.mifune.cartesian_state.v1"
    ):
        raise ValueError("legacy MIFUNE checkpoint lacks a Cartesian state")
    coordinates = np.asarray(state["coordinates_bohr"], dtype=float)
    velocities = np.asarray(state["velocities_bohr_per_atomic_time"], dtype=float)
    masses = np.asarray(state["masses_electron"], dtype=float)
    mobile = np.asarray(state["mobile_atoms"], dtype=bool)
    expected_masses = np.concatenate(body_masses_electron)
    if (
        coordinates.shape != velocities.shape
        or coordinates.shape != (len(expected_masses), 3)
        or masses.shape != expected_masses.shape
        or mobile.shape != expected_masses.shape
        or not np.all(mobile)
        or not np.allclose(masses, expected_masses, rtol=1.0e-10, atol=1.0e-8)
    ):
        raise ValueError(
            "legacy Cartesian checkpoint cannot be projected onto requested rigid bodies"
        )
    geometries: list[np.ndarray] = []
    body_velocities: list[np.ndarray] = []
    angular_momenta: list[np.ndarray] = []
    offset = 0
    for body_masses in body_masses_electron:
        count = len(body_masses)
        geometry = coordinates[offset : offset + count]
        atom_velocities = velocities[offset : offset + count]
        total_mass = float(np.sum(body_masses))
        center = np.sum(body_masses[:, None] * geometry, axis=0) / total_mass
        center_velocity = np.sum(body_masses[:, None] * atom_velocities, axis=0) / total_mass
        relative = geometry - center
        relative_velocity = atom_velocities - center_velocity
        geometries.append(geometry)
        body_velocities.append(center_velocity)
        angular_momenta.append(
            np.sum(
                np.cross(relative, body_masses[:, None] * relative_velocity),
                axis=0,
            )
        )
        offset += count
    projected = RigidBodyState.from_body_geometries(
        tuple(geometries),
        body_masses_electron,
        linear_velocities_bohr_per_atomic_time=np.asarray(body_velocities),
        angular_momenta_atomic=np.asarray(angular_momenta),
        rng_state=state.get("rng_state"),
        rng_stream=int(state.get("rng_stream", 0)),
    )
    return projected


def _assembled_rigid_bodies(
    request: Mapping[str, Any],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    geometries: list[np.ndarray] = []
    masses: list[np.ndarray] = []
    molecules = [item for item in request.get("molecules", []) if isinstance(item, Mapping)]
    packing = dict(_resolved_boundary(request).get("packing", {}))
    for atoms, coordinates in assembled_molecular_instances(molecules, packing=packing):
        atom_masses = []
        for symbol in atoms:
            number = atomic_number(symbol)
            if number is None:
                raise ValueError(f"unknown element in rigid MD geometry: {symbol}")
            atom_masses.append(float(atomic_mass(number)))
        geometries.append(np.asarray(coordinates, dtype=float))
        masses.append(np.asarray(atom_masses, dtype=float))
    return tuple(geometries), tuple(masses)


def _mobile_rigid_bodies(request: Mapping[str, Any], body_count: int) -> np.ndarray:
    """Return the immutable KEYMAKER mobility mask for rigid MD bodies."""

    boundary = _resolved_boundary(request)
    packing = dict(boundary.get("packing", {}))
    mobile = np.ones(int(body_count), dtype=bool)
    for index in packing.get("solute_body_indices", ()):
        value = int(index)
        if value < 0 or value >= body_count:
            raise ValueError("solute body index lies outside the rigid assembly")
        mobile[value] = False
    return mobile


def _validate_fixed_solute_state(
    state: RigidBodyState,
    boundary: Mapping[str, Any],
) -> None:
    """Verify the frozen solute pose on construction, propagation and restart."""

    packing = boundary.get("packing")
    if not isinstance(packing, Mapping) or packing.get("schema") != (
        "matrix.keymaker.solvated_ellipsoid.v1"
    ):
        return
    indices = tuple(int(value) for value in packing.get("solute_body_indices", ()))
    if indices != (0,):
        raise ValueError("the immutable solution-MD protocol requires solute body zero")
    expected_mobile = np.ones(len(state.mobile_bodies), dtype=bool)
    expected_mobile[0] = False
    if not np.array_equal(state.mobile_bodies, expected_mobile):
        raise ValueError("solution-MD restart changed the immutable solute mobility mask")
    if (
        np.any(state.linear_velocities_bohr_per_atomic_time[0] != 0.0)
        or np.any(state.angular_momenta_atomic[0] != 0.0)
    ):
        raise ValueError("the fixed solution-MD solute acquired linear or angular momentum")
    instances = packing.get("instances")
    if not isinstance(instances, Sequence) or not instances:
        raise ValueError("solution-MD packing lacks its frozen solute instance")
    reference = np.asarray(instances[0]["coordinates_angstrom"], dtype=float)
    actual = state.atomic_coordinates_bohr()[: len(reference)] / ANGSTROM_TO_BOHR
    if reference.shape != actual.shape or not np.allclose(
        actual,
        reference,
        atol=2.0e-11,
        rtol=0.0,
    ):
        raise ValueError(
            "solution-MD solute translated, rotated or changed relative to its "
            "immutable initial principal-axis pose"
        )


def _assembled_initial_geometry(
    request: Mapping[str, Any],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    elements: list[str] = []
    coordinates: list[np.ndarray] = []
    masses: list[float] = []
    molecules = [item for item in request.get("molecules", []) if isinstance(item, Mapping)]
    packing = dict(_resolved_boundary(request).get("packing", {}))
    for atoms, packed_coordinates in assembled_molecular_instances(
        molecules, packing=packing
    ):
        coordinates.append(np.asarray(packed_coordinates, dtype=float))
        elements.extend(atoms)
        for symbol in atoms:
            number = atomic_number(symbol)
            if number is None:
                raise ValueError(f"unknown element in MD geometry: {symbol}")
            masses.append(float(atomic_mass(number)))
    if not coordinates:
        raise ValueError("MIFUNE request contains no molecular geometry")
    return tuple(elements), np.vstack(coordinates), np.asarray(masses, dtype=float)


def _active_variable_contract(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    selected = list(dict(request.get("search", {})).get("coordinates", []))
    if selected:
        return [
            {
                "id": str(item["id"]),
                "kind": str(item.get("kind", "torsion")),
                "bounds": [-np.pi, np.pi],
                "periodic": str(item.get("kind", "")) == "torsion",
                "block": "",
            }
            for item in selected
        ]
    molecule_count = int(request["molecule_count"])
    contract = []
    pose_policy = dict(dict(request.get("search", {})).get("pose_policy", {}))
    translation_mode = str(pose_policy.get("translation_coordinates", "spherical-shell"))
    radial_bounds = pose_policy.get("centroid_distance_bounds_angstrom", [2.6, 5.2])
    if (
        not isinstance(radial_bounds, Sequence)
        or len(radial_bounds) != 2
        or float(radial_bounds[1]) <= float(radial_bounds[0])
    ):
        raise ValueError("intermolecular centroid-distance bounds are invalid")
    maximum_rotation = np.deg2rad(float(pose_policy.get("maximum_rotation_degrees", 118.0)))
    if not 0.0 < maximum_rotation <= np.pi:
        raise ValueError("maximum intermolecular rotation must be in (0, 180] degrees")
    for molecule in range(1, molecule_count):
        block = f"molecule-{molecule + 1}"
        if translation_mode == "spherical-shell":
            contract.extend(
                (
                    {
                        "id": f"{block}:centroid-distance",
                        "kind": "translation-radius",
                        "bounds": [
                            float(radial_bounds[0]),
                            float(radial_bounds[1]),
                        ],
                        "periodic": False,
                        "block": block,
                    },
                    {
                        "id": f"{block}:direction-cos-polar",
                        "kind": "translation-direction-cosine",
                        "bounds": [-1.0, 1.0],
                        "periodic": False,
                        "block": block,
                    },
                    {
                        "id": f"{block}:direction-azimuth",
                        "kind": "translation-azimuth",
                        "bounds": [-np.pi, np.pi],
                        "periodic": True,
                        "block": block,
                    },
                )
            )
        elif translation_mode == "cartesian":
            for axis in "xyz":
                contract.append(
                    {
                        "id": f"{block}:translation-{axis}",
                        "kind": "translation",
                        "bounds": [-4.0, 4.0],
                        "periodic": False,
                        "block": block,
                    }
                )
        else:
            raise ValueError(f"unknown intermolecular translation coordinates: {translation_mode}")
        for axis in "xyz":
            contract.append(
                {
                    "id": f"{block}:rotation-{axis}",
                    "kind": "rotation",
                    "bounds": [-maximum_rotation, maximum_rotation],
                    "periodic": False,
                    "block": block,
                }
            )
    if not contract:
        raise ValueError("the request has no active variables")
    return contract


def _periodic_indices(variables: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    return tuple(index for index, item in enumerate(variables) if item["periodic"])


def _rotation_blocks(
    variables: Sequence[Mapping[str, Any]],
) -> tuple[tuple[int, int, int], ...]:
    groups: dict[str, list[int]] = {}
    for index, item in enumerate(variables):
        if item["kind"] == "rotation":
            groups.setdefault(str(item["block"]), []).append(index)
    return tuple(tuple(values) for values in groups.values())


def _cypher_structural_reduction_fields(
    elements: Sequence[str],
    structures: np.ndarray,
    energies: np.ndarray,
    request: Mapping[str, Any],
    *,
    eligible_mask: np.ndarray | None = None,
    feature_network_signatures: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Run CYPHER's first-stage structural reduction on a sampler trajectory."""

    contract = dict(dict(request.get("analysis", {})).get("structural_reduction", {}))
    signatures = None
    if feature_network_signatures is not None:
        if len(feature_network_signatures) != len(structures):
            raise ValueError("CYPHER feature-network signatures do not match structures")
        codes: dict[str, int] = {}
        signatures = np.asarray(
            [[codes.setdefault(str(signature), len(codes))] for signature in feature_network_signatures],
            dtype=int,
        )
    reduction = reduce_molecular_structural_ensemble(
        elements,
        structures,
        energies,
        list(request.get("molecules", [])),
        eligible_mask=eligible_mask,
        partition_signatures=signatures,
        rmsd_threshold_angstrom=float(contract.get("rmsd_threshold_angstrom", 0.35)),
    )
    return {
        "structural_representative_indices": reduction.representative_indices,
        "structural_assignment": reduction.assignment,
        "structural_populations": reduction.populations,
        "structural_partition_signatures": reduction.partition_signatures,
        "structural_rmsd_threshold_angstrom": np.asarray(reduction.rmsd_threshold_angstrom),
    }


def _load_engine_for_request(
    owner: str,
    request: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Select a native LINK/xTB engine before consulting site configuration."""

    if os.environ.get(f"MATRIX_KEYMAKER_{owner}_ENGINE", "").strip():
        return _load_engine(owner)
    level = str(
        dict(request.get("evaluation", {})).get("level")
        or dict(request.get("parameters", {})).get("energy_level", "")
    ).strip()
    if owner == "SENTINEL" and level in {"GFN-FF", "GFN2-xTB"}:
        specification = "matrix_gui.owner_engines.link_engine:build_engine"
        factory = getattr(import_module("matrix_gui.owner_engines.link_engine"), "build_engine")
        return factory({}), {
            "factory": specification,
            "source": "MATRIX built-in LINK/xTB engine",
        }
    return _load_engine(owner)


def _load_engine(owner: str) -> tuple[Any, dict[str, Any]]:
    variable = f"MATRIX_KEYMAKER_{owner}_ENGINE"
    specification = os.environ.get(variable, "").strip()
    settings: Mapping[str, Any] = {}
    source = variable
    if not specification:
        path = Path(
            os.environ.get(
                "MATRIX_KEYMAKER_ENGINE_CONFIG",
                Path.home() / ".config" / "MATRIX" / "engines.json",
            )
        ).expanduser()
        if not path.is_file():
            raise RuntimeError(
                f"{owner} bridge installed, but no LINK/ZAFF engine is configured; "
                f"set {variable} or create {path}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != ENGINE_CONFIG_SCHEMA:
            raise ValueError(f"unsupported engine configuration: {path}")
        record = dict(payload.get("engines", {})).get(owner, {})
        if not isinstance(record, Mapping):
            raise ValueError(f"invalid {owner} engine configuration")
        specification = str(record.get("factory", "")).strip()
        raw_settings = record.get("settings", {})
        settings = raw_settings if isinstance(raw_settings, Mapping) else {}
        source = str(path)
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(f"{owner} engine factory must have form module:callable")
    factory = getattr(import_module(module_name), attribute)
    engine = factory(settings)
    required = "energy_gradient" if owner == "MIFUNE" else "evaluate_batch"
    if not callable(getattr(engine, required, None)):
        raise TypeError(f"LINK/ZAFF engine must implement {required}")
    return engine, {"factory": specification, "source": source}


def _request(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.keymaker.simulation_request.v1":
        raise ValueError("unsupported KEYMAKER simulation request")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_json_write(path, payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KEYMAKER scientific-owner bridge")
    parser.add_argument("owner", choices=("sentinel", "mifune"))
    parser.add_argument(
        "request",
        nargs="?",
        type=Path,
        default=os.environ.get("MATRIX_SIMULATION_REQUEST", ""),
    )
    args = parser.parse_args(argv)
    if not str(args.request):
        parser.error("request path or MATRIX_SIMULATION_REQUEST is required")
    if args.owner == "sentinel":
        output = run_sentinel_bridge(args.request)
    else:
        output = run_mifune_bridge(args.request)
    print(f"output: {output}", flush=True)
    return 0


def sentinel_main(argv: Sequence[str] | None = None) -> int:
    return main(["sentinel", *(sys.argv[1:] if argv is None else argv)])


def mifune_main(argv: Sequence[str] | None = None) -> int:
    return main(["mifune", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ENGINE_CONFIG_SCHEMA",
    "mifune_main",
    "run_mifune_bridge",
    "run_sentinel_bridge",
    "sentinel_main",
]
