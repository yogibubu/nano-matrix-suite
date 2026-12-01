"""Top-level, restartable MIFUNE trajectory workflow."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from matrix_core import atomic_json_write

from .bias import CollectiveVariableBiasedEvaluator, biased_evaluator_from_config
from .capabilities import DynamicsRequirements
from .cartesian import (
    BAOABLangevin,
    CartesianEllipsoidalReflectingBoundary,
    CSVRVelocityVerlet,
    CartesianState,
    DistanceConstraint,
    EnergyGradientEvaluator,
    VelocityVerlet,
)
from .runner import run_dynamics
from .events import BondOrderEventDetector
from matrix_smith import RepresentationRequest


@dataclass(frozen=True)
class DynamicsWorkflowResult:
    output_path: Path
    checkpoint_path: Path
    completed_steps: int
    sampled_frames: int
    biased: bool


def run_configured_dynamics(
    initial_state_path: str | Path,
    output_path: str | Path,
    config: Mapping[str, object],
    evaluator: EnergyGradientEvaluator,
    *,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    progress: Callable[[CartesianState, object, int, object], None] | None = None,
) -> DynamicsWorkflowResult:
    """Run an executable MD/umbrella/metadynamics job from one contract."""

    initial_path = Path(initial_state_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    checkpoint = (
        output.with_suffix(output.suffix + ".checkpoint.json")
        if checkpoint_path is None
        else Path(checkpoint_path).expanduser().resolve()
    )
    if not initial_path.is_file():
        raise FileNotFoundError(initial_path)
    state = _read_initial_state(initial_path, config=config)
    biased: CollectiveVariableBiasedEvaluator | None = None
    if config.get("biases") is not None:
        biased = biased_evaluator_from_config(evaluator, config)
        active_evaluator: EnergyGradientEvaluator = biased
    else:
        active_evaluator = evaluator
    event_detector = _event_detector_from_config(config)
    if resume:
        state, saved_bias, saved_metadata, saved_events = _read_checkpoint(checkpoint)
        requested_metadata = config.get("checkpoint_metadata")
        if saved_metadata != requested_metadata:
            raise ValueError("MIFUNE checkpoint metadata differs from request")
        if biased is None and saved_bias is not None:
            raise ValueError("checkpoint contains a bias but the current config does not")
        if biased is not None:
            if saved_bias is None:
                raise ValueError("biased dynamics checkpoint lacks bias state")
            biased.load_state_dict(saved_bias)
        if (event_detector is None) != (saved_events is None):
            raise ValueError("MIFUNE connectivity-event configuration differs from checkpoint")
        if event_detector is not None:
            restored = BondOrderEventDetector.from_state_dict(dict(saved_events))
            settings = ("atoms", "formed_threshold", "broken_threshold", "persistence", "dedup_window")
            requested = event_detector.state_dict()
            stored = restored.state_dict()
            if any(requested[key] != stored[key] for key in settings):
                raise ValueError("MIFUNE connectivity-event settings differ from checkpoint")
            event_detector = restored
    propagator = _propagator_from_config(config)
    requested_steps = int(config.get("steps", 1000))
    remaining_steps = (
        max(0, requested_steps - int(state.step))
        if config.get("resume_horizon") == "total"
        else requested_steps
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    sample_every = int(config.get("sample_every", 1))
    checkpoint_every = max(
        sample_every,
        int(config.get("checkpoint_every_steps", max(remaining_steps, 1))),
    )
    checkpoint_every -= checkpoint_every % sample_every
    checkpoint_every = max(sample_every, checkpoint_every)
    append = bool(resume and output.is_file())
    sampled_frames = (
        _trajectory_frame_count(output) if append else 0
    )
    if append and event_detector is not None:
        with np.load(output, allow_pickle=False) as previous:
            if "events_json" not in previous.files or len(previous["events_json"]) != len(event_detector.events):
                raise ValueError("MIFUNE connectivity-event history differs from trajectory")
    while remaining_steps > 0:
        chunk_steps = min(checkpoint_every, remaining_steps)
        trajectory = run_dynamics(
            state,
            propagator,
            active_evaluator,
            steps=chunk_steps,
            sample_every=sample_every,
            requirements=_requirements_from_config(config),
            representation_request=_representation_request_from_config(config),
            event_detector=event_detector,
        )
        sampled_frames = _write_trajectory(
            output,
            trajectory,
            append=append,
            event_detection_enabled=event_detector is not None,
        )
        append = True
        state = trajectory.final_state
        remaining_steps -= chunk_steps
        _write_checkpoint(
            checkpoint,
            state,
            None if biased is None else biased.state_dict(),
            config.get("checkpoint_metadata"),
            None if event_detector is None else event_detector.state_dict(),
        )
        if progress is not None:
            progress(state, trajectory, sampled_frames, propagator)
    if not checkpoint.is_file():
        _write_checkpoint(
            checkpoint,
            state,
            None if biased is None else biased.state_dict(),
            config.get("checkpoint_metadata"),
            None if event_detector is None else event_detector.state_dict(),
        )
    return DynamicsWorkflowResult(
        output,
        checkpoint,
        int(state.step),
        sampled_frames,
        biased is not None,
    )


def _event_detector_from_config(config: Mapping[str, object]) -> BondOrderEventDetector | None:
    raw = config.get("connectivity_events")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("MIFUNE connectivity_events must be an object")
    atoms = raw.get("atoms")
    if not isinstance(atoms, list) or not atoms or not all(isinstance(atom, str) for atom in atoms):
        raise ValueError("MIFUNE connectivity events require ordered atoms")
    return BondOrderEventDetector(
        atoms,
        formed_threshold=float(raw.get("formed_threshold", 0.30)),
        broken_threshold=float(raw.get("broken_threshold", 0.20)),
        persistence=int(raw.get("persistence", 2)),
        dedup_window=int(raw.get("dedup_window", 25)),
    )


def _representation_request_from_config(
    config: Mapping[str, object],
) -> RepresentationRequest | None:
    """Translate the optional workflow representation block once, at the boundary."""

    raw = config.get("representation")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("MIFUNE representation configuration must be a mapping")
    return RepresentationRequest(
        mode=str(raw.get("mode", "PERIODIC_EMBEDDING")),
        purpose=str(raw.get("purpose", "GLOBAL_PES")),
        continuous=bool(raw.get("continuous", True)),
    )


def _read_initial_state(
    path: Path,
    *,
    config: Mapping[str, object],
) -> CartesianState:
    with np.load(path, allow_pickle=False) as archive:
        coordinates = _array(archive, "coordinates_bohr", ndim=2)
        velocities = (
            _array(archive, "velocities_bohr_per_atomic_time", ndim=2)
            if "velocities_bohr_per_atomic_time" in archive.files
            else np.zeros_like(coordinates)
        )
        masses = _array(archive, "masses_electron", ndim=1)
        mobile = (
            np.asarray(archive["mobile_atoms"], dtype=bool)
            if "mobile_atoms" in archive.files
            else np.ones(len(coordinates), dtype=bool)
        )
    if (
        coordinates.shape != (len(masses), 3)
        or velocities.shape != coordinates.shape
        or mobile.shape != masses.shape
    ):
        raise ValueError("initial MIFUNE arrays have inconsistent shapes")
    return CartesianState(
        coordinates,
        velocities,
        masses,
        mobile,
        rng_stream=int(config.get("rng_stream", 0)),
    )


def _propagator_from_config(config: Mapping[str, object]) -> object:
    raw = config.get("integrator", {})
    if not isinstance(raw, Mapping):
        raise ValueError("integrator must be an object")
    kind = str(raw.get("kind", "velocity-verlet")).strip().lower().replace("_", "-")
    time_step = float(raw.get("time_step_atomic", 1.0))
    constraints = _constraints(raw)
    common = {
        "constraints": constraints,
        "reflecting_boundary": _reflecting_boundary(config),
    }
    if kind in {"velocity-verlet", "nve"}:
        return VelocityVerlet(time_step, **common)
    if kind in {"baoab", "baoab-langevin", "langevin"}:
        return BAOABLangevin(
            time_step,
            temperature_kelvin=float(raw["temperature_kelvin"]),
            friction_per_atomic_time=float(raw["friction_per_atomic_time"]),
            initial_seed=int(raw.get("seed", 0)),
            **common,
        )
    if kind in {"csvr", "csvr-velocity-verlet", "nvt"}:
        return CSVRVelocityVerlet(
            time_step,
            temperature_kelvin=float(raw["temperature_kelvin"]),
            relaxation_time_atomic=float(raw["relaxation_time_atomic"]),
            initial_seed=int(raw.get("seed", 0)),
            **common,
        )
    raise ValueError(f"unknown MIFUNE integrator: {kind}")


def _reflecting_boundary(
    config: Mapping[str, object],
) -> CartesianEllipsoidalReflectingBoundary | None:
    raw = config.get("boundary", {})
    if not isinstance(raw, Mapping) or raw.get("kind", "none") == "none":
        return None
    wall = raw.get("wall", {})
    if not isinstance(wall, Mapping):
        raise ValueError("MIFUNE boundary wall must be an object")
    return CartesianEllipsoidalReflectingBoundary(
        np.asarray(raw["center_bohr"], dtype=float),
        np.asarray(raw["semiaxes_bohr"], dtype=float),
        np.asarray(raw["rotation"], dtype=float),
        safety_clearance_bohr=float(
            wall.get("safety_clearance_bohr", 1.0e-6)
        ),
        restitution=float(wall.get("restitution", 1.0)),
        maximum_collisions_per_drift=int(
            wall.get("maximum_collisions_per_drift", 8)
        ),
    )


def _constraints(config: Mapping[str, object]) -> tuple[DistanceConstraint, ...]:
    raw = config.get("constraints", [])
    if not isinstance(raw, list):
        raise ValueError("integrator constraints must be a list")
    return tuple(
        DistanceConstraint(
            int(item["left"]),
            int(item["right"]),
            float(item["distance_bohr"]),
        )
        for item in raw
        if isinstance(item, Mapping)
    )


def _requirements_from_config(config: Mapping[str, object]) -> DynamicsRequirements:
    raw = config.get("requirements", {})
    if not isinstance(raw, Mapping):
        raise ValueError("requirements must be an object")
    return DynamicsRequirements(
        persistent_long_range=bool(raw.get("persistent_long_range", False)),
        dynamic_pair_list=bool(raw.get("dynamic_pair_list", False)),
        thread_safe=bool(raw.get("thread_safe", False)),
    )


def _write_trajectory(
    path: Path,
    trajectory: object,
    *,
    append: bool = False,
    event_detection_enabled: bool = False,
) -> int:
    records = tuple(trajectory.sampled_bias_records)
    names = tuple(
        sorted(
            {
                str(name)
                for record in records
                for name in dict(record.get("collective_variables", {}))
            }
        )
    )
    collective_values = np.asarray(
        [
            [
                float(dict(record.get("collective_variables", {})).get(name, np.nan))
                for name in names
            ]
            for record in records
        ],
        dtype=float,
    ).reshape(len(records), len(names))
    diagnostics = tuple(trajectory.diagnostics)
    payload = {
        "schema": np.asarray("matrix.mifune.trajectory.v1"),
        "sampler": np.asarray("MOLECULAR_DYNAMICS"),
        "metadata_json": np.asarray(json.dumps(getattr(trajectory, "metadata", {}) or {}, sort_keys=True)),
        "frames_bohr": np.asarray(
            trajectory.sampled_coordinates_bohr, dtype=float
        ).reshape(-1, np.asarray(trajectory.final_state.coordinates_bohr).shape[0], 3),
        "sample_steps": np.asarray(
            [record.get("step", 0) for record in records],
            dtype=np.int64,
        ),
        "collective_variable_names": np.asarray(names, dtype="U"),
        "collective_variable_values": collective_values,
        "physical_energy_hartree": np.asarray(
            [record.get("physical_energy_hartree", np.nan) for record in records],
            dtype=float,
        ),
        "bias_energy_hartree": np.asarray(
            [record.get("bias_energy_hartree", np.nan) for record in records],
            dtype=float,
        ),
        "sampled_potential_energy_hartree": np.asarray(
            [
                record.get("physical_energy_hartree", np.nan)
                + record.get("bias_energy_hartree", 0.0)
                for record in records
            ],
            dtype=float,
        ),
        "potential_energy_hartree": np.asarray(
            [record.potential_energy_hartree for record in diagnostics],
            dtype=float,
        ),
        "kinetic_energy_hartree": np.asarray(
            [record.kinetic_energy_hartree for record in diagnostics],
            dtype=float,
        ),
        "temperature_kelvin": np.asarray(
            [record.instantaneous_temperature_kelvin for record in diagnostics],
            dtype=float,
        ),
    }
    if event_detection_enabled:
        payload["events_json"] = np.asarray(
            [json.dumps(event.__dict__, sort_keys=True) for event in trajectory.events], dtype="U",
        )
        payload["event_frames_bohr"] = np.asarray(
            trajectory.event_frames_bohr, dtype=float,
        ).reshape(-1, np.asarray(trajectory.final_state.coordinates_bohr).shape[0], 3)
    if append and path.is_file():
        with np.load(path, allow_pickle=False) as previous:
            if (
                str(previous["schema"].item()) != "matrix.mifune.trajectory.v1"
                or not np.array_equal(
                    previous["collective_variable_names"],
                    payload["collective_variable_names"],
                )
            ):
                raise ValueError("stored MIFUNE trajectory differs from resume")
            if ("events_json" in previous.files) != event_detection_enabled:
                raise ValueError("stored MIFUNE event mode differs from resume")
            for key in (
                "frames_bohr",
                "sample_steps",
                "collective_variable_values",
                "physical_energy_hartree",
                "bias_energy_hartree",
                "potential_energy_hartree",
                "kinetic_energy_hartree",
                "temperature_kelvin",
            ):
                payload[key] = np.concatenate(
                    (np.asarray(previous[key]), np.asarray(payload[key])),
                    axis=0,
                )
            previous_sampled = (
                np.asarray(previous["sampled_potential_energy_hartree"])
                if "sampled_potential_energy_hartree" in previous.files
                else np.asarray(previous["physical_energy_hartree"])
                + np.asarray(previous["bias_energy_hartree"])
            )
            payload["sampled_potential_energy_hartree"] = np.concatenate(
                (
                    previous_sampled,
                    payload["sampled_potential_energy_hartree"],
                )
            )
            if event_detection_enabled:
                for key in ("events_json", "event_frames_bohr"):
                    payload[key] = np.concatenate(
                        (np.asarray(previous[key]), np.asarray(payload[key])), axis=0,
                    )
    np.savez_compressed(path, **payload)
    return int(len(payload["frames_bohr"]))


def _write_checkpoint(
    path: Path,
    state: CartesianState,
    bias_state: Mapping[str, object] | None,
    metadata: object = None,
    event_state: Mapping[str, object] | None = None,
) -> None:
    payload = {
        "schema": "matrix.mifune.workflow_checkpoint.v1",
        "state": state.state_dict(),
        "bias": bias_state,
        "metadata": metadata,
        "connectivity_events": event_state,
    }
    atomic_json_write(path, payload)


def _trajectory_frame_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"].item()) != "matrix.mifune.trajectory.v1":
            raise ValueError("unsupported MIFUNE trajectory during resume")
        return int(len(archive["frames_bohr"]))


def _read_checkpoint(
    path: Path,
) -> tuple[CartesianState, Mapping[str, object] | None, object, Mapping[str, object] | None]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.mifune.workflow_checkpoint.v1":
        raise ValueError("unsupported MIFUNE workflow checkpoint")
    state = payload.get("state")
    bias = payload.get("bias")
    events = payload.get("connectivity_events")
    if not isinstance(state, dict) or (
        bias is not None and not isinstance(bias, Mapping)
    ) or (events is not None and not isinstance(events, Mapping)):
        raise ValueError("invalid MIFUNE workflow checkpoint")
    return CartesianState.from_state_dict(state), bias, payload.get("metadata"), events


def _array(
    archive: np.lib.npyio.NpzFile,
    name: str,
    *,
    ndim: int,
) -> np.ndarray:
    if name not in archive.files:
        raise ValueError(f"initial MIFUNE archive lacks {name}")
    value = np.asarray(archive[name], dtype=float)
    if value.ndim != ndim or np.any(~np.isfinite(value)):
        raise ValueError(f"initial MIFUNE field {name} is invalid")
    return value
