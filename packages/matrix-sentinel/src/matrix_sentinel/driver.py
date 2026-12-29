from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from matrix_core import atomic_json_write

from .archive import update_objective_archives
from .features import feature_constraint_violation, feature_objective_hartree
from .genetic import coordinate_specs_from_contract
from .strategies import PointEvaluation, strategy_from_config


def run_protocol_cycle(
    request_path: Path | str,
    response_path: Path | str,
    config_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    calculator_id: str = "link-default",
) -> dict[str, object]:
    """Run one idempotent SENTINEL strategy cycle over the frozen v1 wire contract."""

    request_file = Path(request_path)
    response_file = Path(response_path)
    request = json.loads(request_file.read_text(encoding="utf-8"))
    _validate_request_envelope(request)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("SENTINEL strategy config must be a JSON object")
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    root = (
        Path(state_dir) if state_dir is not None else request_file.parent.parent / "sentinel_state"
    )
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "sampling_strategy.json"
    transaction_file = root / f"transaction_{request['transaction_id'].replace(':', '_')}.json"
    if transaction_file.is_file():
        saved = json.loads(transaction_file.read_text(encoding="utf-8"))
        _write_json_atomic(response_file, saved)
        return saved

    active = request["coordinate_contract"]["active_variables"]
    reference = tuple(float(value) for value in active["reference_values"])
    basin_hopping = str(config.get("strategy", "")).strip().lower().replace("_", "-") in {
        "basin-hopping", "bh",
    }
    if basin_hopping:
        if request.get("capabilities", {}).get("cartesian_local_minimization") is not True:
            raise ValueError("basin hopping requires LINK Cartesian local-minimization support")
        cartesian = request["points"][0]["cartesian"]
        atoms = tuple(cartesian["atoms"])
        if len(atoms) < 3 or len(set(atoms)) != 1:
            raise ValueError("basin hopping requires a homogeneous cluster of >= 3 atoms")
        reference = tuple(np.asarray(cartesian["coordinates_angstrom"], dtype=float).ravel())
    strategy = strategy_from_config(
        config,
        reference,
        variable_labels=tuple(str(label) for label in active["variable_labels"]),
        coordinate_specs=coordinate_specs_from_contract(active),
    )
    if state_file.is_file():
        saved_state = json.loads(state_file.read_text(encoding="utf-8"))
        if saved_state.get("strategy") != str(config.get("strategy", "")):
            raise ValueError("SENTINEL checkpoint strategy differs from configuration")
        if saved_state.get("coordinate_contract_sha256") != request["coordinate_contract_sha256"]:
            raise ValueError("SENTINEL checkpoint belongs to another coordinate contract")
        saved_config_sha256 = saved_state.get("configuration_sha256")
        if saved_config_sha256 is not None and saved_config_sha256 != config_sha256:
            raise ValueError("SENTINEL checkpoint configuration has changed")
        loader = getattr(strategy, "load_state_dict", None)
        if loader is None:
            raise TypeError("sampling strategy does not support restart")
        loader(saved_state.get("state", {}))
    objective_evaluations = _evaluations_from_request(request, config=config)
    strategy.update(objective_evaluations)
    update_objective_archives(
        root,
        request,
        tuple(
            evaluation
            for evaluation in objective_evaluations
            if not (_delayed_acceptance_enabled(config) and evaluation.point_id.endswith("-screen"))
        ),
        config=config,
    )
    proposals = strategy.propose()
    next_points = []
    for proposal in proposals:
        point = {
            "point_id": proposal.point_id,
            "evaluation_owner": "link",
            "calculator_id": proposal.calculator_id or calculator_id,
            "requested_properties": list(strategy.requested_properties),
        }
        if basin_hopping:
            point["cartesian_coordinates_angstrom"] = np.asarray(proposal.values).reshape(-1, 3).tolist()
            point["local_optimization"] = config.get("local_optimizer", {})
        else:
            point["labels"] = active["variable_labels"]
            point["variable_values"] = list(proposal.values)
        next_points.append(point)
    response: dict[str, object] = {
        "schema": "matrix.link.sentinel.response.v1",
        "protocol_version": "1.1" if basin_hopping else "1.0",
        "run_id": request["run_id"],
        "transaction_id": request["transaction_id"],
        "cycle": request["cycle"],
        "status": "continue" if proposals else "complete",
        "evaluations": [],
        "next_points": next_points,
    }
    checkpoint = {
        "strategy": str(config.get("strategy", "")),
        "coordinate_contract_sha256": request["coordinate_contract_sha256"],
        "configuration_sha256": config_sha256,
        "state": strategy.state_dict(),
        "last_objective_evaluations": [
            {
                "point_id": evaluation.point_id,
                "physical_energy_hartree": evaluation.physical_energy_hartree,
                "feature_energy_hartree": evaluation.feature_energy_hartree,
                "objective_energy_hartree": evaluation.energy_hartree,
                "physical_reweight_log": evaluation.physical_reweight_log,
                "features": [
                    {
                        "name": name,
                        "value": value,
                        "contribution_hartree": contribution,
                    }
                    for name, value, contribution in evaluation.features
                ],
                "observables": dict(evaluation.observables),
            }
            for evaluation in objective_evaluations
        ],
    }
    _write_json_atomic(state_file, checkpoint)
    _write_json_atomic(transaction_file, response)
    _write_json_atomic(response_file, response)
    return response


def _evaluations_from_request(
    request: dict[str, Any],
    *,
    config: dict[str, object],
) -> tuple[PointEvaluation, ...]:
    evaluations: list[PointEvaluation] = []
    for point in request.get("points", []):
        basin_hopping = str(config.get("strategy", "")).strip().lower().replace("_", "-") in {
            "basin-hopping", "bh",
        }
        properties = point.get("properties", {})
        energy = properties.get("energy_hartree", point.get("energy_hartree"))
        if energy is not None and point.get("status", "completed") == "completed":
            if basin_hopping:
                if point["point_id"] == "reference":
                    continue  # the unrelaxed bootstrap geometry is not a basin minimum
                if point.get("execution", {}).get("local_optimization", {}).get("converged") is not True:
                    raise ValueError("basin hopping requires a converged LINK local minimum")
            feature_energy, features = feature_objective_hartree(
                point,
                config=config,
                cycle=int(request.get("cycle", 0)),
            )
            gradient = properties.get("active_variable_gradient_hartree")
            active = point.get("active_variables", {})
            values = active.get("values") if isinstance(active, dict) else None
            if basin_hopping:
                values = np.asarray(point["cartesian"]["coordinates_angstrom"], dtype=float).ravel()
            evaluations.append(
                PointEvaluation(
                    str(point["point_id"]),
                    float(energy) + feature_energy,
                    (None if gradient is None else tuple(float(value) for value in gradient)),
                    None if values is None else tuple(float(value) for value in values),
                    physical_energy_hartree=float(energy),
                    feature_energy_hartree=feature_energy,
                    features=features,
                    observables=_named_observables(properties),
                    physical_reweight_log=(
                        feature_energy / _point_temperature_hartree(str(point["point_id"]), config)
                    ),
                    constraint_violation=float(
                        properties.get("constraint_violation", 0.0)
                    )
                    + feature_constraint_violation(features, config=config),
                )
            )
    return tuple(evaluations)


def _named_observables(properties: Mapping[str, object]) -> tuple[tuple[str, float], ...]:
    raw = properties.get("observables", {})
    if not isinstance(raw, Mapping):
        raise ValueError("LINK observables must be an object of named scalar values")
    values = {str(name): float(value) for name, value in raw.items()}
    for name in ("volume_angstrom3", "cavity_volume_angstrom3", "dipole_magnitude_debye"):
        if name in properties:
            values[name] = float(properties[name])
    dipole = properties.get("dipole_debye")
    if dipole is not None:
        vector = np.asarray(dipole, dtype=float)
        if vector.shape != (3,) or np.any(~np.isfinite(vector)):
            raise ValueError("dipole_debye must contain three finite components")
        values.setdefault("dipole_magnitude_debye", float(np.linalg.norm(vector)))
        for axis, value in zip(("x", "y", "z"), vector, strict=True):
            values.setdefault(f"dipole_{axis}_debye", float(value))
    if any(not np.isfinite(value) for value in values.values()):
        raise ValueError("LINK named observables must be finite")
    return tuple(sorted(values.items()))


def _point_temperature_hartree(
    point_id: str,
    config: Mapping[str, object],
) -> float:
    import re

    scalar, levels = _temperature_values(config)
    if levels is None:
        return scalar
    match = re.search(r"-w(\d+)(?:-|$)", point_id)
    walker = 0 if match is None else int(match.group(1))
    replicas = int(config.get("replicas_per_temperature", 1))
    return levels[min(len(levels) - 1, walker // max(1, replicas))]


def _temperature_values(
    config: Mapping[str, object],
) -> tuple[float, tuple[float, ...] | None]:
    factor = 3.166811563e-6
    if isinstance(config.get("temperatures_hartree"), list):
        levels = tuple(float(value) for value in config["temperatures_hartree"])  # type: ignore[index]
        return levels[0], levels
    if isinstance(config.get("temperatures_kelvin"), list):
        levels = tuple(float(value) * factor for value in config["temperatures_kelvin"])  # type: ignore[index]
        return levels[0], levels
    if config.get("temperature_kelvin") is not None:
        return float(config["temperature_kelvin"]) * factor, None
    return float(config.get("temperature_hartree", 1.0e-3)), None


def _delayed_acceptance_enabled(config: Mapping[str, object]) -> bool:
    raw = config.get("delayed_acceptance", False)
    return bool(raw.get("enabled", True)) if isinstance(raw, dict) else bool(raw)


def _validate_request_envelope(request: object) -> None:
    if not isinstance(request, dict) or request.get("schema") != "matrix.link.sentinel.request.v1":
        raise ValueError("unsupported LINK-SENTINEL request")
    for key in (
        "run_id",
        "transaction_id",
        "cycle",
        "coordinate_contract_sha256",
        "coordinate_contract",
    ):
        if key not in request:
            raise ValueError(f"LINK-SENTINEL request lacks {key}")


def _write_json_atomic(path: Path, payload: object) -> None:
    atomic_json_write(path, payload, allow_nan=False)
