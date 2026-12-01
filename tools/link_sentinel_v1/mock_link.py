#!/usr/bin/env python3
"""Standalone LINK protocol mock for testing a SENTINEL adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import uuid
from pathlib import Path

from protocol_validator import validate_request, validate_response


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sentinel-command",
        required=True,
        help="Command template containing {request}, {response}, {run_dir} and {cycle}",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    contract = _contract()
    digest = hashlib.sha256(
        json.dumps(contract, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_id = str(uuid.uuid4())
    points = [_point("reference", [0.0, 0.0], owner="link")]
    seen: set[str] = set()

    for cycle in range(args.cycles):
        cycle_dir = args.run_dir / f"cycle_{cycle:04d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        identifiers = {point["point_id"] for point in points}
        if identifiers & seen:
            raise ValueError("SENTINEL reused a point_id")
        seen.update(identifiers)
        request = {
            "schema": "matrix.link.sentinel.request.v1",
            "protocol_version": "1.0",
            "sender": "LINK",
            "receiver": "SENTINEL",
            "run_id": run_id,
            "transaction_id": f"{run_id}:{cycle:04d}",
            "cycle": cycle,
            "coordinate_contract_sha256": digest,
            "restart": {"resumed": False, "attempt": 1},
            "capabilities": {
                "batch": True,
                "partial_optimization": True,
                "scans": ["one-dimensional", "multidimensional"],
                "link_calculators": ["link-default"],
                "driver_owned_calculators": True,
            },
            "coordinate_contract": contract,
            "units": {
                "cartesian_coordinates": "angstrom",
                "energy": "hartree",
                "cartesian_gradient": "hartree/bohr",
                "cartesian_hessian": "hartree/bohr^2",
                "sonic_gradient": "hartree/SONIC-unit",
                "sonic_hessian": "hartree/SONIC-unit^2",
            },
            "points": points,
        }
        validate_request(request)
        request_path = cycle_dir / "request.json"
        response_path = cycle_dir / "response.json"
        request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        command = [
            token.format(
                request=request_path,
                response=response_path,
                run_dir=args.run_dir,
                cycle=cycle,
            )
            for token in shlex.split(args.sentinel_command)
        ]
        subprocess.run(command, check=True, timeout=args.timeout)
        response = validate_response(
            json.loads(response_path.read_text(encoding="utf-8")), request
        )
        if response["status"] == "complete":
            print(f"conformant completion after {cycle + 1} cycles")
            return 0
        points = [
            _point(
                raw["point_id"],
                _displacements(raw, contract),
                owner=raw.get("evaluation_owner", "link"),
                properties=raw.get("requested_properties", ["energy"]),
                calculator_id=raw.get("calculator_id"),
            )
            for raw in response["next_points"]
        ]
    raise RuntimeError("SENTINEL did not complete within --cycles")


def _contract():
    active = {
        "schema": "matrix.link.active_variables.v1",
        "variable_labels": ["r_OH", "bend"],
        "reference_values": [0.96, 1.82],
        "variables": [
            {"name": "r_OH", "kind": "sonic", "coordinate": "Stre0001"},
            {"name": "bend", "kind": "sonic", "coordinate": "Bend0001"},
        ],
        "sonic_labels": ["Stre0001", "Bend0001"],
        "sonic_from_variable_displacements": [[1.0, 0.0], [0.0, 1.0]],
        "projection_residuals": [0.0, 0.0],
        "frozen_policy": "all SONIC directions outside the mapped active subspace",
    }
    return {
        "pes_exploration": {
            "mode": "PES_EXPLORATION",
            "retained_group": "C1",
            "sonic_symmetry": "C1_UNSYMMETRIZED",
            "pointwise_oracle_symmetry": True,
            "pointwise_cartesian_symmetrization": True,
            "separate_exocyclic_torsions": True,
        },
        "active_variables": active,
        "sonic": {
            "labels": active["sonic_labels"],
            "reference_values": active["reference_values"],
            "value_semantics": "absolute SONIC values",
            "displacement_semantics": "relative to the frozen reference contract",
        },
    }


def _displacements(point, contract):
    reference = contract["active_variables"]["reference_values"]
    if "variable_displacements" in point:
        return list(point["variable_displacements"])
    if "variable_values" in point:
        return [value - origin for value, origin in zip(point["variable_values"], reference)]
    if "sonic_displacements" in point:
        return list(point["sonic_displacements"])
    if "sonic_values" in point:
        return [value - origin for value, origin in zip(point["sonic_values"], reference)]
    group = point.get("active_variables", point.get("sonic", {}))
    if "displacements" in group:
        return list(group["displacements"])
    return [value - origin for value, origin in zip(group["values"], reference)]


def _point(
    point_id,
    displacement,
    *,
    owner,
    properties=("energy",),
    calculator_id=None,
):
    values = [0.96 + displacement[0], 1.82 + displacement[1]]
    energy = -75.0 + 0.5 * sum(value * value for value in displacement)
    available = owner == "link"
    return {
        "point_id": point_id,
        "status": "completed" if available else "geometry_ready",
        "evaluation_owner": owner,
        "calculator_id": calculator_id or ("link-default" if available else "sentinel"),
        "requested_properties": list(properties),
        "active_variables": {
            "labels": ["r_OH", "bend"],
            "values": values,
            "displacements": displacement,
        },
        "sonic": {
            "labels": ["Stre0001", "Bend0001"],
            "values": values,
            "displacements": displacement,
        },
        "cartesian": {
            "atoms": ["O", "H", "H"],
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, values[0]],
                [0.92, 0.0, -0.24],
            ],
        },
        "point_symmetry": {
            "point_group": "C1",
            "operation_count": 1,
            "projection_status": "NOT_APPLICABLE_C1",
            "projection_max_displacement_angstrom": 0.0,
            "projection_rms_displacement_angstrom": 0.0,
        },
        "properties": {
            "energy_hartree": energy if available and "energy" in properties else None,
            "cartesian_gradient_hartree_per_bohr": None,
            "cartesian_hessian_hartree_per_bohr2": None,
            "sonic_gradient_hartree": None,
            "sonic_hessian_hartree": None,
            "active_variable_gradient_hartree": None,
            "active_variable_hessian_hartree": None,
            "sonic_hessian_semantics": (
                "linearized congruence; gradient-curvature term omitted"
            ),
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
