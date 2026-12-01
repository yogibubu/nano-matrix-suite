#!/usr/bin/env python3
"""Deterministic SENTINEL protocol mock; it contains no genetic algorithm."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import time

from protocol_validator import validate_request, validate_response


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument(
        "--mode",
        choices=("scan-1d", "scan-2d", "partial", "batch", "restart"),
        default="scan-1d",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--driver-owned", action="store_true")
    parser.add_argument("--calculator-id", default="link-default")
    parser.add_argument("--fail-once", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()
    request = validate_request(json.loads(args.request.read_text(encoding="utf-8")))
    if args.sleep > 0.0:
        time.sleep(args.sleep)
    state_dir = args.request.parent.parent / "sentinel_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    marker = state_dir / "fail_once.seen"
    if args.fail_once and not marker.exists():
        marker.write_text("intentional deterministic interruption\n", encoding="utf-8")
        raise SystemExit(75)

    evaluations = _driver_evaluations(request["points"]) if args.driver_owned else []
    if int(request["cycle"]) == 0:
        response = _continuing_response(request, args, evaluations)
    else:
        response = _envelope(request, "complete")
        response["evaluations"] = evaluations
        response["next_points"] = []
    validate_response(response, request)
    temporary = args.response.with_suffix(args.response.suffix + ".tmp")
    temporary.write_text(
        json.dumps(response, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.response)
    return 0


def _continuing_response(request, args, evaluations):
    labels = request["coordinate_contract"]["active_variables"]["variable_labels"]
    reference = request["coordinate_contract"]["active_variables"]["reference_values"]
    vectors = _vectors(args.mode, reference, args.batch_size)
    owner = "driver" if args.driver_owned else "link"
    response = _envelope(request, "continue")
    response["evaluations"] = evaluations
    response["next_points"] = [
        {
            "point_id": f"{args.mode}-{index:04d}",
            "labels": labels,
            "variable_values": vector,
            "evaluation_owner": owner,
            "calculator_id": "sentinel-harmonic" if owner == "driver" else args.calculator_id,
            "requested_properties": ["energy"],
        }
        for index, vector in enumerate(vectors)
    ]
    return response


def _vectors(mode, reference, batch_size):
    if mode in {"scan-1d", "restart"}:
        offsets = (-0.02, 0.0, 0.02)
        return [_offset(reference, {0: value}) for value in offsets]
    if mode == "scan-2d":
        if len(reference) < 2:
            raise ValueError("scan-2d needs at least two active variables")
        return [
            _offset(reference, {0: first, 1: second})
            for first, second in itertools.product((-0.01, 0.01), repeat=2)
        ]
    if mode == "partial":
        return [_offset(reference, {0: 0.015})]
    if batch_size < 2:
        raise ValueError("batch-size must be at least two")
    center = 0.5 * (batch_size - 1)
    return [_offset(reference, {0: 0.005 * (index - center)}) for index in range(batch_size)]


def _offset(reference, changes):
    values = [float(value) for value in reference]
    for index, offset in changes.items():
        values[index] += offset
    return values


def _driver_evaluations(points):
    evaluations = []
    for point in points:
        if point["evaluation_owner"] != "driver":
            continue
        displacement = point["active_variables"]["displacements"]
        evaluations.append(
            {
                "point_id": point["point_id"],
                "status": "completed",
                "energy_hartree": -75.0 + 0.5 * sum(value * value for value in displacement),
            }
        )
    return evaluations


def _envelope(request, status):
    return {
        "schema": "matrix.link.sentinel.response.v1",
        "protocol_version": "1.0",
        "run_id": request["run_id"],
        "transaction_id": request["transaction_id"],
        "cycle": request["cycle"],
        "status": status,
    }


if __name__ == "__main__":
    raise SystemExit(main())
