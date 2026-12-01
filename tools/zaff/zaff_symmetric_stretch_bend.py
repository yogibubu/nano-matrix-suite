#!/usr/bin/env python3
"""Acquire the two local XH2 K_ssbb terms from eight QM gradients."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZAFF_TWO_MODE_QUARTIC_SCHEMA,
    ZaffAnharmonicPointRequest,
    ZaffAnharmonicPointResult,
    ZaffSonicTaylorRuntime,
    build_two_mode_quartic_requests,
    cartesian_gradient_to_internal,
    evaluate_zaff_sonic_polynomial,
    fit_residual_k_ssbb,
    identify_local_symmetric_stretch_bend_pairs,
    load_force_field,
)
from matrix_smith import evaluate_gic_values  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    _common_model_arguments(prepare)
    prepare.add_argument("--run-dir", type=Path, required=True)
    prepare.add_argument("--bond-step", type=float, default=0.01)
    prepare.add_argument("--bend-step", type=float, default=0.02)

    run = subparsers.add_parser("run")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--xyzin", type=Path, required=True)
    run.add_argument(
        "--machine", "--host", dest="machine", default="", help="configured logical machine name"
    )
    run.add_argument("--engine", choices=("gdv", "gdv32", "g16"), default="gdv")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--nproc", type=int, default=2)
    run.add_argument("--memory", default="6GB")
    run.add_argument("--timeout-seconds", type=float, default=3600.0)

    collect = subparsers.add_parser("collect")
    _common_model_arguments(collect)
    collect.add_argument("--run-dir", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--csv", type=Path, required=True)
    return parser


def _common_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--xyzin", type=Path, required=True)
    parser.add_argument("--zaff", type=Path, required=True)


def main() -> int:
    args = _parser().parse_args()
    if args.command == "prepare":
        return _prepare(args)
    if args.command == "run":
        return _run(args)
    return _collect(args)


def _prepare(args: argparse.Namespace) -> int:
    force_field = load_force_field(args.zaff)
    runtime = ZaffSonicTaylorRuntime(force_field, args.xyzin)
    pairs = identify_local_symmetric_stretch_bend_pairs(
        runtime.definition, force_field.atoms
    )
    if tuple(pair.identifier for pair in pairs) != ("CH2_CENTER_5", "NH2_CENTER_6"):
        raise ValueError(
            "glycine targeted acquisition expected canonical CH2_CENTER_5 and NH2_CENTER_6"
        )
    requests = build_two_mode_quartic_requests(
        runtime.definition,
        force_field.atoms,
        force_field.reference_coordinates_angstrom,
        pairs,
        bond_displacement_angstrom=args.bond_step,
        bend_displacement_radian=args.bend_step,
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for request in requests:
        directory = args.run_dir / request.point_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "request.json").write_text(
            json.dumps(request.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "schema": ZAFF_TWO_MODE_QUARTIC_SCHEMA,
        "status": "PREPARED",
        "selection": "ONLY_LOCAL_TOTAL_SYMMETRIC_XH2_STRETCH_MATCHED_H_X_H_BEND",
        "hessian_count": 0,
        "gradient_count": len(requests),
        "pairs": [pair.to_dict() for pair in pairs],
        "point_ids": [request.point_id for request in requests],
        "bond_displacement_angstrom": args.bond_step,
        "symmetric_stretch_displacement_angstrom": np.sqrt(2.0) * args.bond_step,
        "bend_displacement_radian": args.bend_step,
    }
    (args.run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"pairs": len(pairs), "gradients": len(requests)}, indent=2))
    return 0


def _run(args: argparse.Namespace) -> int:
    request_paths = sorted(args.run_dir.glob("*/request.json"))
    if len(request_paths) != 8:
        raise ValueError(f"targeted XH2 acquisition requires 8 requests; found {len(request_paths)}")
    remote_directory = "matrix/inputs/glycine_anharmonic/two_mode_quartic"

    def execute(request_path: Path) -> str:
        response_path = request_path.with_name("response.json")
        command = (
            sys.executable,
            str(ROOT / "tools" / "zaff" / "zaff_remote_gaussian_point.py"),
            str(request_path),
            str(response_path),
            "--xyzin",
            str(args.xyzin),
            "--machine",
            str(args.machine),
            "--engine",
            str(args.engine),
            "--remote-input-directory",
            remote_directory,
            "--nproc",
            str(args.nproc),
            "--memory",
            str(args.memory),
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--poll-seconds",
            "10",
        )
        subprocess.run(command, check=True)
        return request_path.parent.name

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(request_paths)))) as pool:
        completed = tuple(pool.map(execute, request_paths))
    print(json.dumps({"completed": list(completed), "engine": args.engine}, indent=2))
    return 0


def _collect(args: argparse.Namespace) -> int:
    force_field = load_force_field(args.zaff)
    runtime = ZaffSonicTaylorRuntime(force_field, args.xyzin)
    pairs = identify_local_symmetric_stretch_bend_pairs(
        runtime.definition, force_field.atoms
    )
    pair_by_identifier = {pair.identifier: pair for pair in pairs}
    samples_by_pair: dict[str, list[dict[str, object]]] = {
        identifier: [] for identifier in pair_by_identifier
    }
    sample_rows: list[dict[str, object]] = []
    for request_path in sorted(args.run_dir.glob("*/request.json")):
        response_path = request_path.with_name("response.json")
        if not response_path.exists():
            raise FileNotFoundError(f"missing targeted gradient result: {response_path}")
        request = ZaffAnharmonicPointRequest.from_dict(
            json.loads(request_path.read_text(encoding="utf-8"))
        )
        response = ZaffAnharmonicPointResult.from_dict(
            json.loads(response_path.read_text(encoding="utf-8"))
        )
        metadata = dict(request.constraints[0])
        pair = pair_by_identifier[str(metadata["pair_identifier"])]
        coordinates = np.asarray(response.coordinates_angstrom, dtype=float)
        qm_gradient = cartesian_gradient_to_internal(
            runtime.definition,
            coordinates,
            response.cartesian_gradient_hartree_per_bohr,
        )
        values = np.asarray(
            evaluate_gic_values(runtime.definition, coordinates_angstrom=coordinates), dtype=float
        )
        displacement = values - runtime.reference_values
        displacement[runtime.periodic] = (
            displacement[runtime.periodic] + np.pi
        ) % (2.0 * np.pi) - np.pi
        baseline = evaluate_zaff_sonic_polynomial(
            displacement,
            runtime.quadratic,
            runtime.cubic,
            runtime.diagonal_quartic,
        ).gradient_internal
        residual = qm_gradient - baseline
        residual_s = float(pair.stretch_direction @ residual)
        residual_b = float(residual[pair.bend_coordinate_index])
        sample = {
            "point_id": request.point_id,
            "s_displacement_angstrom": float(metadata["s_displacement_angstrom"]),
            "b_displacement_radian": float(metadata["b_displacement_radian"]),
            "residual_gradient_s_hartree_per_angstrom": residual_s,
            "residual_gradient_b_hartree_per_radian": residual_b,
            "qm_gradient_s_hartree_per_angstrom": float(pair.stretch_direction @ qm_gradient),
            "qm_gradient_b_hartree_per_radian": float(qm_gradient[pair.bend_coordinate_index]),
            "baseline_gradient_s_hartree_per_angstrom": float(
                pair.stretch_direction @ baseline
            ),
            "baseline_gradient_b_hartree_per_radian": float(
                baseline[pair.bend_coordinate_index]
            ),
        }
        samples_by_pair[pair.identifier].append(sample)
        sample_rows.append({"pair_identifier": pair.identifier, **sample})

    fits = [
        fit_residual_k_ssbb(pair, samples_by_pair[pair.identifier]) for pair in pairs
    ]
    report = {
        "schema": ZAFF_TWO_MODE_QUARTIC_SCHEMA,
        "status": "COMPILED",
        "selection": {
            "included": "LOCAL_TOTAL_SYMMETRIC_XH2_STRETCH_x_MATCHED_H_X_H_BEND",
            "antisymmetric_stretch_bend_terms": "ASSUMED_NEGLIGIBLE",
            "hessians": 0,
            "gradient_points_per_pair": 4,
            "all_other_sonic_coordinates": "FIXED_AT_REFERENCE",
        },
        "pairs": [pair.to_dict() for pair in pairs],
        "fits": [fit.to_dict() for fit in fits],
        "samples": sample_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    columns = tuple(sample_rows[0]) if sample_rows else ()
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sample_rows)
    print(json.dumps({fit.pair_identifier: fit.to_dict() for fit in fits}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
