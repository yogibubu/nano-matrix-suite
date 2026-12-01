#!/usr/bin/env python3
"""Prepare, run and fit a pole-safe ZAFF RPck energy/gradient scan."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZaffAnharmonicPointRequest,
    ZaffAnharmonicPointResult,
    ZaffForceField,
    attach_ring_puckering_surfaces,
    build_ring_puckering_geometry_scan,
    build_ring_puckering_scan_plan,
    build_zaff_anharmonic_plan,
    build_zaff_local_sonic_definition,
    fit_ring_puckering_surface,
    native_components_from_ring_puckering_point,
    ring_puckering_charts_from_anharmonic_model,
)
from matrix_chem import read_enriched_xyz  # noqa: E402
from matrix_gaussian import write_gaussian_point_input  # noqa: E402


SCHEMA = "matrix.zaff.ring_puckering_scan.v1"
DEFAULT_ROUTE = "#p B3LYP/6-31G(d) Force Int=UltraFine SCF=(Tight,XQC)"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("xyzin", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--ring-index", type=int, default=0)
    prepare.add_argument("--route", default=DEFAULT_ROUTE)
    prepare.add_argument("--nproc", type=int, default=2)
    prepare.add_argument("--memory", default="4GB")
    prepare.add_argument(
        "--amplitude-scale",
        action="append",
        type=float,
        help="repeat to prepare multiple radial shells; default: 1.0",
    )
    prepare.add_argument("--azimuth-count", type=int)
    prepare.add_argument("--polar-count", type=int, default=7)
    prepare.add_argument(
        "--landmarks-only",
        action="store_true",
        help="for a six-ring, retain only the two chair poles and one equatorial point",
    )
    prepare.add_argument(
        "--low-chair-only",
        action="store_true",
        help="for a six-ring, retain the priority-atom-low chair on every radial shell",
    )
    prepare.add_argument(
        "--reference-phase-only",
        action="store_true",
        help="retain the angular point closest to the reference direction on every radial shell",
    )
    prepare.add_argument(
        "--relaxed",
        action="store_true",
        help="optimize all coordinates except the three frozen native RPck components",
    )

    run = commands.add_parser("run")
    run.add_argument("scan_directory", type=Path)
    run.add_argument(
        "--machine", "--host", dest="machine", default="", help="configured logical machine name"
    )
    run.add_argument("--engine", choices=("xtb", "gdv", "gdv32", "g16"), default="xtb")
    run.add_argument("--xtb-gfn", choices=("0", "1", "2"), default="2")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--remote-input-directory", default="matrix/inputs/ring_puckering")
    run.add_argument("--poll-seconds", type=float, default=20.0)
    run.add_argument("--timeout-seconds", type=float, default=1800.0)

    fit = commands.add_parser("fit")
    fit.add_argument("scan_directory", type=Path)
    fit.add_argument("--surface-output", type=Path)
    fit.add_argument("--field", type=Path)
    fit.add_argument("--field-output", type=Path)
    fit.add_argument("--polynomial-degree", type=int, default=4)
    fit.add_argument(
        "--basis-kind",
        choices=(
            "LEGACY_RING_INVARIANTS",
            "REGULAR_CARTESIAN_POLYNOMIAL",
        ),
        default="LEGACY_RING_INVARIANTS",
        help=(
            "diagnostic RPck surface only; production ring terms use compact TEAM+ "
            "valence--torsion couplings"
        ),
    )
    fit.add_argument("--radial-scale", type=float)
    fit.add_argument("--gradient-weight-radian", type=float, default=0.15)
    fit.add_argument("--cross-validation-folds", type=int, default=5)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "prepare":
        return _prepare(args)
    if args.command == "run":
        return _run(args)
    return _fit(args)


def _prepare(args: argparse.Namespace) -> int:
    source = args.xyzin.resolve()
    geometry = read_enriched_xyz(source)
    definition, definition_audit = build_zaff_local_sonic_definition(source)
    reference = np.asarray(geometry.coordinates_angstrom, dtype=float)
    model = build_zaff_anharmonic_plan(definition, reference)
    charts = ring_puckering_charts_from_anharmonic_model(model)
    if args.ring_index < 0 or args.ring_index >= len(charts):
        raise ValueError("ring index is outside the available RPck charts")
    chart = charts[args.ring_index]
    reference_native = np.asarray(
        [model.coordinates[index].reference_value for index in chart.source_coordinate_indices]
    )
    amplitude_scales = tuple(args.amplitude_scale or (1.0,))
    plan = build_ring_puckering_scan_plan(
        chart,
        reference_native,
        amplitude_scales=amplitude_scales,
        azimuth_count=args.azimuth_count,
        polar_count=args.polar_count,
    )
    selectors = (args.landmarks_only, args.low_chair_only, args.reference_phase_only)
    if sum(bool(value) for value in selectors) > 1:
        raise ValueError("ring angular subset selectors are mutually exclusive")
    if args.landmarks_only:
        if chart.ring_size != 6:
            raise ValueError("landmark-only acquisition currently requires a six-membered ring")
        north = min(plan, key=lambda point: float(point.polar_radian))
        south = max(plan, key=lambda point: float(point.polar_radian))
        equatorial = min(
            plan,
            key=lambda point: (
                abs(float(point.polar_radian) - 0.5 * np.pi),
                abs(float(point.azimuth_radian)),
            ),
        )
        plan = (north, equatorial, south)
    if args.low_chair_only:
        if chart.ring_size != 6:
            raise ValueError("low-chair-only acquisition requires a six-membered ring")
        plan = tuple(
            point
            for point in plan
            if point.polar_radian is not None
            and np.isclose(float(point.polar_radian), np.pi, atol=1.0e-12, rtol=0.0)
        )
    if args.reference_phase_only:
        reference_direction = reference_native / np.linalg.norm(reference_native)
        selected = []
        for amplitude in sorted({float(point.amplitude) for point in plan}):
            shell = [
                point for point in plan if np.isclose(point.amplitude, amplitude, atol=1.0e-12)
            ]
            selected.append(
                max(
                    shell,
                    key=lambda point: float(
                        np.dot(
                            np.asarray(native_components_from_ring_puckering_point(chart, point))
                            / float(point.amplitude),
                            reference_direction,
                        )
                    ),
                )
            )
        plan = tuple(selected)
    realized = build_ring_puckering_geometry_scan(definition, reference, chart, points=plan)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    point_records = []
    for item in realized:
        point_directory = output / item.scan_point.identifier.lower()
        point_directory.mkdir(parents=True, exist_ok=True)
        request = ZaffAnharmonicPointRequest(
            point_id=item.scan_point.identifier.lower(),
            purpose=(
                "RING_PUCKERING_CONSTRAINED_RELAXATION"
                if args.relaxed
                else "RING_PUCKERING_VERTICAL_ENERGY_GRADIENT"
            ),
            atoms=tuple(geometry.atoms),
            coordinates_angstrom=item.coordinates_angstrom,
            operation=(
                "CONSTRAINED_OPTIMIZATION_THEN_ENERGY_GRADIENT"
                if args.relaxed
                else "ENERGY_GRADIENT"
            ),
            constraints=tuple(
                {
                    "basis": "SONIC_LOCAL_RPCK",
                    "coordinate_index": index,
                    "coordinate_identifier": name,
                    "target_value": value,
                    "unit": "radian",
                }
                for index, name, value in zip(
                    chart.source_coordinate_indices,
                    chart.source_coordinate_names,
                    item.target_native_components,
                    strict=True,
                )
            ),
        )
        request_path = point_directory / "request.json"
        request_path.write_text(json.dumps(request.to_dict(), indent=2) + "\n", encoding="utf-8")
        write_gaussian_point_input(
            point_directory / f"{request.point_id}.gjf",
            request.atoms,
            request.coordinates_angstrom,
            route=args.route,
            title=f"ZAFF {source.stem} RPck scan {request.point_id}",
            link0=(
                f"%chk={request.point_id}.chk",
                f"%nprocshared={args.nproc}",
                f"%mem={args.memory}",
            ),
            ensure_force=re.search(r"\bfreq\b", args.route, flags=re.IGNORECASE) is None,
        )
        point_records.append(
            {
                **item.to_dict(),
                "request": str(request_path.relative_to(output)),
                "response": str((point_directory / "response.json").relative_to(output)),
                "gaussian_input": str(
                    (point_directory / f"{request.point_id}.gjf").relative_to(output)
                ),
            }
        )
    manifest = {
        "schema": SCHEMA,
        "status": "PREPARED",
        "source_xyzin": str(source),
        "route": args.route,
        "nproc": args.nproc,
        "memory": args.memory,
        "amplitude_scales": list(amplitude_scales),
        "azimuth_count": args.azimuth_count,
        "polar_count": args.polar_count,
        "landmarks_only": args.landmarks_only,
        "low_chair_only": args.low_chair_only,
        "reference_phase_only": args.reference_phase_only,
        "surface_kind": "ADIABATIC_CONSTRAINED" if args.relaxed else "VERTICAL_FROZEN_SONIC",
        "definition_audit": dict(definition_audit),
        "chart": {
            "ring_atoms": list(chart.ring_atoms),
            "source_coordinate_indices": list(chart.source_coordinate_indices),
            "source_coordinate_names": list(chart.source_coordinate_names),
            "priority_atom": chart.priority_atom,
            "azimuthal_periodicity": chart.azimuthal_periodicity,
            "polar_periodicity": chart.polar_periodicity,
            "symmetry_number": chart.symmetry_number,
            "barrier_seed_kcal_mol": chart.barrier_seed_kcal_mol,
        },
        "reference_native_components": reference_native.tolist(),
        "point_count": len(point_records),
        "points": point_records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "point_count": len(point_records)}, indent=2))
    return 0


def _run(args: argparse.Namespace) -> int:
    directory = args.scan_directory.resolve()
    manifest = _load_manifest(directory)
    driver = ROOT / "tools" / "zaff" / "zaff_remote_gaussian_point.py"

    def execute(point: dict[str, object]) -> str:
        request = directory / str(point["request"])
        response = directory / str(point["response"])
        if response.is_file():
            return f"cached:{request.parent.name}"
        if args.engine == "xtb":
            return _run_xtb_point(request, response, gfn=args.xtb_gfn)
        command = [
            sys.executable,
            str(driver),
            str(request),
            str(response),
            "--xyzin",
            str(manifest["source_xyzin"]),
            "--machine",
            args.machine,
            "--engine",
            args.engine,
            "--remote-input-directory",
            f"{args.remote_input_directory}/{directory.name}",
            "--route",
            str(manifest["route"]),
            "--nproc",
            str(manifest["nproc"]),
            "--memory",
            str(manifest["memory"]),
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--poll-seconds",
            str(args.poll_seconds),
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        return f"completed:{request.parent.name}"

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        for status in pool.map(execute, manifest["points"]):
            print(status, flush=True)
    completed = sum((directory / str(point["response"])).is_file() for point in manifest["points"])
    manifest["status"] = "ACQUIRED" if completed == manifest["point_count"] else "PARTIAL"
    manifest["completed_point_count"] = completed
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if completed == manifest["point_count"] else 1


def _run_xtb_point(request_path: Path, response_path: Path, *, gfn: str) -> str:
    from matrix_xtb import read_xtb_point_result, run_xtb_job, write_xtb_point_input

    request = ZaffAnharmonicPointRequest.from_dict(
        json.loads(request_path.read_text(encoding="utf-8"))
    )
    point_directory = request_path.parent
    input_path = write_xtb_point_input(
        point_directory / "xtb.xyz",
        request.atoms,
        request.coordinates_angstrom,
    )
    run = run_xtb_job(
        point_directory,
        input_path=input_path,
        timeout=300.0,
        env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        extra_args=("--gfn", str(gfn), "--grad"),
    )
    if run.success is not True:
        raise RuntimeError(run.message)
    point = read_xtb_point_result(run.output_path, geometry=input_path)
    result = ZaffAnharmonicPointResult(
        point_id=request.point_id,
        energy_hartree=point.energy_hartree,
        cartesian_gradient_hartree_per_bohr=point.gradient_hartree_per_bohr,
        coordinates_angstrom=request.coordinates_angstrom,
        metadata={
            "engine": "xtb",
            "method": f"GFN{gfn}-xTB",
            "output": str(run.output_path.name),
        },
    )
    response_path.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return f"completed:{request_path.parent.name}"


def _fit(args: argparse.Namespace) -> int:
    directory = args.scan_directory.resolve()
    manifest = _load_manifest(directory)
    from matrix_architect import ZaffRingPuckeringChart

    chart_data = manifest["chart"]
    chart = ZaffRingPuckeringChart(
        ring_atoms=tuple(chart_data["ring_atoms"]),
        source_coordinate_indices=tuple(chart_data["source_coordinate_indices"]),
        source_coordinate_names=tuple(chart_data["source_coordinate_names"]),
        priority_atom=int(chart_data["priority_atom"]),
        azimuthal_periodicity=int(chart_data["azimuthal_periodicity"]),
        polar_periodicity=chart_data["polar_periodicity"],
        symmetry_number=int(chart_data["symmetry_number"]),
        barrier_seed_kcal_mol=float(chart_data["barrier_seed_kcal_mol"]),
    )
    native = []
    energies = []
    gradients_native = []
    optimized_component_deviations = []
    definition, _audit = build_zaff_local_sonic_definition(Path(manifest["source_xyzin"]))
    from matrix_smith import build_gic_b_matrix, evaluate_gic_values

    indices = np.asarray(chart.source_coordinate_indices, dtype=int)
    for point in manifest["points"]:
        response_path = directory / str(point["response"])
        if not response_path.is_file():
            raise FileNotFoundError(response_path)
        result = ZaffAnharmonicPointResult.from_dict(
            json.loads(response_path.read_text(encoding="utf-8"))
        )
        optimized_values = evaluate_gic_values(
            definition,
            coordinates_angstrom=np.asarray(result.coordinates_angstrom, dtype=float),
        )[indices]
        native.append(optimized_values.tolist())
        target = np.asarray(point["target_native_components"], dtype=float)
        deviation = float(np.linalg.norm(optimized_values - target))
        optimized_component_deviations.append(deviation)
        point["optimized_native_components"] = optimized_values.tolist()
        point["optimized_target_deviation"] = deviation
        energies.append(result.energy_hartree)
        if result.cartesian_gradient_hartree_per_bohr is None:
            raise ValueError("ring-puckering fit requires every Cartesian gradient")
        b_matrix = np.asarray(
            build_gic_b_matrix(
                definition,
                coordinates_angstrom=np.asarray(result.coordinates_angstrom, dtype=float),
            ).rows,
            dtype=float,
        )
        cartesian_gradient_per_angstrom = (
            np.asarray(result.cartesian_gradient_hartree_per_bohr, dtype=float) / 0.529177210903
        )
        internal_gradient, *_ = np.linalg.lstsq(
            b_matrix.T,
            cartesian_gradient_per_angstrom,
            rcond=1.0e-10,
        )
        gradients_native.append(internal_gradient[indices].tolist())
        point["native_gradient_hartree_per_radian"] = internal_gradient[indices].tolist()
    zero = min(energies)
    surface = fit_ring_puckering_surface(
        chart,
        native,
        np.asarray(energies) - zero,
        reference_components=manifest["reference_native_components"],
        basis_kind=args.basis_kind,
        polynomial_degree=args.polynomial_degree,
        gradients_native=gradients_native,
        gradient_observation_weight_radian=args.gradient_weight_radian,
        radial_scale=args.radial_scale,
    )
    cross_validation_residuals = []
    folds = int(args.cross_validation_folds)
    if folds > 1:
        if folds > len(energies):
            raise ValueError("cross-validation fold count exceeds the observation count")
        assignment = np.random.default_rng(20260721).permutation(len(energies)) % folds
        native_array = np.asarray(native, dtype=float)
        energy_array = np.asarray(energies, dtype=float) - zero
        gradient_array = np.asarray(gradients_native, dtype=float)
        for fold in range(folds):
            training = assignment != fold
            validation = np.flatnonzero(~training)
            candidate = fit_ring_puckering_surface(
                chart,
                native_array[training],
                energy_array[training],
                reference_components=manifest["reference_native_components"],
                basis_kind=args.basis_kind,
                polynomial_degree=args.polynomial_degree,
                gradients_native=gradient_array[training],
                gradient_observation_weight_radian=args.gradient_weight_radian,
                radial_scale=args.radial_scale,
            )
            cross_validation_residuals.extend(
                candidate.derivatives(native_array[index]).energy_hartree - energy_array[index]
                for index in validation
            )
    surface_output = args.surface_output or directory / "surface.json"
    surface_output.write_text(json.dumps(surface.to_dict(), indent=2) + "\n", encoding="utf-8")
    dataset_output = directory / "dataset.json"
    dataset_output.write_text(
        json.dumps(
            {
                "schema": "matrix.zaff.ring_puckering_dataset.v1",
                "source_scan_schema": SCHEMA,
                "surface_kind": manifest["surface_kind"],
                "amplitude_scales": manifest["amplitude_scales"],
                "azimuth_count": manifest["azimuth_count"],
                "polar_count": manifest["polar_count"],
                "chart": manifest["chart"],
                "reference_native_components": manifest["reference_native_components"],
                "energy_zero_hartree": zero,
                "points": [
                    {
                        "identifier": point["identifier"],
                        "amplitude": point["amplitude"],
                        "azimuth_degree": point["azimuth_degree"],
                        "polar_degree": point["polar_degree"],
                        "native_components": point["optimized_native_components"],
                        "relative_energy_hartree": energy - zero,
                        "native_gradient_hartree_per_radian": gradient,
                    }
                    for point, energy, gradient in zip(
                        manifest["points"], energies, gradients_native, strict=True
                    )
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest.update(
        {
            "status": "FITTED",
            "energy_zero_hartree": zero,
            "fit_rmse_hartree": surface.fit_rmse_hartree,
            "maximum_residual_hartree": surface.maximum_residual_hartree,
            "native_component_unit": surface.native_component_unit,
            "fit_gradient_rmse_hartree_per_native_unit": (
                surface.fit_gradient_rmse_hartree_per_native_unit
            ),
            "cross_validation_folds": folds,
            "cross_validation_energy_rmse_hartree": (
                None
                if not cross_validation_residuals
                else float(np.sqrt(np.mean(np.asarray(cross_validation_residuals) ** 2)))
            ),
            "cross_validation_energy_maximum_residual_hartree": (
                None
                if not cross_validation_residuals
                else float(np.max(np.abs(cross_validation_residuals)))
            ),
            "surface": str(surface_output.resolve()),
            "dataset": str(dataset_output.resolve()),
            "maximum_optimized_target_deviation": max(optimized_component_deviations),
        }
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if args.field is not None:
        field = ZaffForceField.from_dict(json.loads(args.field.read_text(encoding="utf-8")))
        attached = attach_ring_puckering_surfaces(field, (surface,))
        field_output = args.field_output or args.field.with_name(
            f"{args.field.stem}.ring-puckering{args.field.suffix}"
        )
        field_output.write_text(json.dumps(attached.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(surface.to_dict(), indent=2))
    return 0


def _load_manifest(directory: Path) -> dict[str, object]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported ring-puckering scan manifest")
    return manifest


if __name__ == "__main__":
    raise SystemExit(main())
