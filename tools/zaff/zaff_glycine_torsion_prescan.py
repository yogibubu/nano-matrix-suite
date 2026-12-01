#!/usr/bin/env python3
"""Complete glycine ZAFF torsions with cheap prescans and controlled fallback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
from math import cos, pi, sin
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZaffAnharmonicPointRequest,
    ZaffAnharmonicPointResult,
    assess_zaff_torsion_prescan,
    build_zaff_local_sonic_definition,
    fit_zaff_torsion_fourier,
    load_force_field,
    save_force_field,
)
from matrix_chem import topology_bonds_from_xyzin  # noqa: E402
from matrix_smith import evaluate_gic_values  # noqa: E402


BASE = ROOT / "benchmarks" / "zaff" / "glycine_anharmonic"
XYZIN = BASE / "data" / "glycine_ii_b3lyp_d3bj.xyzin"
FIELD = BASE / "data" / "glycine_ii_b3lyp_d3bj.complete.zaff.json"
RUNS = BASE / "qm" / "torsion_scans"
RESULTS = BASE / "results" / "torsion_scans"
PRESCAN_ROUTE = (
    "#p B3LYP/3-21G EmpiricalDispersion=GD3BJ Force "
    "Int=Fine SCF=(Tight,XQC)"
)
FULL_ROUTE = (
    "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Force "
    "Int=UltraFine SCF=(Tight,XQC)"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--machine", "--host", dest="machine", default="", help="configured logical machine name"
    )
    parser.add_argument(
        "--remote-input-directory",
        default=os.environ.get(
            "MATRIX_REMOTE_INPUT_DIRECTORY",
            "matrix/inputs/glycine_anharmonic/torsion_scans",
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--points",
        type=int,
        default=6,
        choices=(6,),
        help=(
            "minimal full-period design: the reference plus five new configurations; "
            "k2, k3 and k4 are supplied by the local finite differences"
        ),
    )
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--memory", default="4GB")
    return parser


def main() -> int:
    args = _parser().parse_args()
    field = load_force_field(FIELD)
    model = field.anharmonic_model
    if model is None or model.status != "COMPILED":
        raise ValueError("glycine anharmonic field must be compiled before torsional scans")
    definition, _audit = build_zaff_local_sonic_definition(XYZIN)
    primitive_by_id = {item.identifier: item for item in definition.primitives}
    reference = np.asarray(field.reference_coordinates_angstrom, dtype=float)
    reference_values = evaluate_gic_values(definition, coordinates_angstrom=reference)
    bonds = tuple(tuple(int(value) for value in pair) for pair in topology_bonds_from_xyzin(XYZIN))
    phases = np.linspace(0.0, 2.0 * pi, args.points, endpoint=False)
    prescan_harmonics = (1, 2, 3)
    target_harmonics = (1, 2, 3, 4, 5)

    scan_records = []
    all_requests = []
    all_results = []
    torsion_entries = []
    for coordinate, term in zip(model.coordinates, model.terms, strict=True):
        if coordinate.family != "TORSION":
            continue
        representative = primitive_by_id[coordinate.primitive_components[0][0]]
        if representative.function != "D" or len(representative.atoms) != 4:
            raise ValueError(f"{coordinate.identifier} has no representative proper dihedral")
        first, central_left, central_right, fourth = representative.atoms
        moving = _moving_component(bonds, central_left, central_right, fourth)
        probe = _rotate_component(reference, central_left, central_right, moving, 1.0e-4)
        probe_values = evaluate_gic_values(definition, coordinates_angstrom=probe)
        scale = float((probe_values[coordinate.index] - reference_values[coordinate.index]) / 1.0e-4)
        expected = float(np.sqrt(len(coordinate.primitive_components)))
        if not np.isclose(abs(scale), expected, rtol=2.0e-3, atol=2.0e-3):
            raise ValueError(
                f"unexpected collective torsion scale for {coordinate.identifier}: "
                f"{scale:.8g} versus {expected:.8g}"
            )
        requests = tuple(
            ZaffAnharmonicPointRequest(
                point_id=f"torsion_q{coordinate.index:04d}_minimal_prescan_{point:02d}",
                purpose="TORSIONAL_FRAGMENT_PRESCAN",
                atoms=field.atoms,
                coordinates_angstrom=_rotate_component(
                    reference,
                    central_left,
                    central_right,
                    moving,
                    float(phase),
                ),
                coordinate_index=coordinate.index,
                coordinate_identifier=coordinate.identifier,
                requested_coordinate_value=float(coordinate.reference_value + scale * phase),
                operation="SINGLE_POINT_ENERGY_GRADIENT",
                constraints=(
                    {
                        "representative_dihedral": [first, central_left, central_right, fourth],
                        "phase_offset_radian": float(phase),
                        "collective_scale_dq_dphi": scale,
                    },
                ),
            )
            for point, phase in enumerate(phases)
        )
        torsion_entries.append(
            {
                "coordinate": coordinate,
                "term": term,
                "representative": representative,
                "moving": moving,
                "scale": scale,
                "prescan_requests": requests,
            }
        )
        all_requests.extend(requests)

    print(f"prescan: {len(all_requests)} B3LYP-D3(BJ)/3-21G points", flush=True)
    prescan_results = _evaluate_requests(
        tuple(all_requests),
        run_root=RUNS / "minimal_prescan",
        route=PRESCAN_ROUTE,
        machine=args.machine,
        workers=args.workers,
        nproc=args.nproc,
        memory=args.memory,
        remote_input_directory=args.remote_input_directory,
    )
    all_results.extend(prescan_results)
    prescan_by_id = {item.point_id: item for item in prescan_results}

    full_requests = []
    for entry in torsion_entries:
        coordinate = entry["coordinate"]
        term = entry["term"]
        energies = np.asarray(
            [prescan_by_id[item.point_id].energy_hartree for item in entry["prescan_requests"]]
        )
        minimal_fit = fit_zaff_torsion_fourier(
            phases,
            energies,
            coordinate_scale_dq_dphi=entry["scale"],
            harmonics=prescan_harmonics,
            local_derivatives=(term.quadratic, term.cubic, term.quartic),
        )
        control = assess_zaff_torsion_prescan(
            minimal_fit,
            energies,
            reference_quadratic=term.quadratic,
        )
        entry["prescan_energies"] = energies
        entry["minimal_fit"] = minimal_fit
        entry["control"] = control
        if not control.passed:
            requests = tuple(
                replace(
                    request,
                    point_id=request.point_id.replace("_prescan_", "_full_"),
                    purpose="TORSIONAL_FULL_LEVEL_SCAN",
                )
                # The target-level reference is the parent Opt/Freq result and
                # must not be recalculated as a nominal scan point.
                for request in entry["prescan_requests"][1:]
            )
            entry["full_requests"] = requests
            full_requests.extend(requests)
        print(
            f"{coordinate.identifier}: prescan {'PASS' if control.passed else 'FULL'} "
            f"rmse={control.fit_rmse_kcal_mol:.3f} kcal/mol",
            flush=True,
        )

    full_results = ()
    if full_requests:
        print(f"fallback: {len(full_requests)} full-level points", flush=True)
        full_results = _evaluate_requests(
            tuple(full_requests),
            run_root=RUNS / "minimal_full",
            route=FULL_ROUTE,
            machine=args.machine,
            workers=args.workers,
            nproc=args.nproc,
            memory=args.memory,
            remote_input_directory=args.remote_input_directory,
        )
        all_requests.extend(full_requests)
        all_results.extend(full_results)
    full_by_id = {item.point_id: item for item in full_results}

    updated_terms = list(model.terms)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for entry in torsion_entries:
        coordinate = entry["coordinate"]
        term = entry["term"]
        control = entry["control"]
        selected_level = "PRESCAN_B3LYP_D3BJ_3_21G"
        selected_energies = entry["prescan_energies"]
        selected_requests = entry["prescan_requests"]
        if not control.passed:
            selected_level = "FULL_B3LYP_D3BJ_6_31PLUSG_D"
            selected_requests = entry["full_requests"]
            selected_energies = np.asarray(
                (
                    field.energy_reference_hartree,
                    *(full_by_id[item.point_id].energy_hartree for item in selected_requests),
                )
            )
        final_fit = fit_zaff_torsion_fourier(
            phases,
            selected_energies,
            coordinate_scale_dq_dphi=entry["scale"],
            harmonics=(
                prescan_harmonics if control.passed else target_harmonics
            ),
            local_derivatives=(term.quadratic, term.cubic, term.quartic),
        )
        parameters = {
            **final_fit.to_dict(),
            "reference_sonic_value": coordinate.reference_value,
            "representative_dihedral_one_based": list(entry["representative"].atoms),
            "rotated_fragment_atoms_one_based": list(entry["moving"]),
            "scan_points": len(phases),
            "new_scan_points_beyond_reference": len(phases) - 1,
            "minimal_design": (
                "REFERENCE_PLUS_FIVE_PHASES_WITH_EXACT_E0_G0_K2_K3_K4_CONSTRAINTS"
            ),
            "prescan_harmonics": list(prescan_harmonics),
            "target_harmonics": list(
                prescan_harmonics if control.passed else target_harmonics
            ),
            "scan_level": selected_level,
            "fragment_policy": "FULL_GLYCINE_IS_MINIMAL_CHEMICALLY_FAITHFUL_FRAGMENT",
            "prescan_control": control.to_dict(),
            "local_derivative_constraints": {
                "quadratic": term.quadratic,
                "cubic": term.cubic,
                "quartic": term.quartic,
            },
        }
        updated_terms[coordinate.index] = replace(
            term,
            functional_form="FOURIER_TORSION_QM_SCAN_LOCAL_DERIVATIVE_CONSTRAINED",
            parameters=parameters,
            acquisition_point_ids=tuple(
                (
                    *(
                        point_id
                        for point_id in term.acquisition_point_ids
                        if not point_id.startswith("torsion_")
                    ),
                    *(item.point_id for item in selected_requests),
                )
            ),
            status="COMPILED_TORSIONAL_SCAN",
        )
        record = {
            "coordinate_index": coordinate.index,
            "coordinate_identifier": coordinate.identifier,
            "prescan_control": control.to_dict(),
            "selected_level": selected_level,
            "final_fit": final_fit.to_dict(),
            "representative_dihedral_one_based": list(entry["representative"].atoms),
            "rotated_fragment_atoms_one_based": list(entry["moving"]),
        }
        scan_records.append(record)
        _write_scan_csv(
            coordinate.identifier,
            phases,
            entry["prescan_energies"],
            None if control.passed else selected_energies,
            final_fit,
        )

    updated_model = replace(
        model,
        requests=tuple(
            (*(item for item in model.requests if not item.point_id.startswith("torsion_")), *all_requests)
        ),
        results=tuple(
            (*(item for item in model.results if not item.point_id.startswith("torsion_")), *all_results)
        ),
        terms=tuple(updated_terms),
    )
    save_force_field(FIELD, replace(field, anharmonic_model=updated_model))
    summary = {
        "schema": "matrix.zaff.torsion_prescan.minimal.v1",
        "prescan_level": "B3LYP-D3(BJ)/3-21G",
        "full_level": "B3LYP-D3(BJ)/6-31+G(d)",
        "points_per_scan": len(phases),
        "new_points_per_scan_beyond_reference": len(phases) - 1,
        "prescan_harmonics": list(prescan_harmonics),
        "full_level_harmonics": list(target_harmonics),
        "local_constraints": ["E0", "G0", "K2", "K3", "K4"],
        "prescan_point_count": len(prescan_results),
        "full_level_point_count": len(full_results),
        "torsions": scan_records,
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(RESULTS / "summary.json", flush=True)
    return 0


def _moving_component(
    bonds: tuple[tuple[int, int], ...],
    central_left: int,
    central_right: int,
    seed: int,
) -> tuple[int, ...]:
    adjacency: dict[int, set[int]] = {}
    for left, right in bonds:
        if {left, right} == {central_left, central_right}:
            continue
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    visited = {seed}
    pending = [seed]
    while pending:
        atom = pending.pop()
        for neighbor in adjacency.get(atom, ()):
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    if central_left in visited or central_right not in visited:
        raise ValueError("representative torsion does not split an acyclic central bond")
    return tuple(sorted(visited))


def _rotate_component(
    coordinates: np.ndarray,
    central_left: int,
    central_right: int,
    moving_atoms: tuple[int, ...],
    angle: float,
) -> np.ndarray:
    result = np.asarray(coordinates, dtype=float).copy()
    origin = result[central_left - 1]
    axis = result[central_right - 1] - origin
    axis /= np.linalg.norm(axis)
    cross = np.asarray(
        (
            (0.0, -axis[2], axis[1]),
            (axis[2], 0.0, -axis[0]),
            (-axis[1], axis[0], 0.0),
        )
    )
    rotation = np.eye(3) + sin(angle) * cross + (1.0 - cos(angle)) * (cross @ cross)
    for atom in moving_atoms:
        result[atom - 1] = origin + rotation @ (result[atom - 1] - origin)
    return result


def _evaluate_requests(
    requests: tuple[ZaffAnharmonicPointRequest, ...],
    *,
    run_root: Path,
    route: str,
    machine: str,
    workers: int,
    nproc: int,
    memory: str,
    remote_input_directory: str,
) -> tuple[ZaffAnharmonicPointResult, ...]:
    run_root.mkdir(parents=True, exist_ok=True)

    def evaluate(request: ZaffAnharmonicPointRequest) -> ZaffAnharmonicPointResult:
        directory = run_root / request.point_id
        directory.mkdir(parents=True, exist_ok=True)
        request_path = directory / "request.json"
        response_path = directory / "response.json"
        request_path.write_text(
            json.dumps(request.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        command = (
            sys.executable,
            str(ROOT / "tools" / "zaff" / "zaff_remote_gaussian_point.py"),
            str(request_path),
            str(response_path),
            "--xyzin",
            str(XYZIN),
            "--machine",
            machine,
            "--remote-input-directory",
            remote_input_directory,
            "--route",
            route,
            "--nproc",
            str(nproc),
            "--memory",
            memory,
            "--poll-seconds",
            "2",
        )
        subprocess.run(command, check=True, cwd=directory)
        return ZaffAnharmonicPointResult.from_dict(
            json.loads(response_path.read_text(encoding="utf-8"))
        )

    by_id = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(evaluate, request): request for request in requests}
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            by_id[result.point_id] = result
            completed += 1
            if completed % 12 == 0 or completed == len(requests):
                print(f"  completed {completed}/{len(requests)}", flush=True)
    return tuple(by_id[request.point_id] for request in requests)


def _write_scan_csv(
    identifier: str,
    phases: np.ndarray,
    prescan_energies: np.ndarray,
    full_energies: np.ndarray | None,
    fit,
) -> None:
    target = RESULTS / f"{identifier}.csv"
    selected = prescan_energies if full_energies is None else full_energies
    zero = float(selected[0])
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "point",
                "phase_radian",
                "phase_degree",
                "prescan_energy_hartree",
                "full_energy_hartree",
                "selected_relative_energy_hartree",
                "fourier_relative_energy_hartree",
            )
        )
        for index, phase in enumerate(phases):
            writer.writerow(
                (
                    index,
                    f"{phase:.12g}",
                    f"{np.degrees(phase):.8f}",
                    f"{prescan_energies[index]:.12f}",
                    "" if full_energies is None else f"{full_energies[index]:.12f}",
                    f"{selected[index] - zero:.12g}",
                    f"{fit.energy(float(phase)):.12g}",
                )
            )


if __name__ == "__main__":
    raise SystemExit(main())
