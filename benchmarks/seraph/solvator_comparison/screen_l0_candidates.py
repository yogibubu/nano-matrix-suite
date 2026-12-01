"""Screen untouched SENTINEL/CYPHER candidates with canonical L0 single points.

ZAFF-fast is used only by the preceding exploration.  This stage deliberately
does not optimize its input geometries: it evaluates every CYPHER handoff
candidate at PBE0-D3BJ/def2-TZVP, ranks candidates independently for each
composition, and writes the queues for subsequent L0 and L1 optimizations.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
import time


ROOT = Path(
    os.environ.get("MATRIX_ROOT", Path(__file__).resolve().parents[3])
).expanduser().resolve()
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    parse_gaussian_rovib_log,
    read_gaussian_point_result,
    run_gaussian_job,
    write_gaussian_point_input,
)
from matrix_orca import (  # noqa: E402
    run_orca_job,
    summarize_orca_output,
    write_orca_point_input,
)


L0_LABEL = "PBE0-D3BJ/def2-TZVP"
L0_ROUTE = "#p PBE1PBE/def2TZVP EmpiricalDispersion=GD3BJ SP"
L0_ORCA_ROUTE = "PBE0 def2-TZVP D3BJ SP TightSCF"
L1_LABEL = "revDSD-PBEP86-D3BJ/3F12-"
HARTREE_TO_KCAL_MOL = 627.5094740631


def _dipole_from_orca_output(path: Path) -> tuple[float, float, float] | None:
    """Parse ORCA's total dipole vector when the Gaussian rovib parser is unavailable."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.findall(
        r"Total Dipole Moment\s*:\s*([-+\d.Ee]+)\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)",
        text,
    )
    if not match:
        return None
    return tuple(float(value.replace("D", "E")) for value in match[-1])


def _dipole_descriptor(path: Path, backend: str) -> tuple[float, float, float] | None:
    if backend == "gaussian":
        data = parse_gaussian_rovib_log(path).rotational
        return None if data is None else data.dipole_debye
    return _dipole_from_orca_output(path)


def _dipole_magnitude(dipole: object) -> float | None:
    if not isinstance(dipole, (tuple, list)) or len(dipole) != 3:
        return None
    try:
        return math.sqrt(sum(float(value) ** 2 for value in dipole))
    except (TypeError, ValueError):
        return None


def _descriptor_duplicate(
    first: dict[str, object],
    second: dict[str, object],
    *,
    rotational_tolerance: float,
    dipole_tolerance_debye: float,
) -> bool:
    """Return whether two L0 points are safely redundant before optimization."""
    first_motif = str(first.get("experimental_motif_signature", "")).strip()
    second_motif = str(second.get("experimental_motif_signature", "")).strip()
    if not first_motif or first_motif != second_motif:
        return False
    first_rot = first.get("l0_rotational_constants_mhz") or first.get(
        "rotational_constants_mhz"
    )
    second_rot = second.get("l0_rotational_constants_mhz") or second.get(
        "rotational_constants_mhz"
    )
    if not isinstance(first_rot, dict) or not isinstance(second_rot, dict):
        return False
    try:
        for axis in ("A", "B", "C"):
            left = float(first_rot[axis])
            right = float(second_rot[axis])
            if abs(left - right) / max(abs(left), abs(right), 1.0) > rotational_tolerance:
                return False
    except (KeyError, TypeError, ValueError):
        return False
    first_mu = _dipole_magnitude(first.get("l0_dipole_debye"))
    second_mu = _dipole_magnitude(second.get("l0_dipole_debye"))
    if first_mu is None or second_mu is None:
        return False
    return abs(first_mu - second_mu) <= dipole_tolerance_debye


def _resolve_record_path(value: str, source: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    repo_path = (ROOT / path).resolve()
    if repo_path.exists():
        return repo_path
    return (source.parent / path).resolve()


def _point_directory(output: Path, water_count: int, candidate: int) -> Path:
    return output / f"{water_count}w" / f"candidate{candidate:03d}"


def _prepare_point(
    candidate_record: dict[str, object],
    *,
    water_count: int,
    source: Path,
    output: Path,
    memory_gb: int,
    threads: int,
    backend: str = "gaussian",
) -> dict[str, object]:
    candidate = int(candidate_record["candidate"])
    xyz_path = _resolve_record_path(str(candidate_record["xyz"]), source)
    elements, coordinates, _comment = read_xyz_atoms_coords(xyz_path)
    point_dir = _point_directory(output, water_count, candidate)
    if backend == "gaussian":
        input_path = write_gaussian_point_input(
            point_dir / "gauin.gjf",
            tuple(elements),
            coordinates,
            route=L0_ROUTE,
            title=(
                f"SERAPH L0 single-point screen: {water_count} waters, "
                f"candidate {candidate}"
            ),
            link0=(
                f"%mem={int(memory_gb)}GB",
                f"%nprocshared={int(threads)}",
            ),
            ensure_force=False,
        )
    elif backend == "orca":
        maxcore_mb = max(256, int(memory_gb) * 1024 // int(threads))
        input_path = write_orca_point_input(
            point_dir / "orca.inp",
            tuple(elements),
            coordinates,
            route=(
                f"! {L0_ORCA_ROUTE}\n"
                f"%pal nprocs {int(threads)} end\n"
                f"%maxcore {maxcore_mb}"
            ),
        )
    else:
        raise ValueError(f"unsupported L0 backend: {backend}")
    return {
        **candidate_record,
        "water_count": int(water_count),
        "source_xyz": str(xyz_path),
        "l0_input": str(input_path),
        "l0_workdir": str(point_dir),
        "l0_backend": backend,
        "screening_geometry_optimized": False,
        "experiment_profile": candidate_record.get(
            "experiment_profile", "gas-phase"
        ),
        }


def _run_point(
    record: dict[str, object],
    *,
    executable: str,
    timeout_seconds: float,
    backend: str = "gaussian",
) -> dict[str, object]:
    result = dict(record)
    workdir = Path(str(record["l0_workdir"]))
    log_path = workdir / ("gauin.log" if backend == "gaussian" else "orca.out")
    started = time.perf_counter()
    if log_path.exists():
        try:
            if backend == "gaussian":
                parsed = read_gaussian_point_result(
                    log_path,
                    require_gradient=False,
                )
                normal = parsed.normal_termination
                energy = parsed.energy_hartree
            else:
                parsed = summarize_orca_output(log_path)
                normal = parsed.normal_termination
                energy = parsed.final_energy_hartree
            if normal and energy is not None:
                result["l0_single_point_energy_hartree"] = float(
                    energy
                )
                dipole = _dipole_descriptor(log_path, backend)
                if dipole is not None:
                    result["l0_dipole_debye"] = list(dipole)
                    result["l0_dipole_magnitude_debye"] = _dipole_magnitude(dipole)
                result["l0_wall_seconds"] = 0.0
                result["l0_status"] = "reused"
                return result
        except (OSError, ValueError):
            pass
    runner = run_gaussian_job if backend == "gaussian" else run_orca_job
    run = runner(
        workdir,
        executable=executable,
        input_path=Path(str(record["l0_input"])),
        timeout=timeout_seconds,
    )
    result["l0_wall_seconds"] = time.perf_counter() - started
    if run.success is not True:
        result["l0_status"] = "failed"
        result["l0_error"] = run.message
        return result
    if backend == "gaussian":
        energy = read_gaussian_point_result(
            run.log_path, require_gradient=False
        ).energy_hartree
    else:
        energy = summarize_orca_output(run.output_path).final_energy_hartree
    if energy is None:
        result["l0_status"] = "failed"
        result["l0_error"] = f"{backend} output contains no final energy"
        return result
    result["l0_single_point_energy_hartree"] = float(energy)
    dipole = _dipole_descriptor(run.log_path if backend == "gaussian" else run.output_path, backend)
    if dipole is not None:
        result["l0_dipole_debye"] = list(dipole)
        result["l0_dipole_magnitude_debye"] = _dipole_magnitude(dipole)
    result["l0_status"] = "completed"
    return result


def _select_for_optimization(
    records: list[dict[str, object]],
    *,
    maximum_count: int | None,
    energy_window_kcal_mol: float | None,
    descriptor_filter: bool = True,
    rotational_tolerance: float = 0.05,
    dipole_tolerance_debye: float = 0.5,
) -> list[dict[str, object]]:
    successful = [
        record
        for record in records
        if "l0_single_point_energy_hartree" in record
    ]
    successful.sort(
        key=lambda record: (
            float(record["l0_single_point_energy_hartree"]),
            int(record["candidate"]),
        )
    )
    if not successful:
        return []
    minimum = float(successful[0]["l0_single_point_energy_hartree"])
    selected = []
    for record in successful:
        relative = (
            float(record["l0_single_point_energy_hartree"]) - minimum
        ) * HARTREE_TO_KCAL_MOL
        record["l0_relative_energy_kcal_mol"] = relative
        channels = {
            str(channel).strip().casefold()
            for channel in record.get("retention_channels", ())
        }
        # L0 is a refinement of the complete CYPHER Pareto handoff.  The
        # energy window limits ordinary candidates, but never removes a
        # representative retained for an independent objective/signature.
        protected = bool(
            channels.intersection(
                {"pareto-experimental", "signature-representative"}
            )
        )
        if (
            energy_window_kcal_mol is not None
            and relative > energy_window_kcal_mol
            and not protected
        ):
            continue
        if descriptor_filter:
            duplicate = next(
                (
                    prior
                    for prior in selected
                    if _descriptor_duplicate(
                        prior,
                        record,
                        rotational_tolerance=rotational_tolerance,
                        dipole_tolerance_debye=dipole_tolerance_debye,
                    )
                ),
                None,
            )
            if duplicate is not None:
                current_protected = protected
                prior_channels = {
                    str(channel).strip().casefold()
                    for channel in duplicate.get("retention_channels", ())
                }
                prior_protected = bool(
                    prior_channels.intersection(
                        {"pareto-experimental", "signature-representative"}
                    )
                )
                # Never discard an explicitly protected Pareto/signature
                # representative merely because its descriptors match.
                if not current_protected or prior_protected:
                    record["l0_descriptor_duplicate_of"] = int(
                        duplicate["candidate"]
                    )
                    record["l0_descriptor_filter_reason"] = (
                        "same interaction motif, rotational constants and dipole"
                    )
                    continue
        selected.append(record)
        if maximum_count is not None and len(selected) == maximum_count:
            break
    for rank, record in enumerate(selected, start=1):
        record["l0_energy_rank"] = rank
        record["selected_for_l0_optimization"] = True
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("composition_records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--executable",
        default=os.environ.get("ORACLE_GAUSSIAN_EXE", "gdv"),
    )
    parser.add_argument(
        "--backend",
        choices=("gaussian", "orca"),
        default="gaussian",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads-per-job", type=int, default=4)
    parser.add_argument("--memory-gb-per-job", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=21600.0)
    parser.add_argument(
        "--maximum-optimizations",
        type=int,
        help=(
            "optional resource ceiling after energy selection; by default "
            "the energy window alone determines the queue size"
        ),
    )
    parser.add_argument("--energy-window-kcal-mol", type=float)
    parser.add_argument(
        "--disable-descriptor-filter",
        action="store_true",
        help="keep all energy-eligible candidates even when L0 descriptors match",
    )
    parser.add_argument(
        "--rotational-tolerance",
        type=float,
        default=0.05,
        help="relative tolerance for A/B/C rotational constants (default: 0.05)",
    )
    parser.add_argument(
        "--dipole-tolerance-debye",
        type=float,
        default=0.5,
        help="absolute tolerance for dipole magnitude in Debye (default: 0.5)",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    source = args.composition_records.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    payload = json.loads(source.read_text(encoding="utf-8"))
    prepared = []
    for composition in payload["records"]:
        water_count = int(composition["water_count"])
        if composition.get("handoff_protocol") != "l0-screen":
            raise ValueError(
                f"{water_count}w was not generated with the l0-screen handoff"
            )
        for candidate in composition["retained_candidate_records"]:
            candidate = {
                **candidate,
                "experiment_profile": composition.get(
                    "experiment_profile", "gas-phase"
                ),
            }
            prepared.append(
                _prepare_point(
                    candidate,
                    water_count=water_count,
                    source=source,
                    output=output,
                    memory_gb=args.memory_gb_per_job,
                    threads=args.threads_per_job,
                    backend=args.backend,
                )
            )
    if args.prepare_only:
        evaluated = prepared
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            evaluated = list(
                executor.map(
                    lambda record: _run_point(
                        record,
                        executable=args.executable,
                        timeout_seconds=args.timeout_seconds,
                        backend=args.backend,
                    ),
                    prepared,
                )
            )
    by_composition: dict[int, list[dict[str, object]]] = {}
    for record in evaluated:
        by_composition.setdefault(int(record["water_count"]), []).append(record)
    compositions = []
    for water_count in sorted(by_composition):
        records = by_composition[water_count]
        selected = (
            []
            if args.prepare_only
            else _select_for_optimization(
                records,
                maximum_count=args.maximum_optimizations,
                energy_window_kcal_mol=args.energy_window_kcal_mol,
                descriptor_filter=not args.disable_descriptor_filter,
                rotational_tolerance=args.rotational_tolerance,
                dipole_tolerance_debye=args.dipole_tolerance_debye,
            )
        )
        compositions.append(
            {
                "water_count": water_count,
                "l0_backend": args.backend,
                "screened_candidates": records,
                "selected_candidates": selected,
                "l0_optimization_queue": [
                    {
                        "source_xyz": record["source_xyz"],
                        "level": "L0",
                        "method": L0_LABEL,
                        "geometry_optimization": True,
                    }
                    for record in selected
                ],
                "l1_optimization_queue": [
                    {
                        "source": "corresponding completed L0 optimization",
                        "candidate": record["candidate"],
                        "level": "L1",
                        "method": L1_LABEL,
                        "geometry_optimization": True,
                    }
                    for record in selected
                ],
            }
        )
    result = {
        "schema": "matrix.seraph.l0-single-point-screen.v1",
        "source": str(source),
        "search_geometry_stage": "untouched SENTINEL/CYPHER handoff",
        "gfnff_geometry_optimization": False,
        "l0_pareto_policy": (
            "energy window is secondary; Pareto- and signature-protected "
            "handoff representatives are always retained"
        ),
        "l0_single_point": {
            "label": L0_LABEL,
            "route": L0_ROUTE,
        },
        "selection": {
            "criterion": (
                "L0 single-point electronic energy plus descriptor redundancy "
                "filter"
            ),
            "maximum_optimizations_per_composition": args.maximum_optimizations,
            "energy_window_kcal_mol": args.energy_window_kcal_mol,
            "descriptor_filter": not args.disable_descriptor_filter,
            "rotational_tolerance_relative": args.rotational_tolerance,
            "dipole_tolerance_debye": args.dipole_tolerance_debye,
        },
        "subsequent_geometry_ladder": [L0_LABEL, L1_LABEL],
        "prepare_only": bool(args.prepare_only),
        "compositions": compositions,
    }
    result_path = output / "l0_screening_results.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(result_path)


if __name__ == "__main__":
    main()
