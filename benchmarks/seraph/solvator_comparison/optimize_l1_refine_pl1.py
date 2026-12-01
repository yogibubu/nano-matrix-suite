"""Optimize the filtered SERAPH L1 queue and apply ORACLE PL1 posteriorly."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time


ROOT = Path(
    os.environ.get("MATRIX_ROOT", Path(__file__).resolve().parents[3])
).expanduser().resolve()
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_gaussian import (  # noqa: E402
    DEFAULT_GDV_L1_D3_ROUTE,
    read_gaussian_log_geometry,
    read_gaussian_point_result,
    run_gaussian_job,
    write_gaussian_checkpoint_optimization_input,
    write_gaussian_point_input,
)
from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_core import calculation_execution_directive  # noqa: E402
from matrix_oracle import analyze_structure, refine_l1_geometry  # noqa: E402
from matrix_qm import packaged_basis_set_path  # noqa: E402


L1_OPT_ROUTE = DEFAULT_GDV_L1_D3_ROUTE
INITIAL_HESSIAN = calculation_execution_directive(
    "gaussian.initial_hessian.owner_selected.v1"
).keyword
L1_FALLBACK_ROUTE = f"#p revDSDPBEP86D3 Gen Pseudo=Read Opt={INITIAL_HESSIAN}"
L1_METHOD = "revDSD-PBEP86-D3BJ/3F12-"


def _write_xyz(path: Path, atoms: tuple[str, ...], coordinates, comment: str) -> None:
    lines = [str(len(atoms)), comment]
    lines.extend(
        f"{atom:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for atom, xyz in zip(atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _prepare_l1(
    record: dict[str, object],
    output: Path,
    *,
    basis_set_file: Path,
    memory_gb: int,
    threads: int,
) -> dict[str, object]:
    water_count = int(record["water_count"])
    candidate = int(record["candidate"])
    source_stage = str(record.get("l1_hessian_source_stage", "")).strip()
    allowed_stages = {"L0 optimization", "L0 harmonic frequencies"}
    source_checkpoint = Path(str(record.get("l1_hessian_checkpoint", "")))
    provenance_matches = (
        source_stage in allowed_stages
        and int(record.get("l1_hessian_source_water_count", -1)) == water_count
        and int(record.get("l1_hessian_source_candidate", -1)) == candidate
    )
    use_readfc = provenance_matches and source_checkpoint.is_file()
    workdir = output / f"{water_count}w" / f"candidate{candidate:03d}"
    checkpoint = workdir / "l1.chk"
    workdir.mkdir(parents=True, exist_ok=True)
    if use_readfc:
        if not checkpoint.exists():
            shutil.copy2(source_checkpoint, checkpoint)
        input_path = write_gaussian_checkpoint_optimization_input(
            workdir / "gauin.gjf",
            checkpoint=checkpoint.name,
            route=L1_OPT_ROUTE,
            title=f"SERAPH L1 optimization: {water_count} waters, candidate {candidate}",
            link0=(f"%mem={memory_gb}GB", f"%nprocshared={threads}"),
            basis_set_file=basis_set_file,
        )
        hessian_mode = "ReadFC from matching L0 checkpoint"
        fallback_reason = None
    else:
        geometry_source = Path(str(record["l1_geometry_source"]))
        atoms, coordinates, _comment = read_xyz_atoms_coords(geometry_source)
        input_path = write_gaussian_point_input(
            workdir / "gauin.gjf",
            tuple(atoms),
            coordinates,
            route=L1_FALLBACK_ROUTE,
            title=(
                f"SERAPH L1 {INITIAL_HESSIAN} fallback: {water_count} waters, "
                f"candidate {candidate}"
            ),
            link0=(
                f"%chk={checkpoint.name}",
                f"%mem={memory_gb}GB",
                f"%nprocshared={threads}",
            ),
            ensure_force=False,
            basis_set_file=basis_set_file,
        )
        hessian_mode = f"{INITIAL_HESSIAN} fallback"
        if source_stage not in allowed_stages:
            fallback_reason = "missing or invalid L0 checkpoint source stage"
        elif not provenance_matches:
            fallback_reason = "L0 checkpoint provenance does not match candidate"
        else:
            fallback_reason = "matching L0 checkpoint file is missing"
    return {
        **record,
        "water_count": water_count,
        "candidate": candidate,
        "workdir": str(workdir),
        "input": str(input_path),
        "l1_checkpoint": str(checkpoint),
        "l1_hessian_source_stage": source_stage,
        "l1_hessian_source_checkpoint": str(source_checkpoint),
        "l1_hessian_mode": hessian_mode,
        "l1_hessian_fallback_reason": fallback_reason,
        "l1_method": L1_METHOD,
    }


def _apply_oracle_pl1(
    optimized_xyz: Path,
    workdir: Path,
) -> dict[str, object]:
    """Import a completed L1 geometry and call ORACLE's resident PL1 workflow."""

    l1_state = workdir / "l1.xyzin"
    pl1_state = workdir / "pl1.xyzin"
    analyze_structure(optimized_xyz, l1_state, source_kind="xyz")
    refinement = refine_l1_geometry(l1_state, pl1_state)
    return {
        "l1_xyzin": str(l1_state),
        "pl1_xyzin": str(pl1_state),
        "pl1_owner": "ORACLE",
        "pl1_procedure": "matrix_oracle.refine_l1_geometry",
        "pl1_target_count": refinement.target_count,
        "pl1_rotational_constants_mhz": list(refinement.rotational_constants_mhz),
        "pl1_principal_moments_amu_angstrom2": list(
            refinement.principal_moments_amu_angstrom2
        ),
        "pl1_back_transformation_iterations": (
            refinement.back_transformation.iterations
        ),
        "pl1_maximum_residual": refinement.back_transformation.maximum_residual,
    }


def _run(
    record: dict[str, object],
    *,
    executable: str,
    timeout: float,
) -> dict[str, object]:
    result = dict(record)
    workdir = Path(str(record["workdir"]))
    log_path = workdir / "gauin.log"
    started = time.perf_counter()
    if not log_path.exists():
        run = run_gaussian_job(
            workdir,
            executable=executable,
            input_path=Path(str(record["input"])),
            timeout=timeout,
        )
        if run.success is not True:
            result.update(
                status="failed",
                stage="L1 optimization",
                message=run.message,
                wall_seconds=time.perf_counter() - started,
            )
            return result
    try:
        point = read_gaussian_point_result(log_path, require_gradient=False)
        geometry = read_gaussian_log_geometry(log_path)
    except (OSError, ValueError) as exc:
        result.update(
            status="failed",
            stage="L1 optimization",
            message=str(exc),
            wall_seconds=time.perf_counter() - started,
        )
        return result
    if not point.normal_termination:
        result.update(
            status="failed",
            stage="L1 optimization",
            message="Gaussian-compatible L1 job did not terminate normally",
            wall_seconds=time.perf_counter() - started,
        )
        return result
    optimized_xyz = workdir / "l1_optimized.xyz"
    _write_xyz(
        optimized_xyz,
        tuple(geometry.atoms),
        geometry.coordinates_angstrom,
        "SERAPH L1 optimized geometry",
    )
    try:
        pl1 = _apply_oracle_pl1(optimized_xyz, workdir)
    except (OSError, RuntimeError, ValueError) as exc:
        result.update(
            status="failed",
            stage="ORACLE PL1 refinement",
            message=str(exc),
            l1_optimized_energy_hartree=float(point.energy_hartree),
            l1_optimized_xyz=str(optimized_xyz),
            wall_seconds=time.perf_counter() - started,
        )
        return result
    result.update(
        status="completed",
        stage="PL1 completed",
        l1_optimized_energy_hartree=float(point.energy_hartree),
        l1_optimized_xyz=str(optimized_xyz),
        wall_seconds=time.perf_counter() - started,
        **pl1,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("l0_frequency_gvpt2_results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", default="gdv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-job", type=int, default=8)
    parser.add_argument("--memory-gb-per-job", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=float, default=86400.0)
    args = parser.parse_args()
    if args.workers <= 0 or args.threads_per_job <= 0 or args.memory_gb_per_job <= 0:
        raise ValueError("workers, threads and memory per job must be positive")
    source = args.l0_frequency_gvpt2_results.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    basis = packaged_basis_set_path("3F12-")
    prepared = [
        _prepare_l1(
            {**record, "water_count": composition["water_count"]},
            output,
            basis_set_file=basis,
            memory_gb=args.memory_gb_per_job,
            threads=args.threads_per_job,
        )
        for composition in payload["compositions"]
        for record in composition["l1_queue"]
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        evaluated = list(
            executor.map(
                lambda record: _run(
                    record,
                    executable=args.executable,
                    timeout=args.timeout_seconds,
                ),
                prepared,
            )
        )
    by_water: dict[int, list[dict[str, object]]] = {}
    for record in evaluated:
        by_water.setdefault(int(record["water_count"]), []).append(record)
    compositions = [
        {
            "water_count": water_count,
            "candidates": sorted(
                by_water[water_count],
                key=lambda record: (
                    record.get("status") != "completed",
                    float(record.get("l1_optimized_energy_hartree", float("inf"))),
                ),
            ),
        }
        for water_count in sorted(by_water)
    ]
    result = {
        "schema": "matrix.seraph.l1_pl1.v1",
        "source": str(source),
        "l1_route": L1_OPT_ROUTE,
        "l1_fallback_route": L1_FALLBACK_ROUTE,
        "l1_method": L1_METHOD,
        "l1_basis_source": str(basis),
        "pl1_owner": "ORACLE",
        "pl1_procedure": "matrix_oracle.refine_l1_geometry",
        "pl1_is_electronic_structure_optimization": False,
        "compositions": compositions,
    }
    path = output / "l1_pl1_results.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
