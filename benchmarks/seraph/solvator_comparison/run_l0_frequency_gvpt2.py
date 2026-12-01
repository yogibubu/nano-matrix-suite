"""Validate SERAPH L0 minima and compute their L0 GVPT2 observables."""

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

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_core import calculation_execution_directive  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    parse_gaussian_rovib_log,
    read_gaussian_fundamentals,
    run_gaussian_job,
    summarize_gaussian_log,
    write_gaussian_point_input,
)


L0_HARMONIC_ROUTE = (
    "#p B3LYP/6-31+G* EmpiricalDispersion=GD3BJ Freq"
)
L0_GVPT2_ROUTE = (
    "#p B3LYP/6-31+G* EmpiricalDispersion=GD3BJ "
    "Geom=AllCheck Guess=TCheck Freq=Anharmonic"
)
INITIAL_HESSIAN = calculation_execution_directive(
    "gaussian.initial_hessian.owner_selected.v1"
).keyword


def _prepare_harmonic(
    record: dict[str, object],
    output: Path,
    *,
    memory_gb: int,
    threads: int,
) -> dict[str, object]:
    water_count = int(record["water_count"])
    candidate = int(record["candidate"])
    elements, coordinates, _comment = read_xyz_atoms_coords(
        Path(str(record["source_xyz"]))
    )
    workdir = output / f"{water_count}w" / f"candidate{candidate:03d}" / "harmonic"
    checkpoint = workdir / "l0.chk"
    input_path = write_gaussian_point_input(
        workdir / "gauin.gjf",
        tuple(elements),
        coordinates,
        route=L0_HARMONIC_ROUTE,
        title=f"SERAPH L0 frequencies: {water_count} waters, candidate {candidate}",
        link0=(
            f"%chk={checkpoint.name}",
            f"%mem={memory_gb}GB",
            f"%nprocshared={threads}",
        ),
        ensure_force=False,
    )
    return {
        **record,
        "water_count": water_count,
        "candidate": candidate,
        "harmonic_workdir": str(workdir),
        "harmonic_input": str(input_path),
        "l0_checkpoint": str(checkpoint),
    }


def _run_harmonic(
    record: dict[str, object],
    *,
    executable: str,
    timeout: float,
) -> dict[str, object]:
    result = dict(record)
    workdir = Path(str(record["harmonic_workdir"]))
    log_path = workdir / "gauin.log"
    started = time.perf_counter()
    if not log_path.exists():
        run = run_gaussian_job(
            workdir,
            executable=executable,
            input_path=Path(str(record["harmonic_input"])),
            timeout=timeout,
        )
        if run.success is not True:
            result.update(
                status="failed",
                stage="L0 harmonic frequencies",
                message=run.message,
                wall_seconds=time.perf_counter() - started,
            )
            return result
    summary = summarize_gaussian_log(log_path)
    frequencies = tuple(float(value) for value in summary.frequencies_cm)
    checkpoint = Path(str(record["l0_checkpoint"]))
    if not summary.normal_termination or not frequencies or not checkpoint.is_file():
        result.update(
            status="failed",
            stage="L0 harmonic frequencies",
            message="incomplete harmonic result or missing L0 checkpoint",
            harmonic_frequencies_cm1=list(frequencies),
            wall_seconds=time.perf_counter() - started,
        )
        return result
    imaginary = [value for value in frequencies if value <= 0.0]
    result.update(
        harmonic_frequencies_cm1=list(frequencies),
        harmonic_frequency_count=len(frequencies),
        nonpositive_frequency_count=len(imaginary),
        minimum_harmonic_frequency_cm1=min(frequencies),
        all_harmonic_frequencies_positive=not imaginary,
        harmonic_log=str(log_path),
        wall_seconds=time.perf_counter() - started,
    )
    if imaginary:
        result.update(
            status="rejected",
            stage="L0 minimum validation",
            message="one or more L0 harmonic frequencies are non-positive",
            selected_for_gvpt2=False,
            selected_for_l1=False,
        )
    else:
        result.update(
            status="harmonic-pass",
            stage="L0 minimum validation",
            message="all L0 harmonic frequencies are positive",
            selected_for_gvpt2=True,
        )
    return result


def _write_gvpt2_input(
    path: Path,
    *,
    checkpoint: str,
    memory_gb: int,
    threads: int,
) -> Path:
    lines = [
        f"%chk={checkpoint}",
        f"%mem={memory_gb}GB",
        f"%nprocshared={threads}",
        L0_GVPT2_ROUTE,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_gvpt2(
    record: dict[str, object],
    *,
    executable: str,
    timeout: float,
    memory_gb: int,
    threads: int,
) -> dict[str, object]:
    result = dict(record)
    root = Path(str(record["harmonic_workdir"])).parent
    workdir = root / "gvpt2"
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "l0_gvpt2.chk"
    if not checkpoint.exists():
        shutil.copy2(Path(str(record["l0_checkpoint"])), checkpoint)
    input_path = _write_gvpt2_input(
        workdir / "gauin.gjf",
        checkpoint=checkpoint.name,
        memory_gb=memory_gb,
        threads=threads,
    )
    log_path = workdir / "gauin.log"
    started = time.perf_counter()
    if not log_path.exists():
        run = run_gaussian_job(
            workdir,
            executable=executable,
            input_path=input_path,
            timeout=timeout,
        )
        if run.success is not True:
            result.update(
                status="failed",
                stage="L0 GVPT2",
                message=run.message,
                gvpt2_wall_seconds=time.perf_counter() - started,
            )
            return result
    summary = summarize_gaussian_log(log_path)
    if not summary.normal_termination:
        result.update(
            status="failed",
            stage="L0 GVPT2",
            message="GVPT2 did not terminate normally",
            gvpt2_wall_seconds=time.perf_counter() - started,
        )
        return result
    try:
        harmonic = tuple(float(value) for value in record["harmonic_frequencies_cm1"])
        fundamentals = read_gaussian_fundamentals(log_path, harmonic)
        rovib = parse_gaussian_rovib_log(log_path, invert_imaginary_modes=False)
    except (OSError, ValueError) as exc:
        result.update(
            status="failed",
            stage="L0 GVPT2 analysis",
            message=str(exc),
            gvpt2_wall_seconds=time.perf_counter() - started,
        )
        return result
    delta = rovib.deltabvib
    rotational = rovib.rotational
    result.update(
        status="completed",
        stage="L0 GVPT2 completed",
        selected_for_l1=True,
        gvpt2_log=str(log_path),
        anharmonic_frequencies_cm1=[
            float(row.fundamental_cm) for row in fundamentals
        ],
        gvpt2_fundamental_status=[row.status for row in fundamentals],
        vibrational_correction_rotational_constants_mhz=(
            None
            if delta is None or not delta.available
            else [
                delta.delta_A_MHz,
                delta.delta_B_MHz,
                delta.delta_C_MHz,
            ]
        ),
        gvpt2_equilibrium_rotational_constants_mhz=(
            None if rotational is None else rotational.equilibrium_MHz
        ),
        gvpt2_ground_state_rotational_constants_mhz=(
            None if rotational is None else rotational.ground_state_MHz
        ),
        gvpt2_wall_seconds=time.perf_counter() - started,
    )
    return result


def _select_gvpt2_survivors(
    harmonic: list[dict[str, object]],
    *,
    max_downstream_water_count: int | None,
) -> list[dict[str, object]]:
    """Limit expensive post-harmonic stages without weakening minimum validation."""

    survivors = []
    for record in harmonic:
        if record.get("selected_for_gvpt2") is not True:
            continue
        water_count = int(record["water_count"])
        if (
            max_downstream_water_count is not None
            and water_count > max_downstream_water_count
        ):
            record.update(
                selected_for_gvpt2=False,
                selected_for_l1=False,
                downstream_exclusion_reason=(
                    "gas-phase spectroscopic exploitation limited to aggregates "
                    f"with at most {max_downstream_water_count} solvent molecules"
                ),
            )
            continue
        record.update(
            selected_for_l1=True,
            l1_selection_stage="positive L0 harmonic minimum",
        )
        survivors.append(record)
    return survivors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("l0_optimization_results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", default="gdv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-job", type=int, default=8)
    parser.add_argument("--memory-gb-per-job", type=int, default=16)
    parser.add_argument("--harmonic-timeout-seconds", type=float, default=86400.0)
    parser.add_argument("--gvpt2-timeout-seconds", type=float, default=604800.0)
    parser.add_argument("--max-downstream-water-count", type=int)
    parser.add_argument(
        "--defer-gvpt2",
        action="store_true",
        help="write the harmonic L1 handoff before running L0 anharmonic jobs",
    )
    args = parser.parse_args()
    if (
        args.max_downstream_water_count is not None
        and args.max_downstream_water_count <= 0
    ):
        raise ValueError("maximum downstream water count must be positive")
    source = args.l0_optimization_results.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepared = [
        _prepare_harmonic(
            {**record, "water_count": composition["water_count"]},
            output,
            memory_gb=args.memory_gb_per_job,
            threads=args.threads_per_job,
        )
        for composition in payload["compositions"]
        for record in composition["l0_frequency_gvpt2_queue"]
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        harmonic = list(
            executor.map(
                lambda record: _run_harmonic(
                    record,
                    executable=args.executable,
                    timeout=args.harmonic_timeout_seconds,
                ),
                prepared,
            )
        )
    survivors = _select_gvpt2_survivors(
        harmonic,
        max_downstream_water_count=args.max_downstream_water_count,
    )
    if args.defer_gvpt2:
        gvpt2 = []
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            gvpt2 = list(
                executor.map(
                    lambda record: _run_gvpt2(
                        record,
                        executable=args.executable,
                        timeout=args.gvpt2_timeout_seconds,
                        memory_gb=args.memory_gb_per_job,
                        threads=args.threads_per_job,
                    ),
                    survivors,
                )
            )
    by_key = {
        (int(record["water_count"]), int(record["candidate"])): record
        for record in gvpt2
    }
    evaluated = [
        by_key.get(
            (int(record["water_count"]), int(record["candidate"])), record
        )
        for record in harmonic
    ]
    by_water: dict[int, list[dict[str, object]]] = {}
    for record in evaluated:
        by_water.setdefault(int(record["water_count"]), []).append(record)
    compositions = []
    for water_count in sorted(by_water):
        records = by_water[water_count]
        l1_queue = [
            {
                **record,
                "l1_method": "revDSD-PBEP86-D3BJ/3F12-",
                "l1_geometry_source": record["source_xyz"],
                "l1_hessian_checkpoint": record["l0_checkpoint"],
                "l1_hessian_source_stage": "L0 harmonic frequencies",
                "l1_hessian_source_water_count": int(record["water_count"]),
                "l1_hessian_source_candidate": int(record["candidate"]),
            }
            for record in records
            if record.get("selected_for_l1") is True
        ]
        compositions.append(
            {
                "water_count": water_count,
                "evaluated_candidates": records,
                "positive_frequency_count": sum(
                    record.get("all_harmonic_frequencies_positive") is True
                    for record in records
                ),
                "l1_queue": l1_queue,
            }
        )
    result = {
        "schema": "matrix.seraph.l0_frequency_gvpt2.v1",
        "source": str(source),
        "harmonic_route": L0_HARMONIC_ROUTE,
        "minimum_definition": "all L0 harmonic frequencies strictly positive",
        "gvpt2_route": L0_GVPT2_ROUTE,
        "gvpt2_deferred": args.defer_gvpt2,
        "exploitation_order": (
            "L0 harmonic frequencies -> L1 optimization -> PL1 -> L0 GVPT2"
            if args.defer_gvpt2
            else "L0 harmonic frequencies -> L0 GVPT2"
        ),
        "max_downstream_water_count": args.max_downstream_water_count,
        "downstream_scope": (
            "all positive-frequency aggregates"
            if args.max_downstream_water_count is None
            else (
                "GVPT2, L1 and PL1 restricted to aggregates with at most "
                f"{args.max_downstream_water_count} solvent molecules"
            )
        ),
        "l1_checkpoint_contract": (
            "L1 must use ReadFC, Guess=Read and Geom=Checkpoint from the "
            "same candidate's L0 optimization or L0 harmonic-frequency checkpoint; "
            "if that checkpoint is missing or mismatched, L1 falls back to "
            f"{INITIAL_HESSIAN}"
        ),
        "compositions": compositions,
    }
    path = output / "l0_frequency_gvpt2_results.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
