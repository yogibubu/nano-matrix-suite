#!/usr/bin/env python3
"""Benchmark LINK geometry optimization over the maintained molecular cases."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

from matrix_link import OptimizerSettings, QMScanBackend, optimize_geometry  # noqa: E402


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    atoms: tuple[str, ...]
    coords: tuple[tuple[float, float, float], ...]


CASES: dict[str, BenchmarkCase] = {
    "h2o": BenchmarkCase(
        "h2o",
        ("O", "H", "H"),
        (
            (0.000000, 0.000000, 0.000000),
            (0.000000, 0.000000, 1.100000),
            (0.000000, 1.050000, -0.250000),
        ),
    ),
    "nh3": BenchmarkCase(
        "nh3",
        ("N", "H", "H", "H"),
        (
            (0.000000, 0.000000, 0.000000),
            (0.000000, 0.960000, 0.420000),
            (0.831384, -0.480000, 0.420000),
            (-0.831384, -0.480000, 0.420000),
        ),
    ),
    "h2co": BenchmarkCase(
        "h2co",
        ("C", "O", "H", "H"),
        (
            (0.000000, 0.000000, 0.000000),
            (0.000000, 0.000000, 1.280000),
            (0.000000, 0.980000, -0.640000),
            (0.000000, -0.980000, -0.640000),
        ),
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run small LINK optimizer benchmarks.")
    parser.add_argument("--outdir", type=Path, default=ROOT / "working" / "link_optimizer_benchmarks")
    parser.add_argument("--executable", help="Gaussian/gdv executable; default searches PATH")
    parser.add_argument("--cases", default="h2o,nh3,h2co", help="Comma-separated case names")
    parser.add_argument(
        "--route",
        default="#p HF/STO-3G Force",
        help=(
            "Route for FD modes. The current Gaussian point adapter parses force logs; "
            "the optimizer ignores gradients in these modes when prefer_analytic_gradient=False."
        ),
    )
    parser.add_argument("--force-route", default="#p HF/STO-3G Force")
    parser.add_argument("--opt-route", default="#p HF/STO-3G Opt")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--skip-gaussian-opt", action="store_true")
    args = parser.parse_args(argv)

    executable = args.executable or _find_gaussian()
    if executable is None:
        raise SystemExit("Gaussian executable not found; pass --executable")
    selected = [_case_name(item) for item in args.cases.split(",") if item.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for case_name in selected:
        case = CASES[case_name]
        case_dir = args.outdir / case.name
        case_dir.mkdir(parents=True, exist_ok=True)
        xyzin = case_dir / f"{case.name}.xyzin"
        _write_xyzin(xyzin, case)
        opt_ref = None
        if not args.skip_gaussian_opt:
            opt_ref = _run_gaussian_opt(case, case_dir / "gaussian_opt", executable, args.opt_route, args.timeout)
            rows.append(_gaussian_opt_row(case, opt_ref))
        rows.extend(
            _run_link_modes(
                case=case,
                xyzin=xyzin,
                case_dir=case_dir,
                executable=executable,
                route=args.route,
                force_route=args.force_route,
                timeout=args.timeout,
                max_steps=args.max_steps,
                reference=opt_ref,
            )
        )

    csv_path = args.outdir / "link_optimizer_benchmark.csv"
    md_path = args.outdir / "link_optimizer_benchmark.md"
    _write_csv(csv_path, rows)
    _write_markdown(md_path, rows)
    print(f"csv: {csv_path}")
    print(f"markdown: {md_path}")
    return 0


def _case_name(text: str) -> str:
    name = text.strip().lower()
    if name not in CASES:
        raise SystemExit(f"Unknown benchmark case {name!r}; available: {', '.join(sorted(CASES))}")
    return name


def _find_gaussian() -> str | None:
    for name in ("g16", "gdv", "gaussian", "g09"):
        found = shutil.which(name)
        if found:
            return found
    local = Path.home() / "gdv_j32p" / "gdv" / "gdv"
    return str(local) if local.exists() else None


def _write_xyzin(path: Path, case: BenchmarkCase) -> None:
    lines = [str(len(case.atoms)), f"{case.name} LINK optimizer benchmark"]
    for atom, xyz in zip(case.atoms, case.coords, strict=True):
        lines.append(f"{atom:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_link_modes(
    *,
    case: BenchmarkCase,
    xyzin: Path,
    case_dir: Path,
    executable: str,
    route: str,
    force_route: str,
    timeout: float,
    max_steps: int,
    reference: dict[str, object] | None,
) -> list[dict[str, object]]:
    modes = (
        (
            "link_analytic_gradient",
            QMScanBackend("gaussian", route=force_route, executable=executable, timeout=timeout),
            OptimizerSettings(max_steps=max_steps, trust_radius=0.15, max_trust_radius=0.25),
        ),
        (
            "link_energy_fd_full",
            QMScanBackend("gaussian", route=route, executable=executable, timeout=timeout),
            OptimizerSettings(
                max_steps=max_steps,
                trust_radius=0.15,
                max_trust_radius=0.25,
                prefer_analytic_gradient=False,
            ),
        ),
        (
            "link_energy_fd_selective",
            QMScanBackend("gaussian", route=route, executable=executable, timeout=timeout),
            OptimizerSettings(
                max_steps=max_steps,
                trust_radius=0.15,
                max_trust_radius=0.25,
                prefer_analytic_gradient=False,
                selective_fd_refresh=True,
                fd_refresh_interval=2,
                fd_gradient_change_tolerance=1.0e-5,
                fd_parallel_workers=2,
            ),
        ),
    )
    rows: list[dict[str, object]] = []
    for mode_name, backend, settings in modes:
        run_dir = case_dir / mode_name
        start = time.perf_counter()
        result = optimize_geometry(xyzin, run_dir=run_dir, backend=backend, settings=settings, timeout=timeout)
        wall = time.perf_counter() - start
        summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
        rows.append(_link_row(case, mode_name, summary, wall, reference, run_dir))
    return rows


def _run_gaussian_opt(
    case: BenchmarkCase,
    run_dir: Path,
    executable: str,
    route: str,
    timeout: float,
) -> dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    gjf = run_dir / f"{case.name}.gjf"
    lines = [f"%chk={case.name}.chk", route, "", f"{case.name} reference opt", "", "0 1"]
    for atom, xyz in zip(case.atoms, case.coords, strict=True):
        lines.append(f"{atom:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    lines.extend(["", ""])
    gjf.write_text("\n".join(lines), encoding="utf-8")
    start = time.perf_counter()
    completed = subprocess.run(
        [executable, str(gjf)],
        cwd=run_dir,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    wall = time.perf_counter() - start
    log = run_dir / f"{case.name}.log"
    if not log.exists():
        log.write_text(completed.stdout, encoding="utf-8")
    text = log.read_text(errors="ignore")
    energies = [float(item) for item in re.findall(r"SCF Done:\s+E\([^)]*\)\s+=\s+(-?\d+\.\d+)", text)]
    coords = _last_gaussian_orientation(text, len(case.atoms))
    return {
        "status": "completed" if "Optimization completed" in text else "failed",
        "converged": "Optimization completed" in text,
        "energy": energies[-1] if energies else math.nan,
        "coords": coords,
        "wall_seconds": wall,
        "run_dir": str(run_dir),
    }


def _last_gaussian_orientation(text: str, natoms: int) -> list[list[float]]:
    blocks: list[list[list[float]]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Standard orientation:" not in line and "Input orientation:" not in line:
            continue
        block: list[list[float]] = []
        j = i + 5
        while j < len(lines) and "-----" not in lines[j]:
            parts = lines[j].split()
            if len(parts) >= 6 and parts[0].isdigit():
                block.append([float(parts[3]), float(parts[4]), float(parts[5])])
            j += 1
        if len(block) == natoms:
            blocks.append(block)
    return blocks[-1] if blocks else []


def _gaussian_opt_row(case: BenchmarkCase, data: dict[str, object]) -> dict[str, object]:
    return {
        "case": case.name,
        "mode": "gaussian_opt",
        "converged": data["converged"],
        "status": data["status"],
        "energy_hartree": data["energy"],
        "energy_delta_to_gaussian_opt_hartree": 0.0,
        "geometry_rmsd_to_gaussian_opt_angstrom": 0.0,
        "qm_evaluations": "",
        "cache_hits": "",
        "refreshed_coordinate_count": "",
        "predicted_coordinate_count": "",
        "wall_seconds": data["wall_seconds"],
        "run_dir": data["run_dir"],
    }


def _link_row(
    case: BenchmarkCase,
    mode: str,
    summary: dict[str, object],
    wall_seconds: float,
    reference: dict[str, object] | None,
    run_dir: Path,
) -> dict[str, object]:
    energy = float(summary["final_energy_hartree"])
    ref_energy = float(reference["energy"]) if reference and reference.get("energy") is not None else math.nan
    coords = summary.get("final_coordinates_angstrom") or []
    ref_coords = reference.get("coords") if reference else []
    return {
        "case": case.name,
        "mode": mode,
        "converged": summary["converged"],
        "status": summary["status"],
        "energy_hartree": energy,
        "energy_delta_to_gaussian_opt_hartree": energy - ref_energy if math.isfinite(ref_energy) else "",
        "geometry_rmsd_to_gaussian_opt_angstrom": _rmsd(coords, ref_coords) if ref_coords else "",
        "qm_evaluations": summary["qm_evaluations"],
        "cache_hits": summary["cache_hits"],
        "refreshed_coordinate_count": _sum_iterations(summary, "refreshed_coordinate_count"),
        "predicted_coordinate_count": _sum_iterations(summary, "predicted_coordinate_count"),
        "wall_seconds": wall_seconds,
        "run_dir": str(run_dir),
    }


def _sum_iterations(summary: dict[str, object], key: str) -> int:
    return int(sum(int(item.get(key, 0)) for item in summary.get("iterations", [])))


def _rmsd(coords: object, ref_coords: object) -> float:
    if not coords or not ref_coords:
        return math.nan
    left = [[float(v) for v in row] for row in coords]  # type: ignore[union-attr]
    right = [[float(v) for v in row] for row in ref_coords]  # type: ignore[union-attr]
    if len(left) != len(right):
        return math.nan
    total = 0.0
    count = 0
    for row_left, row_right in zip(left, right, strict=True):
        for a, b in zip(row_left, row_right, strict=True):
            total += (a - b) * (a - b)
            count += 1
    return math.sqrt(total / count) if count else math.nan


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "case",
        "mode",
        "converged",
        "status",
        "energy_hartree",
        "energy_delta_to_gaussian_opt_hartree",
        "geometry_rmsd_to_gaussian_opt_angstrom",
        "qm_evaluations",
        "cache_hits",
        "refreshed_coordinate_count",
        "predicted_coordinate_count",
        "wall_seconds",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    columns = [
        "case",
        "mode",
        "converged",
        "status",
        "energy_hartree",
        "qm_evaluations",
        "cache_hits",
        "refreshed_coordinate_count",
        "predicted_coordinate_count",
        "wall_seconds",
    ]
    lines = [
        "# LINK Optimizer Benchmark",
        "",
        "FD modes use only energies inside LINK. With the current Gaussian adapter,",
        "the point route still includes `Force` so the normalized point parser can read the log;",
        "the Cartesian gradient is ignored in those modes.",
        "",
        "|" + "|".join(columns) + "|",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in rows:
        lines.append("|" + "|".join(_format_cell(row.get(column, "")) for column in columns) + "|")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_cell(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
