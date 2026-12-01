#!/usr/bin/env python3
"""Run a real, auditable QM-backend qualification through MATRIX contracts."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from matrix_link import (
    OptimizerCoordinateModel,
    OptimizerSettings,
    QMScanBackend,
    ScanPoint,
    optimize_geometry,
    run_qm_scan_points,
)
from matrix_qm import backend_capability


SCHEMA = "matrix.qm-backend-qualification.v1"
BACKENDS = ("gdv", "orca", "xtb", "molpro", "mrcc", "pyscf", "et")
ANGSTROM_TO_BOHR = 1.8897261246257702
ATOMS = ("H", "H")
INITIAL_COORDINATES = np.asarray([[0.0, 0.0, -0.45], [0.0, 0.0, 0.45]])
STRETCH_DIRECTION = np.asarray([0.0, 0.0, -0.5, 0.0, 0.0, 0.5])


def _git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_xyzin(path: Path, coordinates: np.ndarray) -> None:
    lines = ["2", "MATRIX real QM qualification: H2"]
    for atom, xyz in zip(ATOMS, coordinates, strict=True):
        lines.append(f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _backend_spec(name: str, executable: str, timeout: float) -> QMScanBackend:
    basis = "cc-pVDZ" if name == "et" else "STO-3G"
    route = "--gfn 2" if name == "xtb" else ""
    return QMScanBackend(
        name=name,
        route=route,
        method="HF",
        basis=basis,
        executable=executable,
        timeout=timeout,
        properties=("energy", "gradient"),
        processors=1,
        memory_gb=2,
    )


def _point(
    xyzin: Path,
    coordinates: np.ndarray,
    spec: QMScanBackend,
    run_dir: Path,
    index: int,
):
    result = run_qm_scan_points(
        xyzin,
        (ScanPoint(index, 0.0, np.asarray(coordinates, dtype=float)),),
        spec,
        run_dir=run_dir,
    )[0]
    if result.status != "completed":
        raise RuntimeError(result.message or f"{spec.name} point evaluation failed")
    if result.energy_hartree is None or not np.isfinite(result.energy_hartree):
        raise RuntimeError(f"{spec.name} returned no finite energy")
    gradient = np.asarray(result.gradient_hartree_per_bohr, dtype=float)
    if gradient.shape not in {(6,), (2, 3)} or not np.all(np.isfinite(gradient)):
        raise RuntimeError(f"{spec.name} returned an invalid H2 Cartesian gradient")
    return result


def numerical_stretch_hessian(
    minus_gradient,
    plus_gradient,
    *,
    step_angstrom: float,
) -> np.ndarray:
    """Return the H2 stretch Hessian from central differences of real gradients."""
    step = float(step_angstrom)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("Hessian finite-difference step must be positive and finite")
    minus = np.asarray(minus_gradient, dtype=float).reshape(-1)
    plus = np.asarray(plus_gradient, dtype=float).reshape(-1)
    if minus.shape != STRETCH_DIRECTION.shape or plus.shape != STRETCH_DIRECTION.shape:
        raise ValueError("H2 qualification gradients must contain six Cartesian components")
    if not np.all(np.isfinite(minus)) or not np.all(np.isfinite(plus)):
        raise ValueError("H2 qualification gradients must be finite")
    projected_minus = float(STRETCH_DIRECTION @ minus)
    projected_plus = float(STRETCH_DIRECTION @ plus)
    curvature = (projected_plus - projected_minus) / (2.0 * step * ANGSTROM_TO_BOHR)
    hessian = np.asarray([[curvature]], dtype=float)
    if not np.all(np.isfinite(hessian)) or not np.allclose(hessian, hessian.T):
        raise RuntimeError("numerical stretch Hessian is not finite and symmetric")
    return hessian


def _native_hessian(
    name: str,
    executable: str,
    coordinates: np.ndarray,
    run_dir: Path,
    timeout: float,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    if name == "gdv":
        from matrix_gaussian import (
            hessian_input_from_gaussian_log,
            run_gaussian_job,
            write_gaussian_point_input,
        )

        input_path = write_gaussian_point_input(
            run_dir / "gauin.gjf",
            ATOMS,
            coordinates,
            route="#p HF/STO-3G Freq",
            ensure_force=False,
        )
        run = run_gaussian_job(
            run_dir, executable=executable, input_path=input_path, timeout=timeout
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        return hessian_input_from_gaussian_log(run.log_path)
    if name == "orca":
        from matrix_orca import (
            hessian_input_from_orca_output,
            run_orca_job,
            write_orca_point_input,
        )

        input_path = write_orca_point_input(
            run_dir / "orca.inp", ATOMS, coordinates, route="HF STO-3G Freq"
        )
        run = run_orca_job(
            run_dir, executable=executable, input_path=input_path, timeout=timeout
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        return hessian_input_from_orca_output(run.output_path)
    if name == "xtb":
        xyzin = run_dir / "h2.xyzin"
        _write_xyzin(xyzin, coordinates)
        spec = replace(
            _backend_spec(name, executable, timeout),
            properties=("energy", "gradient", "hessian"),
        )
        result = _point(xyzin, coordinates, spec, run_dir / "point", 0)
        matrix = np.asarray(result.hessian_hartree_per_bohr2, dtype=float)
        return _native_hessian_record(matrix, source="xtb-native")
    if name == "pyscf":
        from matrix_pyscf import (
            hessian_input_from_pyscf_output,
            run_pyscf_job,
            write_pyscf_hessian_input,
        )

        input_path = write_pyscf_hessian_input(
            run_dir / "pyscf_job.py", ATOMS, coordinates, method="HF", basis="STO-3G"
        )
        run = run_pyscf_job(
            run_dir, executable=executable, input_path=input_path, timeout=timeout
        )
        if run.success is not True:
            raise RuntimeError(run.message)
        return hessian_input_from_pyscf_output(run.output_path, input_path=input_path)
    raise ValueError(f"{name} has no native Hessian qualification route")


def _native_hessian_record(matrix: np.ndarray, *, source: str):
    from types import SimpleNamespace

    return SimpleNamespace(
        cartesian_hessian=np.asarray(matrix, dtype=float),
        harmonic_frequencies_cm=np.asarray([], dtype=float),
        source=source,
    )


def _stage_record(started: float, **values) -> dict[str, object]:
    return {"status": "passed", "elapsed_seconds": time.monotonic() - started, **values}


def qualify_backend(
    name: str,
    executable: str,
    work_root: Path,
    *,
    timeout: float,
    hessian_step_angstrom: float,
) -> dict[str, object]:
    root = work_root / name
    root.mkdir(parents=True, exist_ok=True)
    xyzin = root / "h2.xyzin"
    _write_xyzin(xyzin, INITIAL_COORDINATES)
    spec = _backend_spec(name, executable, timeout)
    stages: dict[str, object] = {}

    started = time.monotonic()
    point = _point(xyzin, INITIAL_COORDINATES, spec, root / "point", 0)
    stages["point"] = _stage_record(
        started,
        energy_hartree=float(point.energy_hartree),
        gradient_max_abs=float(np.max(np.abs(point.gradient_hartree_per_bohr))),
    )

    started = time.monotonic()
    missing = root / "intentionally-missing-executable"
    failed = run_qm_scan_points(
        xyzin,
        (ScanPoint(0, 0.0, INITIAL_COORDINATES.copy()),),
        replace(spec, executable=str(missing)),
        run_dir=root / "controlled-failure",
    )[0]
    if failed.status != "failed" or not failed.message:
        raise RuntimeError(f"{name} did not preserve the controlled failure")
    stages["controlled_failure"] = _stage_record(started, diagnostic=failed.message)

    started = time.monotonic()
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("R(H1,H2)",),
        directions_angstrom=STRETCH_DIRECTION.reshape(1, -1),
        metric_diagonal=np.ones(1),
    )
    optimization = optimize_geometry(
        xyzin,
        run_dir=root / "optimization",
        coordinate_model=model,
        backend=spec,
        settings=OptimizerSettings(
            max_steps=16,
            trust_radius=0.12,
            max_trust_radius=0.20,
            gradient_tolerance=1.0e-3,
            step_tolerance=2.0e-3,
            energy_tolerance=1.0e-7,
        ),
    )
    if not optimization.converged:
        raise RuntimeError(f"{name} LINK optimization ended with {optimization.status}")
    final_coordinates = np.asarray(optimization.final_coordinates_angstrom, dtype=float)
    final_bond = float(np.linalg.norm(final_coordinates[1] - final_coordinates[0]))
    if not 0.5 < final_bond < 1.2:
        raise RuntimeError(f"{name} produced an implausible optimized H-H distance {final_bond}")
    stages["optimization"] = _stage_record(
        started,
        converged=True,
        final_energy_hartree=float(optimization.final_energy_hartree),
        final_bond_angstrom=final_bond,
        qm_evaluations=int(optimization.qm_evaluations),
    )

    started = time.monotonic()
    displacement = STRETCH_DIRECTION.reshape(2, 3) * hessian_step_angstrom
    minus = _point(
        xyzin,
        final_coordinates - displacement,
        spec,
        root / "numerical-hessian" / "minus",
        0,
    )
    plus = _point(
        xyzin,
        final_coordinates + displacement,
        spec,
        root / "numerical-hessian" / "plus",
        1,
    )
    numerical = numerical_stretch_hessian(
        minus.gradient_hartree_per_bohr,
        plus.gradient_hartree_per_bohr,
        step_angstrom=hessian_step_angstrom,
    )
    if numerical[0, 0] <= 0.0:
        raise RuntimeError(f"{name} optimized H2 stretch curvature is not positive")
    stages["numerical_hessian"] = _stage_record(
        started,
        shape=list(numerical.shape),
        stretch_curvature_hartree_per_bohr2=float(numerical[0, 0]),
    )

    capability = backend_capability(name)
    if capability.analytic_hessian_families:
        started = time.monotonic()
        native = _native_hessian(
            name, executable, final_coordinates, root / "native-hessian", timeout
        )
        matrix = np.asarray(native.cartesian_hessian, dtype=float)
        if matrix.shape != (6, 6) or not np.all(np.isfinite(matrix)):
            raise RuntimeError(f"{name} native Hessian is not a finite 6x6 matrix")
        if not np.allclose(matrix, matrix.T, rtol=1.0e-8, atol=1.0e-10):
            raise RuntimeError(f"{name} native Hessian is not symmetric")
        stages["native_hessian"] = _stage_record(
            started,
            shape=list(matrix.shape),
            frequency_count=int(np.asarray(native.harmonic_frequencies_cm).size),
            source=str(native.source),
        )

    return {
        "backend": name,
        "executable": executable,
        "status": "qualified",
        "stages": stages,
    }


def _parse_backend(value: str) -> tuple[str, str]:
    name, separator, executable = value.partition("=")
    normalized = name.strip().casefold()
    if not separator or normalized not in BACKENDS or not executable.strip():
        raise argparse.ArgumentTypeError("backend must be one of NAME=/absolute/executable")
    return normalized, executable.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", action="append", type=_parse_backend, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="MATRIX checkout whose commit and cleanliness are recorded",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--hessian-step-angstrom", type=float, default=0.005)
    args = parser.parse_args()

    requested = dict(args.backend)
    if len(requested) != len(args.backend):
        parser.error("each backend may be specified only once")
    work_root = args.work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    repository = args.repository.resolve()
    results: list[dict[str, object]] = []
    for name, executable in requested.items():
        try:
            results.append(
                qualify_backend(
                    name,
                    executable,
                    work_root,
                    timeout=args.timeout,
                    hessian_step_angstrom=args.hessian_step_angstrom,
                )
            )
        except Exception as exc:  # qualification must preserve backend diagnostics
            results.append(
                {
                    "backend": name,
                    "executable": executable,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    payload = {
        "schema": SCHEMA,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "operating_system": platform.system().lower(),
        "architecture": platform.machine().lower(),
        "python_version": platform.python_version(),
        "git_commit": _git_value(repository, "rev-parse", "HEAD"),
        "dirty_files": len(_git_value(repository, "status", "--porcelain").splitlines()),
        "environment": {
            key: os.environ[key]
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            if key in os.environ
        },
        "requested_backends": list(requested),
        "qualified_backends": [item["backend"] for item in results if item["status"] == "qualified"],
        "failed_backends": [item["backend"] for item in results if item["status"] == "failed"],
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checksum_path = args.output.with_suffix(args.output.suffix + ".sha256")
    checksum_path.write_text(f"{_sha256(args.output)}  {args.output.name}\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if not payload["failed_backends"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
