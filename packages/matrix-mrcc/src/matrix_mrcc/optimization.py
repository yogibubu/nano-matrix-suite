from __future__ import annotations

from pathlib import Path
from collections.abc import Callable, Sequence
from dataclasses import replace
import os
import shutil
from threading import Lock
import numpy as np

from matrix_engines import QMGeometryResult, optimize_and_hessian, write_opt_hessian_manifest
from .jobs import run_mrcc_job
from .parsers import read_mrcc_point_result, write_mrcc_point_input


def run_mrcc_opt_hessian(
    workdir: Path | str,
    atoms: Sequence[str],
    coordinates_angstrom,
    *,
    executable: str = "dmrcc",
    method: str = "HF",
    basis: str = "STO-3G",
    max_iterations: int = 30,
    gradient_tolerance: float = 1.0e-4,
    hessian_step_bohr: float = 1.0e-3,
    route: str = "native",
    link_sonic_evaluate: Callable | None = None,
    hessian_workers: int = 1,
    timeout: float | None = 600.0,
    cleanup_failed_points: bool = True,
) -> QMGeometryResult:
    """Run MRCC Opt+Hessian directly or through a LINK+SONIC evaluator."""
    if route not in {"native", "link-sonic"}:
        raise ValueError("route must be 'native' or 'link-sonic'")
    if route == "link-sonic":
        if link_sonic_evaluate is None:
            raise ValueError("LINK+SONIC route requires link_sonic_evaluate")
        result = optimize_and_hessian(
            coordinates_angstrom,
            link_sonic_evaluate,
            max_iterations=max_iterations,
            gradient_tolerance=gradient_tolerance,
            hessian_step_bohr=hessian_step_bohr,
            hessian_workers=hessian_workers,
        )
        write_opt_hessian_manifest(workdir, result, backend="mrcc", route=route, settings={"method": method, "basis": basis, "hessian_workers": hessian_workers})
        return result
    root = Path(workdir).resolve(); root.mkdir(parents=True, exist_ok=True)
    counter = {"value": 0}
    counter_lock = Lock()
    def evaluate(coords):
        with counter_lock:
            counter["value"] += 1
            target = root / f"point-{counter['value']:04d}"
        target.mkdir()
        write_mrcc_point_input(target / "MINP", list(atoms), coords, method=method, basis=basis)
        executable_dir = str(Path(executable).resolve().parent)
        path = os.environ.get("PATH", "")
        try:
            result = run_mrcc_job(target, executable=executable, timeout=timeout, env={"PATH": f"{executable_dir}{os.pathsep}{path}"})
            if result.success is not True:
                raise RuntimeError(result.message)
            parsed = read_mrcc_point_result(result.output_path)
            return parsed.energy_hartree, parsed.gradient_hartree_per_bohr
        except Exception:
            if cleanup_failed_points:
                shutil.rmtree(target, ignore_errors=True)
            raise
    try:
        result = optimize_and_hessian(coordinates_angstrom, evaluate, max_iterations=max_iterations, gradient_tolerance=gradient_tolerance, hessian_step_bohr=hessian_step_bohr, hessian_workers=hessian_workers)
    except Exception:
        write_opt_hessian_manifest(root, QMGeometryResult(np.asarray(coordinates_angstrom, dtype=float), float("nan"), np.zeros(np.asarray(coordinates_angstrom).size), np.empty((0, 0)), 0, False), backend="mrcc", route=route, settings={"status": "failed"})
        raise
    manifest = write_opt_hessian_manifest(root, result, backend="mrcc", route=route, settings={"method": method, "basis": basis, "hessian_workers": hessian_workers, "timeout_s": timeout})
    return replace(result, manifest_path=manifest)
