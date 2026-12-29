"""Cartesian candidate adapter to LINK's existing geometry minimizer."""

from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np

from matrix_core import read_sectioned_lines, replace_xyz_block_in_lines, write_sectioned_lines

from .optimizer import (
    GeometryEvaluationService,
    OptimizerSettings,
    coordinate_model_from_xyzin,
    optimize_geometry,
)
from .scan import PESExplorationPolicy, PointEvaluationResult
from .sentinel_protocol import validate_local_optimization_settings


def minimize_cartesian_candidate(
    calculator: GeometryEvaluationService,
    coordinates_angstrom: np.ndarray,
    *,
    point_id: str,
    cycle: int,
    settings: dict[str, object],
) -> tuple[np.ndarray, PointEvaluationResult]:
    """Return a converged minimum, preserving LINK's solver and convergence rules.

    Each proposal has its own persistent seed and optimizer/cache directory.
    An unconverged relaxation is an error, never a basin energy.
    """
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    if xyz.shape != calculator.reference_coordinates.shape or not np.isfinite(xyz).all():
        raise ValueError("candidate geometry differs from the calculator atom count")
    controls = validate_local_optimization_settings(settings)
    key = hashlib.sha256(point_id.encode()).hexdigest()[:16]
    root = calculator.run_dir / "local_minima" / f"cycle_{cycle:04d}-{key}"
    root.mkdir(parents=True, exist_ok=True)
    seed = root / "candidate.xyzin"
    if seed.exists():
        from matrix_chem import read_xyzin_geometry

        old = read_xyzin_geometry(seed)
        if tuple(old.atoms) != calculator.atoms or not np.allclose(
            old.coordinates_angstrom, xyz, rtol=0.0, atol=1e-14,
        ):
            raise ValueError("saved local-minimization seed differs from the proposal")
    else:
        from matrix_chem import build_geometry_identity_certificate, write_geometry_identity_certificate

        lines = [str(len(xyz)), "LINK local-minimization candidate"]
        lines.extend(
            f"{atom} {x:.17g} {y:.17g} {z:.17g}"
            for atom, (x, y, z) in zip(calculator.atoms, xyz, strict=True)
        )
        write_sectioned_lines(
            seed, replace_xyz_block_in_lines(read_sectioned_lines(calculator.xyzin_path), lines),
        )
        write_geometry_identity_certificate(
            seed, build_geometry_identity_certificate(calculator.atoms, xyz, calculator.atoms, xyz),
        )
    work = root / "optimizer"
    options = replace(
        OptimizerSettings(), **controls,
        resume=(work / "optimizer_cache.jsonl").exists(),
    )
    model = coordinate_model_from_xyzin(seed, kind="cartesian", pes_exploration=True)
    service = GeometryEvaluationService(
        xyzin_path=seed, run_dir=work, coordinate_model=model,
        backend=calculator.backend, engine_command=calculator.engine_command,
        timeout=calculator.timeout, settings=options,
        pes_exploration_policy=PESExplorationPolicy.monte_carlo(),
    )
    minimum = optimize_geometry(
        seed, run_dir=work, coordinate_model=model, coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True, backend=calculator.backend,
        engine_command=calculator.engine_command, timeout=calculator.timeout,
        settings=options, evaluation_service=service,
    )
    if not minimum.converged:
        raise RuntimeError(f"LINK local minimum did not converge: {minimum.summary_path}")
    result = PointEvaluationResult(
        point_index=cycle, displacement=0.0,
        energy_hartree=minimum.final_energy_hartree,
        backend_coordinates_angstrom=minimum.final_coordinates_angstrom,
        source="LINK.optimize_geometry",
        execution={
            "energy_evaluations": minimum.energy_evaluations,
            "gradient_evaluations": minimum.gradient_evaluations,
            "local_optimization": {
                "converged": True, "steps": len(minimum.iterations),
                "summary_path": str(minimum.summary_path),
            },
        },
    )
    return np.asarray(minimum.final_coordinates_angstrom), result
