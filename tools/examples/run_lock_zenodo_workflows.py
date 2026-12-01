#!/usr/bin/env python3
"""Run complete, reproducible methyl and VSPF LOCK example workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_rovib import LAMRotationSurface, write_lam_rotation_surface
from matrix_trinity import LOCKWorkflowRequest, run_lock_workflow


DEFAULT_MODELS = ("methyl/P+F_rel", "vspf/P+F_rel")


def _surface(model: dict[str, object], doi: str) -> LAMRotationSurface:
    order = int(model["torsional_symmetry_order"])
    grid_size = order * (2 * int(model["fourier_limit"]) + 2)
    grid = np.arange(grid_size, dtype=float) * (2.0 * np.pi / grid_size)
    coefficients = {
        name: {
            int(harmonic): np.asarray(real) + 1j * np.asarray(imaginary)
            for harmonic, real, imaginary in model["coefficients"][name]
        }
        for name in ("F", "b", "t", "V")
    }

    def evaluate(name: str) -> np.ndarray:
        return np.real(
            sum(
                np.exp(1j * harmonic * grid).reshape(
                    (-1,) + (1,) * np.ndim(value)
                )
                * value
                for harmonic, value in coefficients[name].items()
            )
        )

    F = evaluate("F")
    rho = evaluate("b") / F[:, None]
    R = evaluate("t") - F[:, None, None] * rho[:, :, None] * rho[:, None, :]
    return LAMRotationSurface(
        coordinates=(grid,),
        potential_MHz=evaluate("V"),
        F_MHz=F[:, None, None],
        rho=rho[:, :, None],
        R_MHz=R,
        periodic=(True,),
        torsional_symmetry_order=order,
        nuclear_spin_weights=tuple(model["nuclear_spin_weights"]),
        metadata={"reference_doi": doi},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "fixture",
        type=Path,
        nargs="?",
        default=Path("tests/fixtures/lock/zenodo_23365308_reference.json"),
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--j-max", type=int, default=2)
    arguments = parser.parse_args()
    fixture = json.loads(arguments.fixture.read_text())
    doi = str(fixture["reference"]["doi"])
    selected = tuple(arguments.models or DEFAULT_MODELS)
    unknown = sorted(set(selected) - set(fixture["models"]))
    if unknown:
        raise ValueError(f"unknown fixture models: {', '.join(unknown)}")
    summary: dict[str, object] = {
        "schema": "matrix.lock.example_workflows.v1",
        "fixture": str(arguments.fixture.resolve()),
        "models": {},
    }
    for name in selected:
        model = fixture["models"][name]
        model_dir = arguments.outdir / name.replace("/", "_").replace("+", "plus")
        model_dir.mkdir(parents=True, exist_ok=True)
        surface_path = write_lam_rotation_surface(
            model_dir / "trinity_surface.npz",
            _surface(model, doi),
        )
        workflow = run_lock_workflow(
            LOCKWorkflowRequest(
                surface=surface_path,
                outdir=model_dir / "lock",
                j_max=arguments.j_max,
                lam_states=(
                    int(model["torsional_symmetry_order"])
                    * int(model["contracted_states_per_sector"])
                ),
                levels_per_j=None,
                dipole_au=(1.0, 0.0, 0.0),
                temperature_K=float(fixture["conditions"]["temperature_K"]),
                maximum_lam_state=int(model["torsional_state_max"]),
                assembly_backend="auto",
                diagonalizer_backend="scipy",
            )
        )
        summary["models"][name] = {
            "surface": str(surface_path),
            "workflow": str(workflow.manifest),
            "levels": str(workflow.levels),
            "lines": None if workflow.lines is None else str(workflow.lines),
            "transition_count": workflow.transition_count,
        }
    arguments.outdir.mkdir(parents=True, exist_ok=True)
    summary_path = arguments.outdir / "lock_examples.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
