#!/usr/bin/env python3
"""Five-membered, chemically labelled SONIC pseudorotation benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from matrix_chem import (
    preprocess_to_enriched_xyz,
    kabsch_align,
    read_geometry,
    read_topology_automorphism_orbits,
    select_topology_automorphism_orbit,
    write_validation_section,
)
from matrix_link import (
    QMScanBackend,
    ScanPoint,
    hybrid_internal_coordinate_step,
    run_qm_scan_points,
)
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step
from matrix_smith import (
    build_gic_b_matrix,
    build_sonic_pseudorotation_cycle,
    evaluate_gic_values,
    write_gicforge_build_sections,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reference" / "oxolane_gfn2xtb.xyz"
MODELS = ("triangular_flap", "charm")


def _evaluate(definition, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
    b_matrix = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
        dtype=float,
    )
    return values, b_matrix


def _write_xyz(path: Path, atoms: tuple[str, ...], coordinates: np.ndarray, comment: str) -> None:
    lines = [str(len(atoms)), comment]
    lines.extend(
        f"{atom:2s} {x:16.10f} {y:16.10f} {z:16.10f}"
        for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _prepare_model(model: str, run_root: Path, image_count: int) -> dict[str, object]:
    model_root = run_root / model
    model_root.mkdir(parents=True, exist_ok=True)
    reference = model_root / "reference.xyzin"
    preprocess_to_enriched_xyz(SOURCE, reference)
    write_validation_section(reference)
    orbit = select_topology_automorphism_orbit(
        read_topology_automorphism_orbits(reference),
        kind="RING",
        index=1,
    )
    definition = write_gicforge_build_sections(
        reference,
        symmetrize=False,
        ring_puckering_model=model,
    )
    ring_indices = tuple(
        index
        for index, coordinate in enumerate(definition.gics)
        if coordinate.family == "RING_PUCKER_COMPONENT"
    )
    if len(ring_indices) != 2:
        raise RuntimeError(
            f"{model} produced {len(ring_indices)} ring coordinates for a five-membered ring"
        )

    geometry = read_geometry(SOURCE)
    atoms = tuple(geometry.atoms)
    initial = np.asarray(geometry.coordinates_angstrom, dtype=float)
    initial_values, initial_b = _evaluate(definition, initial)
    ring_b = initial_b[list(ring_indices), :]
    metric = np.linalg.inv(ring_b @ ring_b.T)
    images = build_sonic_pseudorotation_cycle(
        initial_values[list(ring_indices)],
        images=image_count,
        metric=metric,
        include_closure=True,
    )

    current = initial.copy()
    records: list[dict[str, object]] = []
    scan_points: list[ScanPoint] = []
    realized_geometries = []
    for image in images:
        current_values, _ = _evaluate(definition, current)
        target_values = current_values.copy()
        target_values[list(ring_indices)] = np.asarray(image.values)
        transformed = hybrid_internal_coordinate_step(
            definition,
            current,
            target_values,
            lambda trial: _evaluate(definition, trial),
            tolerance=1.0e-9,
            max_continuation_increment=0.10,
            max_substeps=64,
        )
        if transformed.converged:
            realized = np.asarray(transformed.coordinates_angstrom, dtype=float)
            converged = True
            fallback_iterations = 0
        else:
            fallback = nonlinear_internal_coordinate_step(
                transformed.coordinates_angstrom,
                target_values,
                lambda trial: _evaluate(definition, trial),
                tolerance=1.0e-9,
                max_iterations=100,
            )
            realized = np.asarray(fallback.coordinates_angstrom, dtype=float)
            converged = bool(fallback.converged)
            fallback_iterations = int(fallback.iterations)
        values, b_matrix = _evaluate(definition, realized)
        residual = values[list(ring_indices)] - np.asarray(image.values)
        singular_values = np.linalg.svd(b_matrix[list(ring_indices), :], compute_uv=False)
        xyz_path = model_root / "images" / f"image_{image.index:03d}.xyz"
        _write_xyz(
            xyz_path,
            atoms,
            realized,
            f"{model} pseudorotation phase={360.0 * image.arc_fraction:.1f} deg",
        )
        records.append(
            {
                "index": image.index,
                "phase_degrees": 360.0 * image.arc_fraction,
                "target_ring_values": list(image.values),
                "realized_ring_values": [float(value) for value in values[list(ring_indices)]],
                "ring_residual_norm": float(np.linalg.norm(residual)),
                "backtransform_converged": converged,
                "backtransform_substeps": int(transformed.substeps),
                "backtransform_corrector_iterations": int(
                    transformed.corrector_iterations
                ),
                "backtransform_fallback_iterations": fallback_iterations,
                "ring_b_singular_values": [float(value) for value in singular_values],
                "ring_b_condition": float(singular_values[0] / singular_values[-1]),
                "xyz": str(xyz_path.relative_to(run_root)),
            }
        )
        scan_points.append(
            ScanPoint(
                index=image.index,
                displacement=image.arc_fraction,
                coordinates_angstrom=realized,
                xyz_path=xyz_path,
                result_path=model_root / "vertical" / f"image_{image.index:03d}.json",
            )
        )
        realized_geometries.append(realized)
        current = realized

    backend = QMScanBackend(
        name="xtb",
        route="--gfn 2 --acc 1.0",
        executable=shutil.which("xtb"),
        timeout=300.0,
    )
    results = run_qm_scan_points(
        reference,
        tuple(scan_points),
        backend,
        run_dir=model_root / "vertical",
    )
    for record, result in zip(records, results, strict=True):
        record["vertical_status"] = result.status
        record["vertical_energy_hartree"] = result.energy_hartree
        record["vertical_gradient_norm"] = (
            None
            if result.gradient_hartree_per_bohr is None
            else float(np.linalg.norm(result.gradient_hartree_per_bohr))
        )

    ring_atoms = list(orbit.atoms)
    aligned_closure = kabsch_align(
        realized_geometries[-1][ring_atoms],
        realized_geometries[0][ring_atoms],
    )
    closure_rms = float(
        np.sqrt(np.mean((aligned_closure - realized_geometries[0][ring_atoms]) ** 2))
    )
    return {
        "model": model,
        "reference": str(reference.relative_to(run_root)),
        "ring_indices_zero_based": list(ring_indices),
        "ring_labels": [definition.gics[index].name for index in ring_indices],
        "metric": metric.tolist(),
        "automorphisms": {
            "source": "ORACLE_MATRIX_XYZ_TOPOLOGY_AUTOMORPHISMS_V1",
            "kind": orbit.kind,
            "index": orbit.index,
            "atoms_one_based": [atom + 1 for atom in orbit.atoms],
            "count": len(orbit.permutations),
            "permutations_one_based": [
                [value + 1 for value in permutation] for permutation in orbit.permutations
            ],
        },
        "closure_ring_cartesian_rms_angstrom": closure_rms,
        "images": records,
    }


def _write_profile(payload: dict[str, object], run_root: Path) -> None:
    with (run_root / "profile.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "model",
                "index",
                "phase_degrees",
                "vertical_energy_hartree",
                "relative_vertical_energy_kcal_mol",
                "vertical_gradient_norm",
                "ring_residual_norm",
                "ring_b_condition",
            ),
        )
        writer.writeheader()
        for model in payload["models"]:
            energies = [
                float(record["vertical_energy_hartree"])
                for record in model["images"]
                if record["vertical_energy_hartree"] is not None
            ]
            minimum = min(energies)
            for record in model["images"]:
                energy = record["vertical_energy_hartree"]
                writer.writerow(
                    {
                        "model": model["model"],
                        "index": record["index"],
                        "phase_degrees": record["phase_degrees"],
                        "vertical_energy_hartree": energy,
                        "relative_vertical_energy_kcal_mol": (
                            None if energy is None else (float(energy) - minimum) * 627.509474
                        ),
                        "vertical_gradient_norm": record["vertical_gradient_norm"],
                        "ring_residual_norm": record["ring_residual_norm"],
                        "ring_b_condition": record["ring_b_condition"],
                    }
                )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "gfn2xtb")
    parser.add_argument("--images", type=int, default=9)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "matrix.smith.five_ring_pseudorotation.v1",
        "molecule": "oxolane (tetrahydrofuran)",
        "method": "GFN2-xTB vertical screening on metric-circular SONIC targets",
        "image_count_including_closure": args.images,
        "models": [],
    }
    for model in MODELS:
        payload["models"].append(_prepare_model(model, run_root, args.images))
        (run_root / "summary.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_profile(payload, run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
