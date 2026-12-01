#!/usr/bin/env python3
"""Cyclohexane chair-inversion validation in frozen SONIC ring charts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from matrix_chem import (
    TopologyAutomorphismOrbit,
    kabsch_align,
    preprocess_to_enriched_xyz,
    read_geometry,
    read_topology_automorphism_orbits,
    replace_xyzin_geometry,
    select_topology_automorphism_orbit,
    write_validation_section,
)
from matrix_link import (
    OptimizerSettings,
    QMScanBackend,
    ScanPoint,
    coordinate_model_from_xyzin,
    hybrid_internal_coordinate_step,
    optimize_geometry,
    run_qm_scan_points,
)
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step
from matrix_smith import (
    SonicRingPathLandmark,
    build_gic_b_matrix,
    build_sonic_ring_path,
    evaluate_gic_values,
    read_gic_definition_from_xyzin,
    select_minimum_cost_path_variants,
    shortest_periodic_delta,
    write_gicforge_build_sections,
)


ROOT = Path(__file__).resolve().parent
LANDMARK_ROOT = ROOT / "landmarks"
MODELS = ("triangular_flap", "charm")
SOURCE_LANDMARKS = (
    ("chair_a", "chair_d3d.xyz", 0),
    ("half_chair_a", "half_chair_c2.xyz", 1),
    ("twist_boat_a", "twist_boat_d2.xyz", 0),
    ("boat", "boat_c2v.xyz", 1),
)


def _reflect_in_ring_plane(coordinates: np.ndarray) -> np.ndarray:
    """Reflect a complete structure in the least-squares plane of C1--C6."""

    coords = np.asarray(coordinates, dtype=float)
    center = np.mean(coords[:6], axis=0)
    _u, _s, vh = np.linalg.svd(coords[:6] - center)
    normal = vh[-1]
    return coords - 2.0 * np.outer((coords - center) @ normal, normal)


def _apply_ring_automorphism(
    coordinates: np.ndarray,
    orbit: TopologyAutomorphismOrbit,
    permutation: tuple[int, ...],
) -> np.ndarray:
    """Apply an ORACLE source-to-image map to the corresponding atom labels."""

    coords = np.asarray(coordinates, dtype=float).copy()
    source = coords[list(orbit.atoms)].copy()
    for source_local, image_local in enumerate(permutation):
        coords[orbit.atoms[image_local]] = source[source_local]
    return coords


def _ring_shape_distance(
    left: np.ndarray,
    right: np.ndarray,
    orbit: TopologyAutomorphismOrbit,
) -> float:
    atoms = list(orbit.atoms)
    aligned = kabsch_align(np.asarray(right, dtype=float)[atoms], np.asarray(left, dtype=float)[atoms])
    difference = aligned - np.asarray(left, dtype=float)[atoms]
    return float(np.mean(difference * difference))


def _landmark_geometries(orbit: TopologyAutomorphismOrbit) -> tuple[
    tuple[tuple[str, np.ndarray, int], ...], dict[str, object]
]:
    source = []
    for label, filename, order in SOURCE_LANDMARKS:
        geometry = read_geometry(LANDMARK_ROOT / filename)
        source.append((label, np.asarray(geometry.coordinates_angstrom, dtype=float), order))
    chair, half_chair, twist_boat, boat = source
    automorphisms = orbit.permutations
    reflected_twist = _reflect_in_ring_plane(twist_boat[1])
    reflected_half = _reflect_in_ring_plane(half_chair[1])
    reflected_chair = _reflect_in_ring_plane(chair[1])
    geometry_groups = (
        (chair[1],),
        (half_chair[1],),
        (twist_boat[1],),
        (boat[1],),
        tuple(
            _apply_ring_automorphism(reflected_twist, orbit, permutation)
            for permutation in automorphisms
        ),
        tuple(
            _apply_ring_automorphism(reflected_half, orbit, permutation)
            for permutation in automorphisms
        ),
        # The endpoint and its atom mapping define the requested inversion
        # sector. Only intermediate symmetry orbits are optimized.
        (reflected_chair,),
    )
    selection = select_minimum_cost_path_variants(
        geometry_groups,
        lambda left, right: _ring_shape_distance(left, right, orbit),
    )
    labels_and_orders = (
        ("chair_a", 0),
        ("half_chair_a", 1),
        ("twist_boat_a", 0),
        ("boat", 1),
        ("twist_boat_b", 0),
        ("half_chair_b", 1),
        ("chair_b", 0),
    )
    selected = tuple(
        (label, geometry_groups[index][variant_index], order)
        for index, ((label, order), variant_index) in enumerate(
            zip(labels_and_orders, selection.variant_indices, strict=True)
        )
    )
    metadata = {
        "method": "GLOBAL_DYNAMIC_PROGRAMMING_OVER_TOPOLOGY_AUTOMORPHISM_ORBITS",
        "automorphism_source": "ORACLE_MATRIX_XYZ_TOPOLOGY_AUTOMORPHISMS_V1",
        "automorphism_count": len(automorphisms),
        "distance": "KABSCH_ALIGNED_RING_CARTESIAN_RMS_SQUARED",
        "variant_indices": list(selection.variant_indices),
        "total_cost_angstrom2": selection.total_cost,
        "intermediate_automorphisms": {
            "twist_boat_b": list(automorphisms[selection.variant_indices[4]]),
            "half_chair_b": list(automorphisms[selection.variant_indices[5]]),
        },
        "endpoint_policy": "FIXED_USER_SUPPLIED_ATOM_MAPPING",
    }
    return selected, metadata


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


def _prepare_model(model: str, run_root: Path, images_per_segment: int) -> dict[str, object]:
    model_root = run_root / model
    model_root.mkdir(parents=True, exist_ok=True)
    reference = model_root / "reference.xyzin"
    preprocess_to_enriched_xyz(LANDMARK_ROOT / "chair_d3d.xyz", reference)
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
    if len(ring_indices) != 3:
        raise RuntimeError(f"{model} produced {len(ring_indices)} ring coordinates, expected 3")
    ring_labels = tuple(definition.gics[index].name for index in ring_indices)
    nonring_labels = tuple(
        coordinate.name or coordinate.identifier
        for index, coordinate in enumerate(definition.gics)
        if index not in ring_indices
    )
    geometry = read_geometry(LANDMARK_ROOT / "chair_d3d.xyz")
    atoms = tuple(geometry.atoms)

    landmark_geometries, branch_selection = _landmark_geometries(orbit)
    landmarks = tuple(
        SonicRingPathLandmark(
            label,
            tuple(
                float(value)
                for value in evaluate_gic_values(
                    definition, coordinates_angstrom=coordinates
                )[list(ring_indices)]
            ),
            stationary_order=order,
        )
        for label, coordinates, order in landmark_geometries
    )
    images = build_sonic_ring_path(
        landmarks,
        images_per_segment=images_per_segment,
        periodic_indices=tuple(range(3)) if model == "triangular_flap" else (),
    )

    current_coordinates = np.asarray(geometry.coordinates_angstrom, dtype=float)
    records: list[dict[str, object]] = []
    scan_points: list[ScanPoint] = []
    for image in images:
        current_values, _current_b = _evaluate(definition, current_coordinates)
        target_values = current_values.copy()
        target_values[list(ring_indices)] = np.asarray(image.values, dtype=float)
        backtransform = hybrid_internal_coordinate_step(
            definition,
            current_coordinates,
            target_values,
            lambda trial: _evaluate(definition, trial),
            tolerance=1.0e-9,
            max_continuation_increment=0.10,
            max_substeps=64,
        )
        if not backtransform.converged:
            fallback = nonlinear_internal_coordinate_step(
                backtransform.coordinates_angstrom,
                target_values,
                lambda trial: _evaluate(definition, trial),
                tolerance=1.0e-9,
                max_iterations=100,
            )
            realized = np.asarray(fallback.coordinates_angstrom, dtype=float)
            backtransform_converged = bool(fallback.converged)
            fallback_iterations = int(fallback.iterations)
        else:
            realized = np.asarray(backtransform.coordinates_angstrom, dtype=float)
            backtransform_converged = True
            fallback_iterations = 0
        values, b_matrix = _evaluate(definition, realized)
        ring_b = b_matrix[list(ring_indices), :]
        singular_values = np.linalg.svd(ring_b, compute_uv=False)
        ring_residual = values[list(ring_indices)] - np.asarray(image.values, dtype=float)
        xyz_path = model_root / "images" / f"image_{image.index:03d}.xyz"
        _write_xyz(
            xyz_path,
            atoms,
            realized,
            f"{model} arc={image.arc_fraction:.10f} landmark={image.landmark_label or 'NONE'}",
        )
        records.append(
            {
                "index": image.index,
                "segment": image.segment,
                "segment_fraction": image.fraction,
                "arc_fraction": image.arc_fraction,
                "left_label": image.left_label,
                "right_label": image.right_label,
                "landmark_label": image.landmark_label,
                "target_ring_values": list(image.values),
                "realized_ring_values": [float(value) for value in values[list(ring_indices)]],
                "ring_residual_norm": float(np.linalg.norm(ring_residual)),
                "backtransform_converged": backtransform_converged,
                "backtransform_substeps": int(backtransform.substeps),
                "backtransform_corrector_iterations": int(backtransform.corrector_iterations),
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
        current_coordinates = realized

    backend = QMScanBackend(
        name="xtb",
        route="--gfn 2 --acc 1.0",
        executable=shutil.which("xtb"),
        timeout=300.0,
    )
    vertical = run_qm_scan_points(
        reference,
        tuple(scan_points),
        backend,
        run_dir=model_root / "vertical",
    )
    for record, result in zip(records, vertical, strict=True):
        record["vertical_status"] = result.status
        record["vertical_energy_hartree"] = result.energy_hartree
        record["vertical_gradient_norm"] = (
            None
            if result.gradient_hartree_per_bohr is None
            else float(np.linalg.norm(result.gradient_hartree_per_bohr))
        )

    return {
        "model": model,
        "reference": str(reference.relative_to(run_root)),
        "ring_indices_zero_based": list(ring_indices),
        "ring_labels": list(ring_labels),
        "nonring_labels": list(nonring_labels),
        "landmarks": [
            {
                "label": landmark.label,
                "stationary_order": landmark.stationary_order,
                "ring_values": list(landmark.values),
            }
            for landmark in landmarks
        ],
        "branch_selection": branch_selection,
        "images": records,
    }


def _relax_model(model_payload: dict[str, object], run_root: Path, max_steps: int) -> None:
    model = str(model_payload["model"])
    model_root = run_root / model
    reference = run_root / str(model_payload["reference"])
    nonring_labels = tuple(str(value) for value in model_payload["nonring_labels"])
    settings = OptimizerSettings(
        max_steps=max_steps,
        trust_radius=0.15,
        max_trust_radius=0.25,
        gradient_tolerance=8.0e-4,
        step_tolerance=2.5e-3,
        energy_tolerance=2.0e-6,
        freeze_inactive_sonic=True,
        initial_hessian_model="auto",
        backtransform_continuation_step=0.10,
        backtransform_max_substeps=64,
    )
    backend = QMScanBackend(
        name="xtb",
        route="--gfn 2 --acc 1.0",
        executable=shutil.which("xtb"),
        timeout=300.0,
    )
    atoms = tuple(read_geometry(LANDMARK_ROOT / "chair_d3d.xyz").atoms)
    for record in model_payload["images"]:
        index = int(record["index"])
        image_xyzin = model_root / "relaxed" / f"image_{index:03d}.xyzin"
        image_xyzin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference, image_xyzin)
        image_xyz = run_root / model / str(record["xyz"]).split("/", 1)[-1]
        coordinates = read_geometry(image_xyz).coordinates_angstrom
        replace_xyzin_geometry(
            image_xyzin,
            atoms,
            coordinates,
            comment=f"{model} constrained ring path image {index}",
        )
        coordinate_model = coordinate_model_from_xyzin(
            image_xyzin,
            kind="sonic",
            coordinates=nonring_labels,
        )
        try:
            result = optimize_geometry(
                image_xyzin,
                run_dir=model_root / "relaxed" / f"image_{index:03d}_run",
                coordinate_model=coordinate_model,
                backend=backend,
                settings=settings,
                timeout=300.0,
                initial_hessian=0.5 * np.eye(len(coordinate_model.labels), dtype=float),
                initial_hessian_source="uniform-local-SONIC-screening-seed",
            )
        except Exception as exc:  # benchmark records failures rather than hiding them
            record["relaxed_status"] = "failed"
            record["relaxed_message"] = str(exc)
            continue
        record["relaxed_status"] = result.status
        record["relaxed_converged"] = bool(result.converged)
        record["relaxed_energy_hartree"] = float(result.final_energy_hartree)
        record["relaxed_iterations"] = len(result.iterations)
        record["relaxed_qm_evaluations"] = int(result.qm_evaluations)
        record["relaxed_gradient_norm"] = float(np.linalg.norm(result.final_gradient))
        final_xyz = model_root / "relaxed" / f"image_{index:03d}_final.xyz"
        _write_xyz(final_xyz, atoms, result.final_coordinates_angstrom, result.status)
        record["relaxed_xyz"] = str(final_xyz.relative_to(run_root))


def _audit_relaxed_model(model_payload: dict[str, object], run_root: Path) -> None:
    """Measure frozen-ring drift and conditioning on saved final structures."""

    model = str(model_payload["model"])
    definition = read_gic_definition_from_xyzin(run_root / str(model_payload["reference"]))
    ring_indices = tuple(int(value) for value in model_payload["ring_indices_zero_based"])
    for record in model_payload["images"]:
        relaxed_xyz = record.get("relaxed_xyz")
        if not relaxed_xyz:
            continue
        coordinates = read_geometry(run_root / str(relaxed_xyz)).coordinates_angstrom
        values, b_matrix = _evaluate(definition, coordinates)
        target = np.asarray(record["target_ring_values"], dtype=float)
        realized = values[list(ring_indices)]
        residual = realized - target
        if model == "triangular_flap":
            residual = np.asarray(
                [
                    -shortest_periodic_delta(target_value, realized_value)
                    for target_value, realized_value in zip(target, realized, strict=True)
                ],
                dtype=float,
            )
        singular_values = np.linalg.svd(b_matrix[list(ring_indices), :], compute_uv=False)
        record["relaxed_ring_values"] = [float(value) for value in realized]
        record["relaxed_ring_residual_norm"] = float(np.linalg.norm(residual))
        record["relaxed_ring_b_singular_values"] = [
            float(value) for value in singular_values
        ]
        record["relaxed_ring_b_condition"] = float(singular_values[0] / singular_values[-1])


def _write_profile_csv(payload: dict[str, object], run_root: Path) -> Path:
    path = run_root / "profile.csv"
    fieldnames = (
        "model",
        "index",
        "arc_fraction",
        "landmark",
        "vertical_energy_hartree",
        "relaxed_energy_hartree",
        "relative_relaxed_energy_kcal_mol",
        "relaxed_status",
        "relaxed_iterations",
        "relaxed_qm_evaluations",
        "target_residual_norm",
        "relaxed_ring_drift_norm",
        "relaxed_ring_b_condition",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_payload in payload["models"]:
            images = model_payload["images"]
            energies = [
                float(record["relaxed_energy_hartree"])
                for record in images
                if record.get("relaxed_energy_hartree") is not None
            ]
            minimum = min(energies) if energies else None
            for record in images:
                relaxed_energy = record.get("relaxed_energy_hartree")
                relative = (
                    None
                    if minimum is None or relaxed_energy is None
                    else (float(relaxed_energy) - minimum) * 627.509474
                )
                writer.writerow(
                    {
                        "model": model_payload["model"],
                        "index": record["index"],
                        "arc_fraction": record["arc_fraction"],
                        "landmark": record.get("landmark_label") or "",
                        "vertical_energy_hartree": record.get("vertical_energy_hartree"),
                        "relaxed_energy_hartree": relaxed_energy,
                        "relative_relaxed_energy_kcal_mol": relative,
                        "relaxed_status": record.get("relaxed_status"),
                        "relaxed_iterations": record.get("relaxed_iterations"),
                        "relaxed_qm_evaluations": record.get("relaxed_qm_evaluations"),
                        "target_residual_norm": record.get("ring_residual_norm"),
                        "relaxed_ring_drift_norm": record.get(
                            "relaxed_ring_residual_norm"
                        ),
                        "relaxed_ring_b_condition": record.get(
                            "relaxed_ring_b_condition"
                        ),
                    }
                )
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "gfn2xtb")
    parser.add_argument("--images-per-segment", type=int, default=5)
    parser.add_argument("--relax", action="store_true")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--audit-existing", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    if args.audit_existing:
        summary_path = run_root / "summary.json"
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        for model_payload in payload["models"]:
            _audit_relaxed_model(model_payload, run_root)
        summary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_profile_csv(payload, run_root)
        return 0

    payload = {
        "schema": "matrix.smith.cyclohexane_sonic_path.v1",
        "source": "Marenich et al., JCTC 2025, Figure 9 and SI",
        "images_per_segment": args.images_per_segment,
        "models": [],
    }
    for model in MODELS:
        model_payload = _prepare_model(model, run_root, args.images_per_segment)
        if args.relax:
            _relax_model(model_payload, run_root, args.max_steps)
            _audit_relaxed_model(model_payload, run_root)
        payload["models"].append(model_payload)
        (run_root / "summary.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_profile_csv(payload, run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
