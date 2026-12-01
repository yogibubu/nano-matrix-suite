#!/usr/bin/env python3
"""Certify projected-charge Beyond-PMM response on fixed saccharin/DMSO MD.

The trajectory must come from the immutable KEYMAKER fixed-solute ellipsoid
protocol.  The script deliberately rejects trajectories in which the first 17
solute atoms translate or rotate.  Full MATRIX-GFN2/sTDA calculations provide
the reference *fluctuations*; the retained-root projected Hamiltonian provides
the inexpensive approximation certified by adaptive electronic clustering.
Absolute excitation energies remain anchored to independent accurate
calculations on the accepted representatives.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from matrix_core import load_keymaker_protocol_library, resolve_keymaker_protocol
from matrix_gfn2 import (
    ElectronicClusteringPolicy,
    adaptive_projected_clustering,
    assign_projected_controls,
    initial_projected_geometric_partition as _initial_geometric_labels,
    GFN2Calculator,
    build_projected_charge_tda_reference,
    evaluate_projected_charge_tda,
    grimme_xtb_stda,
)


BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988
SOLUTE_ATOMS = 17
DMSO_SITES = 4
DMSO_CHARGES = np.asarray((0.139, -0.459, 0.160, 0.160), dtype=float)


def _geometry_features(frames_bohr: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames_bohr, dtype=float) * BOHR_TO_ANGSTROM
    solute = frames[:, :SOLUTE_ATOMS]
    solvent = frames[:, SOLUTE_ATOMS:].reshape(len(frames), -1, DMSO_SITES, 3)
    solute_center = np.mean(solute, axis=1)
    solvent_center = np.mean(solvent, axis=2)
    radii = np.linalg.norm(solvent_center - solute_center[:, None], axis=2)
    site_distance = np.linalg.norm(
        solvent[:, :, :, None] - solute[:, None, None], axis=-1
    ).min(axis=(2, 3))
    features = np.hstack(
        (
            np.sort(radii, axis=1),
            np.sort(site_distance, axis=1),
            (site_distance < 3.5).sum(axis=1)[:, None],
            (site_distance < 4.5).sum(axis=1)[:, None],
        )
    )
    deviation = np.std(features, axis=0)
    return (features - np.mean(features, axis=0)) / np.where(
        deviation > 1.0e-12, deviation, 1.0
    )


def _full_frame(payload: tuple[int, np.ndarray, tuple[str, ...], np.ndarray]) -> tuple:
    index, frame_bohr, elements, charges = payload
    started = perf_counter()
    point_coordinates = frame_bohr[SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
    solute_coordinates = frame_bohr[:SOLUTE_ATOMS] * BOHR_TO_ANGSTROM
    calculator = GFN2Calculator(
        elements,
        temperature_kelvin=0.0,
        maximum_scf_iterations=800,
        point_charges_electron=charges,
        point_charge_coordinates_angstrom=point_coordinates,
        density_solver="diagonalization",
    )
    try:
        calculation = calculator.evaluate(
            solute_coordinates, compute_bond_orders=False, retain_orbitals=True
        )
    except RuntimeError as cold_error:
        # Difficult electrostatic frames are annealed on the *same* resident
        # calculator.  The 5000 K solution is only a density seed; the second
        # call returns to 0 K and is independently converged before TDA.
        calculator = GFN2Calculator(
            elements,
            temperature_kelvin=5000.0,
            maximum_scf_iterations=800,
            point_charges_electron=charges,
            point_charge_coordinates_angstrom=point_coordinates,
            density_solver="diagonalization",
        )
        try:
            calculator.evaluate(
                solute_coordinates, compute_bond_orders=False, retain_orbitals=True
            )
            calculator.temperature_kelvin = 0.0
            calculation = calculator.evaluate(
                solute_coordinates, compute_bond_orders=False, retain_orbitals=True
            )
        except RuntimeError as annealed_error:
            raise RuntimeError(
                f"frame {index} failed cold and hot-to-cold SCF: "
                f"cold={cold_error}; annealed={annealed_error}"
            ) from annealed_error
    if not calculation.converged or calculation.orbital_state is None:
        raise RuntimeError(f"MATRIX-GFN2 did not converge for frame {index}")
    excited = grimme_xtb_stda(
        calculation.orbital_state,
        roots=6,
        spectral_range_ev=7.0,
    )
    if not excited.converged:
        raise RuntimeError(f"resident sTDA did not converge for frame {index}")
    energies = np.asarray(excited.excitation_energies_hartree, dtype=float)
    # Energy spacings supplement the roots and make near-degeneracy changes
    # visible to the electronic splitter without relying on root order alone.
    descriptor = np.concatenate((energies, np.diff(energies)))
    return (
        int(index),
        energies,
        descriptor,
        float(perf_counter() - started),
        int(calculation.iterations),
    )

def _projected_values(
    frames: np.ndarray,
    elements: tuple[str, ...],
    charges: np.ndarray,
    labels: np.ndarray,
    medoids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, dict[int, object]]:
    energies = np.empty((len(frames), 6), dtype=float)
    overlaps = np.empty(len(frames), dtype=float)
    references: dict[int, object] = {}
    started = perf_counter()
    for cluster, medoid in enumerate(medoids):
        _index, _energy, _descriptor, _seconds, _iterations = _full_frame(
            (int(medoid), frames[medoid], elements, charges)
        )
        calculator = GFN2Calculator(
            elements,
            temperature_kelvin=0.0,
            point_charges_electron=charges,
            point_charge_coordinates_angstrom=(
                frames[medoid, SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
            ),
            density_solver="diagonalization",
        )
        ground = calculator.evaluate(
            frames[medoid, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
        excited = grimme_xtb_stda(
            ground.orbital_state, roots=6, spectral_range_ev=7.0
        )
        reference = build_projected_charge_tda_reference(
            ground.orbital_state,
            excited,
            charges,
            frames[medoid, SOLUTE_ATOMS:],
        )
        references[int(cluster)] = reference
        for frame in np.flatnonzero(labels == cluster):
            result = evaluate_projected_charge_tda(
                reference, frames[frame, SOLUTE_ATOMS:]
            )
            energies[frame] = result.excitation_energies_hartree
            overlaps[frame] = float(
                np.min(np.max(np.abs(result.eigenvectors), axis=0))
            )
    return energies, overlaps, float(perf_counter() - started), references


def _project_cluster(
    members: np.ndarray,
    representative: int,
    frames: np.ndarray,
    elements: tuple[str, ...],
    charges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build a new retained-root operator at ``representative`` and apply it."""

    started = perf_counter()
    calculator = GFN2Calculator(
        elements,
        temperature_kelvin=0.0,
        point_charges_electron=charges,
        point_charge_coordinates_angstrom=(
            frames[representative, SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
        ),
        density_solver="diagonalization",
    )
    try:
        ground = calculator.evaluate(
            frames[representative, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
    except RuntimeError:
        calculator = GFN2Calculator(
            elements,
            temperature_kelvin=5000.0,
            point_charges_electron=charges,
            point_charge_coordinates_angstrom=(
                frames[representative, SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
            ),
            density_solver="diagonalization",
        )
        calculator.evaluate(
            frames[representative, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
        calculator.temperature_kelvin = 0.0
        ground = calculator.evaluate(
            frames[representative, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
    excited = grimme_xtb_stda(
        ground.orbital_state, roots=6, spectral_range_ev=7.0
    )
    reference = build_projected_charge_tda_reference(
        ground.orbital_state,
        excited,
        charges,
        frames[representative, SOLUTE_ATOMS:],
    )
    energies = np.empty((len(members), 6), dtype=float)
    overlaps = np.empty(len(members), dtype=float)
    evaluation_started = perf_counter()
    for local, frame in enumerate(members):
        result = evaluate_projected_charge_tda(
            reference, frames[frame, SOLUTE_ATOMS:]
        )
        energies[local] = result.excitation_energies_hartree
        overlaps[local] = float(
            np.min(np.max(np.abs(result.eigenvectors), axis=0))
        )
    evaluation_seconds = float(perf_counter() - evaluation_started)
    return energies, overlaps, float(perf_counter() - started), evaluation_seconds





def _adaptive_projected_clustering(
    initial_labels, active_indices, features, descriptors, reference_values,
    frames, elements, charges, policy,
):
    """Bind the saccharin projector to the owner clustering implementation."""
    return adaptive_projected_clustering(
        initial_labels, active_indices, features, descriptors, reference_values,
        project_cluster=lambda members, representative: _project_cluster(
            members, representative, frames, elements, charges
        ),
        policy=policy,
    )


def _assign_and_project_controls(
    controls, labels, records, geometric_labels, descriptors,
    frames, elements, charges,
):
    """Bind molecular data to the owner held-out-control assignment."""
    return assign_projected_controls(
        controls, labels, records, geometric_labels, descriptors,
        project_cluster=lambda members, representative: _project_cluster(
            members, representative, frames, elements, charges
        ),
        root_count=6,
    )


def _gradient_controls(
    controls: np.ndarray,
    error: np.ndarray,
    labels: np.ndarray,
    records: list[dict[str, object]],
    frames: np.ndarray,
    elements: tuple[str, ...],
    charges: np.ndarray,
) -> dict[str, object]:
    """Compare projected charge gradients with full finite differences."""

    score = np.max(np.abs(error[controls]), axis=1)
    order = np.argsort(score, kind="stable")
    positions = np.unique(
        np.round(np.linspace(0, len(order) - 1, min(4, len(order)))).astype(int)
    )
    selected = controls[order[positions]]
    step = 1.0e-4
    rows: list[dict[str, object]] = []
    all_error: list[np.ndarray] = []
    representatives = np.asarray(
        [int(record["representative"]) for record in records], dtype=np.int64
    )
    for frame in selected:
        cluster = int(labels[frame])
        representative = int(representatives[cluster])
        calculator = GFN2Calculator(
            elements,
            temperature_kelvin=0.0,
            point_charges_electron=charges,
            point_charge_coordinates_angstrom=(
                frames[representative, SOLUTE_ATOMS:] * BOHR_TO_ANGSTROM
            ),
            density_solver="diagonalization",
        )
        ground = calculator.evaluate(
            frames[representative, :SOLUTE_ATOMS] * BOHR_TO_ANGSTROM,
            compute_bond_orders=False,
            retain_orbitals=True,
        )
        excited = grimme_xtb_stda(
            ground.orbital_state, roots=6, spectral_range_ev=7.0
        )
        reference = build_projected_charge_tda_reference(
            ground.orbital_state,
            excited,
            charges,
            frames[representative, SOLUTE_ATOMS:],
        )
        projected_result = evaluate_projected_charge_tda(
            reference, frames[frame, SOLUTE_ATOMS:]
        )
        point_coordinates = frames[frame, SOLUTE_ATOMS:]
        solute_coordinates = frames[frame, :SOLUTE_ATOMS]
        nearest_distance = np.min(
            np.linalg.norm(
                point_coordinates[:, None] - solute_coordinates[None], axis=2
            ),
            axis=1,
        )
        site_order = np.argsort(nearest_distance, kind="stable")
        selected_sites = (int(site_order[0]), int(site_order[len(site_order) // 4]))
        component_error: list[np.ndarray] = []
        for site in selected_sites:
            for axis in range(3):
                plus = frames[frame].copy()
                minus = frames[frame].copy()
                plus[SOLUTE_ATOMS + site, axis] += step
                minus[SOLUTE_ATOMS + site, axis] -= step
                plus_energy = _full_frame((int(frame), plus, elements, charges))[1]
                minus_energy = _full_frame((int(frame), minus, elements, charges))[1]
                finite_difference = (plus_energy - minus_energy) / (2.0 * step)
                analytic = projected_result.point_charge_gradients_hartree_per_bohr[
                    :, site, axis
                ]
                component_error.append(analytic - finite_difference)
        local_error = np.asarray(component_error)
        all_error.append(local_error)
        rows.append(
            {
                "frame": int(frame),
                "cluster": cluster,
                "representative": representative,
                "point_sites": list(selected_sites),
                "components": int(local_error.size),
                "rms_error_ev_per_bohr": float(
                    np.sqrt(np.mean(local_error * local_error)) * HARTREE_TO_EV
                ),
                "maximum_error_ev_per_bohr": float(
                    np.max(np.abs(local_error)) * HARTREE_TO_EV
                ),
            }
        )
    combined = np.concatenate([value.ravel() for value in all_error])
    return {
        "frames": [int(value) for value in selected],
        "finite_difference_step_bohr": step,
        "roots": 6,
        "point_sites_per_frame": 2,
        "cartesian_components_per_site": 3,
        "rms_error_ev_per_bohr": float(
            np.sqrt(np.mean(combined * combined)) * HARTREE_TO_EV
        ),
        "maximum_error_ev_per_bohr": float(
            np.max(np.abs(combined)) * HARTREE_TO_EV
        ),
        "details": rows,
    }


def _control_indices(
    labels: np.ndarray, representatives: np.ndarray, descriptors: np.ndarray
) -> np.ndarray:
    controls: list[int] = []
    for cluster, representative in enumerate(representatives):
        members = np.flatnonzero(labels == cluster)
        eligible = members[members != representative]
        if not len(eligible):
            continue
        distance = np.linalg.norm(
            descriptors[eligible] - descriptors[representative], axis=1
        )
        order = np.argsort(distance, kind="stable")
        controls.extend((int(eligible[order[len(order) // 2]]), int(eligible[order[-1]])))
    return np.asarray(sorted(set(controls)), dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    run = args.run_directory.expanduser().resolve()
    trajectory_path = run / "mifune-trajectory.npz"
    initial_path = run / "mifune-initial-state.npz"
    request_path = run / "simulation-request.json"
    with np.load(trajectory_path, allow_pickle=False) as archive:
        frames = np.asarray(archive["frames_bohr"], dtype=float)
        sample_steps = np.asarray(archive["sample_steps"], dtype=np.int64)
        boundary_signature = str(archive["boundary_signature"].item())
    with np.load(initial_path, allow_pickle=False) as archive:
        initial = np.asarray(archive["coordinates_bohr"], dtype=float)
        elements = tuple(str(value) for value in archive["elements"][:SOLUTE_ATOMS])
        mobile = np.asarray(archive["mobile_atoms"], dtype=bool)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    packing = dict(dict(request["boundary"])["packing"])
    maximum_solute_displacement = float(
        np.max(np.abs(frames[:, :SOLUTE_ATOMS] - initial[:SOLUTE_ATOMS]))
    )
    if (
        np.any(mobile[:SOLUTE_ATOMS])
        or maximum_solute_displacement > 1.0e-12
        or packing.get("solute_pose_policy")
        != "FIXED_INITIAL_CENTER_AND_PRINCIPAL_AXES"
        or packing.get("schema") != "matrix.keymaker.solvated_ellipsoid.v1"
    ):
        raise ValueError("trajectory is not immutable fixed-solute KEYMAKER MD")
    if frames.shape[1] <= SOLUTE_ATOMS or (
        frames.shape[1] - SOLUTE_ATOMS
    ) % DMSO_SITES:
        raise ValueError("trajectory does not contain whole four-site DMSO molecules")
    solvent_count = (frames.shape[1] - SOLUTE_ATOMS) // DMSO_SITES
    charges = np.tile(DMSO_CHARGES, solvent_count)
    if abs(float(np.sum(charges))) > 1.0e-12:
        raise ValueError("DMSO embedding charge is not neutral")

    protocol = resolve_keymaker_protocol("beyond_pmm")
    library = load_keymaker_protocol_library()
    features = _geometry_features(frames)
    geometric_labels, geometric_medoids = _initial_geometric_labels(features)

    cache = args.cache or args.output.with_suffix(".full-cache.npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as archive:
            full_energies = np.asarray(archive["energies_hartree"], dtype=float)
            descriptors = np.asarray(archive["descriptors"], dtype=float)
            full_seconds = np.asarray(archive["seconds"], dtype=float)
            iterations = np.asarray(archive["iterations"], dtype=np.int64)
        if len(full_energies) != len(frames):
            raise ValueError("full-calculation cache and trajectory differ")
    else:
        payloads = (
            (index, frames[index], elements, charges) for index in range(len(frames))
        )
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
            records = list(executor.map(_full_frame, payloads, chunksize=8))
        records.sort(key=lambda item: item[0])
        full_energies = np.asarray([item[1] for item in records])
        descriptors = np.asarray([item[2] for item in records])
        full_seconds = np.asarray([item[3] for item in records])
        iterations = np.asarray([item[4] for item in records], dtype=np.int64)
        np.savez_compressed(
            cache,
            energies_hartree=full_energies,
            descriptors=descriptors,
            seconds=full_seconds,
            iterations=iterations,
        )

    policy = ElectronicClusteringPolicy(
        initial_cluster_count=2,
        maximum_residual_hartree=0.150 / HARTREE_TO_EV,
        maximum_rms_residual_hartree=0.040 / HARTREE_TO_EV,
        minimum_cluster_size=1,
        maximum_split_depth=12,
    )
    controls = np.arange(0, len(frames), 10, dtype=np.int64)
    training = np.setdiff1d(
        np.arange(len(frames), dtype=np.int64), controls, assume_unique=True
    )
    (
        final_labels,
        final_records,
        projected,
        overlap_margin,
        split_count,
        projected_seconds,
        production_projected_seconds,
        production_reference_seconds,
    ) = _adaptive_projected_clustering(
        geometric_labels,
        training,
        features,
        descriptors,
        full_energies,
        frames,
        elements,
        charges,
        policy,
    )
    final_representatives = np.asarray(
        [int(record["representative"]) for record in final_records], dtype=np.int64
    )
    (
        control_assignment,
        control_projected,
        control_overlap,
        control_seconds,
        control_evaluation_seconds,
    ) = (
        _assign_and_project_controls(
            controls,
            final_labels,
            final_records,
            geometric_labels,
            descriptors,
            frames,
            elements,
            charges,
        )
    )
    projected[controls] = control_projected
    overlap_margin[controls] = control_overlap
    production_projected_seconds += control_evaluation_seconds
    production_reference_seconds += control_seconds - control_evaluation_seconds
    error = np.empty_like(full_energies)
    for cluster, representative in enumerate(final_representatives):
        members = final_labels == cluster
        error[members] = (
            full_energies[members] - full_energies[representative]
            - projected[members]
            + projected[representative]
        )
    certificate_rows = []
    for cluster, record in enumerate(final_records):
        training_members = np.asarray(record["members"], dtype=np.int64)
        members = np.flatnonzero(final_labels == cluster)
        cluster_controls = controls[control_assignment == cluster]
        certificate_rows.append(
            {
                "cluster": cluster,
                "representative_frame": int(record["representative"]),
                "population": int(len(members)),
                "population_fraction": float(len(members) / len(frames)),
                "training_population": int(len(training_members)),
                "control_population": int(len(cluster_controls)),
                "split_depth": int(record["depth"]),
                "qualified": bool(record["qualified"]),
                "maximum_residual_mev": float(
                    record["maximum"] * HARTREE_TO_EV * 1000.0
                ),
                "rms_residual_mev": float(
                    record["rms"] * HARTREE_TO_EV * 1000.0
                ),
                "minimum_state_overlap_margin": float(np.min(overlap_margin[members])),
                "control_maximum_residual_mev": (
                    None
                    if not len(cluster_controls)
                    else float(
                        np.max(np.abs(error[cluster_controls]))
                        * HARTREE_TO_EV
                        * 1000.0
                    )
                ),
            }
        )
    heldout_rms_mev = float(
        np.sqrt(np.mean(error[controls] ** 2)) * HARTREE_TO_EV * 1000.0
    )
    heldout_maximum_mev = float(
        np.max(np.abs(error[controls])) * HARTREE_TO_EV * 1000.0
    )
    fully_qualified = bool(
        all(bool(record["qualified"]) for record in final_records)
        and heldout_maximum_mev <= 150.0
        and heldout_rms_mev <= 40.0
    )
    gradient_validation = _gradient_controls(
        controls,
        error,
        final_labels,
        final_records,
        frames,
        elements,
        charges,
    )
    report = {
        "schema": "matrix.beyond_pmm.saccharin_dmso_certification.v1",
        "keymaker": {
            "protocol_id": protocol.protocol_id,
            "protocol_manifest_version": protocol.manifest_version,
            "library_sha256": library.sha256,
            "boundary_signature": boundary_signature,
            "packing_sha256": packing["sha256"],
        },
        "trajectory": {
            "frames": len(frames),
            "sample_steps": [int(sample_steps[0]), int(sample_steps[-1])],
            "solute_atoms": SOLUTE_ATOMS,
            "dmso_molecules": int(solvent_count),
            "point_charges": int(len(charges)),
            "maximum_solute_displacement_bohr": maximum_solute_displacement,
            "ellipsoid_semiaxes_bohr": request["boundary"]["semiaxes_bohr"],
        },
        "geometric_stage": {
            "cluster_populations": np.bincount(geometric_labels).tolist(),
            "medoid_frames": geometric_medoids.tolist(),
        },
        "electronic_stage": {
            "roots": 6,
            "absolute_energy_policy": (
                "cluster-specific accurate references; resident values used only as "
                "frame-minus-representative differences"
            ),
            "split_count": int(split_count),
            "final_cluster_count": len(final_records),
            "fully_qualified": fully_qualified,
            "maximum_allowed_residual_mev": 150.0,
            "maximum_allowed_rms_residual_mev": 40.0,
            "clusters": certificate_rows,
            "training_frames": int(len(training)),
            "control_frames": int(len(controls)),
            "control_selection": "every tenth chronological frame; excluded from all splits",
            "held_out_control_frames": controls.tolist(),
            "held_out_rms_residual_mev": heldout_rms_mev,
            "held_out_maximum_residual_mev": heldout_maximum_mev,
            "minimum_state_overlap_margin": float(np.min(overlap_margin)),
            "gradient_validation": gradient_validation,
        },
        "performance": {
            "workers": max(1, int(args.workers)),
            "full_sum_seconds": float(np.sum(full_seconds)),
            "full_mean_seconds_per_frame": float(np.mean(full_seconds)),
            "full_wall_seconds_estimate": float(np.sum(full_seconds) / max(1, int(args.workers))),
            "projected_wall_seconds": projected_seconds,
            "projected_reference_setup_seconds": production_reference_seconds,
            "projected_production_seconds": production_projected_seconds,
            "projected_mean_seconds_per_frame": (
                production_projected_seconds / len(frames)
            ),
            "per_frame_speedup": float(
                np.mean(full_seconds)
                / (production_projected_seconds / len(frames))
            ),
            "mean_scf_iterations": float(np.mean(iterations)),
            "maximum_scf_iterations": int(np.max(iterations)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output.with_suffix(".arrays.npz"),
        final_labels=final_labels,
        representative_indices=final_representatives,
        full_energies_hartree=full_energies,
        projected_energies_hartree=projected,
        residual_hartree=error,
        state_overlap_margin=overlap_margin,
        control_indices=controls,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["electronic_stage"]["fully_qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
