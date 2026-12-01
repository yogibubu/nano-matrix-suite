#!/usr/bin/env python3
"""Common MC/MD file and plot driver for MATRIX rigid-solvent trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_cypher import (  # noqa: E402
    FastClusteringConfig,
    RigidSolventAnalysisConfig,
    analyze_local_solvent_environments,
    analyze_rigid_solvent_trajectory,
    cluster_phase_space,
    cluster_solute_solvent_hydrogen_bonds_fast,
    hydrogen_bond_pairs,
    solute_solvent_distance_descriptors,
    solute_solvent_hydrogen_bond_fingerprints,
    solute_solvent_hydrogen_bond_membership,
    solute_solvent_radial_shell_membership,
)
from matrix_sentinel import (  # noqa: E402
    effective_sample_size,
    integrated_autocorrelation_time,
)


TARGET_DENSITY_ANGSTROM3 = 0.995 / 18.01528 * 6.02214076e23 / 1.0e24
CHARGES = np.asarray([-0.84844, 0.42422, 0.42422])


def _replica_statistics(values: np.ndarray) -> dict[str, object]:
    """Return a mean and between-replica uncertainty for scalar/vector values."""

    array = np.asarray(values, dtype=float)
    if array.ndim == 0 or array.shape[0] == 0 or np.any(~np.isfinite(array)):
        raise ValueError("replica statistics need finite values with a replica axis")
    mean = np.mean(array, axis=0)
    if len(array) > 1:
        sem = np.std(array, axis=0, ddof=1) / math.sqrt(len(array))
    else:
        sem = np.zeros_like(mean)
    lower = mean - 1.96 * sem
    upper = mean + 1.96 * sem

    def serial(value: np.ndarray | np.floating) -> object:
        item = np.asarray(value)
        return float(item) if item.ndim == 0 else item.tolist()

    return {
        "mean": serial(mean),
        "replica_standard_error": serial(sem),
        "confidence_interval_95_normal": [serial(lower), serial(upper)],
    }


def _split_replica_frames(values: np.ndarray, frame_counts: list[int]) -> list[np.ndarray]:
    """Split a concatenated frame observable back into independent replicas."""

    array = np.asarray(values)
    if array.shape[0] != sum(frame_counts):
        raise ValueError("frame observable does not match replica frame counts")
    boundaries = np.cumsum(frame_counts)[:-1]
    return list(np.split(array, boundaries, axis=0))


def _write_xyz(
    path: Path,
    frame: np.ndarray,
    *,
    solute_elements: tuple[str, ...] = (),
    solute_coordinates: np.ndarray | None = None,
    water_indices: np.ndarray | None = None,
) -> None:
    solute = (
        np.empty((0, 3))
        if solute_coordinates is None
        else np.asarray(solute_coordinates, dtype=float)
    )
    selected = (
        np.arange(frame.shape[0], dtype=int)
        if water_indices is None
        else np.asarray(water_indices, dtype=int)
    )
    lines = [
        str(len(solute) + len(selected) * 3),
        "TIP3P-FB ZAFF-CPCM ensemble snapshot",
    ]
    for element, point in zip(solute_elements, solute, strict=True):
        lines.append(
            f"{element:2s} {point[0]: .10f} {point[1]: .10f} {point[2]: .10f}"
        )
    for molecule in frame[selected]:
        for element, point in zip(("O", "H", "H"), molecule, strict=True):
            lines.append(
                f"{element:2s} {point[0]: .10f} {point[1]: .10f} {point[2]: .10f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _solvent_shell_and_cluster_analysis(
    frames: np.ndarray,
    axes: np.ndarray,
    replica_frame_counts: list[int],
    output_directory: Path,
    workers: int,
    *,
    shell_cutoff_angstrom: float,
) -> dict[str, object]:
    """Serialize and cluster a general CYPHER local-solvent analysis."""

    environment = analyze_local_solvent_environments(
        frames,
        axes,
        shell_cutoff_angstrom=shell_cutoff_angstrom,
        central_site=0,
        hydrogen_sites=(1, 2),
        hydrogen_bond_distance_angstrom=2.50,
        hydrogen_bond_angle_degree=135.0,
        descriptor_neighbors=6,
        workers=workers,
    )
    clusters = cluster_phase_space(
        environment.reference_descriptors,
        partition_signatures=environment.reference_signatures,
        geometric_rms_threshold=0.20,
        config=FastClusteringConfig(workers=workers),
    )
    with (output_directory / "pure_water_local_clusters.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "cluster",
                "population",
                "fraction",
                "representative_frame",
                "geometric_shell_waters",
                "distinct_hbonded_waters",
                "donated_hbonds",
                "accepted_hbonds",
            )
        )
        for index in range(len(clusters.populations)):
            writer.writerow(
                (
                    index + 1,
                    int(clusters.populations[index]),
                    float(clusters.population_fractions[index]),
                    int(clusters.representative_frame_indices[index]),
                    *clusters.partition_signatures[index].tolist(),
                )
            )
    representative_directory = output_directory / "local_cluster_representatives"
    representative_directory.mkdir(exist_ok=True)
    for cluster_index, frame_index in enumerate(
        clusters.representative_frame_indices[:12]
    ):
        frame_index = int(frame_index)
        shell = environment.reference_shell_indices[frame_index]
        hydrogen_bonded = environment.reference_hydrogen_bonded_indices[
            frame_index
        ]
        selected = np.concatenate(
            (
                np.asarray(
                    [environment.reference_molecule_indices[frame_index]],
                    dtype=int,
                ),
                shell,
                np.setdiff1d(hydrogen_bonded, shell),
            )
        )
        _write_xyz(
            representative_directory / f"cluster-{cluster_index + 1:02d}.xyz",
            frames[frame_index],
            water_indices=selected,
        )
        donors, acceptors = hydrogen_bond_pairs(frames[frame_index])
        inverse = {int(molecule): index for index, molecule in enumerate(selected)}
        local_pairs = sorted(
            {
                (inverse[int(donor)], inverse[int(acceptor)])
                for donor, acceptor in zip(donors, acceptors, strict=True)
                if int(donor) in inverse
                and int(acceptor) in inverse
                and (int(donor) == selected[0] or int(acceptor) == selected[0])
            }
        )
        (
            representative_directory / f"cluster-{cluster_index + 1:02d}.json"
        ).write_text(
            json.dumps(
                {
                    "schema": "matrix.cyther.local_solvent_center.v1",
                    "cluster": cluster_index + 1,
                    "representative_frame": frame_index,
                    "central_molecule_local_index": 0,
                    "directed_hydrogen_bond_pairs_local": local_pairs,
                    "signature_labels": [
                        "geometric_shell_waters",
                        "distinct_hbonded_waters",
                        "donated_hbonds",
                        "accepted_hbonds",
                    ],
                    "signature": clusters.partition_signatures[
                        cluster_index
                    ].tolist(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    geometric_blocks = _split_replica_frames(
        environment.frame_geometric_neighbor_mean,
        replica_frame_counts,
    )
    hydrogen_bonded_blocks = _split_replica_frames(
        environment.frame_hydrogen_bonded_neighbor_mean,
        replica_frame_counts,
    )

    def distribution(values: np.ndarray) -> dict[str, object]:
        unique, occurrences = np.unique(values, return_counts=True)
        return {
            "mean": float(np.mean(values)),
            "standard_deviation": float(np.std(values)),
            "median": float(np.median(values)),
            "minimum": int(np.min(values)),
            "maximum": int(np.max(values)),
            "histogram": {
                str(int(value)): int(occurrence)
                for value, occurrence in zip(unique, occurrences, strict=True)
            },
        }

    return {
        "geometric_first_shell": {
            "definition": (
                "distinct O neighbors within the O-O RDF first minimum, "
                f"{shell_cutoff_angstrom:.3f} A; only references with a "
                "complete sphere are used"
            ),
            **distribution(environment.geometric_neighbor_counts),
            "between_replica_statistics": _replica_statistics(
                np.asarray([np.mean(value) for value in geometric_blocks])
            ),
        },
        "distinct_hydrogen_bonded_neighbors": {
            "definition": (
                "distinct donor or acceptor water partners with H...O <= 2.50 A "
                "and O-H...O >= 135 degrees; each partner counted once"
            ),
            **distribution(environment.hydrogen_bonded_neighbor_counts),
            "between_replica_statistics": _replica_statistics(
                np.asarray([np.mean(value) for value in hydrogen_bonded_blocks])
            ),
        },
        "central_environment_clustering": {
            "reference_selection": "water oxygen nearest the ellipsoid center per frame",
            "partition_signature": [
                "geometric_shell_waters",
                "distinct_hbonded_waters",
                "donated_hbonds",
                "accepted_hbonds",
            ],
            "geometric_descriptor": (
                "six nearest O-O distances plus their fifteen pair distances"
            ),
            "cluster_count": int(len(clusters.populations)),
            "top_clusters": [
                {
                    "cluster": index + 1,
                    "population": int(clusters.populations[index]),
                    "fraction": float(clusters.population_fractions[index]),
                    "representative_frame": int(
                        clusters.representative_frame_indices[index]
                    ),
                    "signature": clusters.partition_signatures[index].tolist(),
                }
                for index in range(min(12, len(clusters.populations)))
            ],
        },
    }


def analyze(
    inputs: list[Path],
    output_directory: Path,
    stride: int,
    workers: int = 1,
) -> None:
    start_time = time.perf_counter()

    def report(stage: str, **values: object) -> None:
        print(
            json.dumps(
                {
                    "event": "analysis_progress",
                    "stage": stage,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    **values,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    records = [np.load(path, allow_pickle=False) for path in inputs]

    def configuration(record: np.lib.npyio.NpzFile) -> dict[str, object]:
        if "configuration_json" not in record.files:
            return {}
        value = json.loads(str(record["configuration_json"].item()))
        if not isinstance(value, dict):
            raise ValueError("configuration_json must contain an object")
        return value

    configurations = [configuration(record) for record in records]
    sampling_methods = {
        (
            str(record["sampler"].item())
            if "sampler" in record.files
            else str(config.get("sampler", "MIFUNE_RIGID_BAOAB"))
            if config
            else "MONTE_CARLO"
        )
        for record, config in zip(records, configurations, strict=True)
    }
    ensembles = {
        (
            str(record["ensemble"].item())
            if "ensemble" in record.files
            else str(config.get("ensemble", "NVT_FIXED_ELLIPSOID"))
        )
        for record, config in zip(records, configurations, strict=True)
    }
    if len(sampling_methods) != 1 or len(ensembles) != 1:
        raise ValueError("all archives must use the same sampler and ensemble")
    sampling_method = sampling_methods.pop()
    ensemble = ensembles.pop()
    sampled_temperatures = set()
    for record, config in zip(records, configurations, strict=True):
        if "replica_temperature_kelvin" in record.files:
            value = record["replica_temperature_kelvin"]
        elif "temperature_kelvin" in record.files:
            value = record["temperature_kelvin"]
        else:
            value = config["temperature_kelvin"]
        sampled_temperatures.add(float(value))
    if len(sampled_temperatures) != 1:
        raise ValueError(
            "replica-exchange analysis must receive only one temperature slot"
        )
    water_counts = {
        (
            int(record["water_count"])
            if "water_count" in record.files
            else int(config.get("water_count", record["frames_angstrom"].shape[1]))
        )
        for record, config in zip(records, configurations, strict=True)
    }
    axes_values = [
        (
            np.asarray(record["axes_angstrom"], dtype=float)
            if "axes_angstrom" in record.files
            else np.asarray(config["axes_angstrom"], dtype=float)
        )
        for record, config in zip(records, configurations, strict=True)
    ]
    if len(water_counts) != 1 or any(
        not np.allclose(axes_values[0], axes) for axes in axes_values[1:]
    ):
        raise ValueError("replicas must have the same system and ellipsoid")
    count = water_counts.pop()
    axes = axes_values[0]
    replica_frames = [
        np.asarray(record["frames_angstrom"])[::stride] for record in records
    ]
    replica_frame_counts = [len(value) for value in replica_frames]
    frames = np.concatenate(replica_frames, axis=0)
    report(
        "archives_loaded",
        replicas=len(records),
        analyzed_frames=len(frames),
        water_count=count,
    )
    solute_elements = (
        tuple(str(value) for value in records[0]["solute_elements"])
        if "solute_elements" in records[0].files
        else ()
    )
    solute_coordinates = (
        np.asarray(records[0]["solute_coordinates_angstrom"], dtype=float)
        if "solute_coordinates_angstrom" in records[0].files
        else np.empty((0, 3))
    )
    if any(
        (
            tuple(str(value) for value in record["solute_elements"])
            if "solute_elements" in record.files
            else ()
        )
        != solute_elements
        or not np.allclose(
            (
                np.asarray(record["solute_coordinates_angstrom"], dtype=float)
                if "solute_coordinates_angstrom" in record.files
                else np.empty((0, 3))
            ),
            solute_coordinates,
        )
        for record in records[1:]
    ):
        raise ValueError("replicas must contain the same fixed solute")
    policy = RigidSolventAnalysisConfig(
        target_number_density_angstrom3=TARGET_DENSITY_ANGSTROM3,
        workers=workers,
    )
    result = analyze_rigid_solvent_trajectory(
        frames,
        axes,
        CHARGES,
        config=policy,
    )
    report("rigid_solvent_observables_complete")
    energies = [
        np.asarray(
            record[
                "sample_energy_kcal_per_mol"
                if "sample_energy_kcal_per_mol" in record.files
                else "sweep_energy_kcal_per_mol"
            ]
        )
        / count
        for record in records
    ]
    has_acceptance = all("sweep_acceptance" in record.files for record in records)
    acceptances = (
        [np.asarray(record["sweep_acceptance"]) for record in records]
        if has_acceptance
        else None
    )
    minimum_length = min(map(len, energies))
    energy_matrix = np.asarray([value[:minimum_length] for value in energies])
    mean_energy = np.mean(energy_matrix, axis=0)
    acceptance_matrix = (
        np.asarray([value[:minimum_length] for value in acceptances])
        if acceptances is not None
        else None
    )
    mean_acceptance = (
        np.mean(acceptance_matrix, axis=0)
        if acceptance_matrix is not None
        else None
    )
    energy_tau = [
        (
            integrated_autocorrelation_time(values)
            if len(values) >= 4
            else None
        )
        for values in energy_matrix
    ]
    energy_ess = [
        effective_sample_size(values) if len(values) >= 4 else float(len(values))
        for values in energy_matrix
    ]
    production_start = minimum_length // 2
    production_replica_means = np.mean(energy_matrix[:, production_start:], axis=1)
    quarter_start = 3 * minimum_length // 4
    preceding_quarter_start = minimum_length // 2
    energy_quarter_shift = np.mean(energy_matrix[:, quarter_start:], axis=1) - np.mean(
        energy_matrix[:, preceding_quarter_start:quarter_start], axis=1
    )
    acceptance_replica_means = (
        np.mean(acceptance_matrix, axis=1)
        if acceptance_matrix is not None
        else None
    )

    hbond_replica_means = np.asarray(
        [
            np.mean(value)
            for value in _split_replica_frames(
                result.hydrogen_bonds_per_frame, replica_frame_counts
            )
        ]
    )
    dipole_replica_means = np.asarray(
        [
            np.mean(value)
            for value in _split_replica_frames(
                result.total_dipole_debye, replica_frame_counts
            )
        ]
    )
    shape_replica_means = np.asarray(
        [
            np.mean(value)
            for value in _split_replica_frames(
                result.sample_shape_axis_ratio, replica_frame_counts
            )
        ]
    )
    tetrahedral_frame_means = np.mean(
        np.asarray(result.tetrahedral_order).reshape(len(frames), count), axis=1
    )
    tetrahedral_replica_means = np.asarray(
        [
            np.mean(value)
            for value in _split_replica_frames(
                tetrahedral_frame_means, replica_frame_counts
            )
        ]
    )

    density_edges = np.linspace(0.0, 1.0, policy.density_shell_count + 1)
    density_shell_volume = (
        4.0
        * math.pi
        / 3.0
        * float(np.prod(axes))
        * (density_edges[1:] ** 3 - density_edges[:-1] ** 3)
    )
    density_replica_profiles = []
    for replica in replica_frames:
        radius = np.linalg.norm(replica[:, :, policy.central_site, :] / axes, axis=2)
        histogram = np.histogram(radius, bins=density_edges)[0]
        density_replica_profiles.append(
            histogram / (len(replica) * density_shell_volume)
        )
    density_replica_profiles = np.asarray(density_replica_profiles)
    density_replica_interior = np.mean(density_replica_profiles[:, 2:14], axis=1)
    if len(solute_coordinates):
        solute_core_rho = float(
            np.max(np.linalg.norm(solute_coordinates / axes, axis=1))
        )
        first_shell_buffer_rho = (
            result.central_central_first_minimum_angstrom / float(np.min(axes))
        )
        bulk_lower_rho = solute_core_rho + first_shell_buffer_rho
        bulk_upper_rho = 1.0 - first_shell_buffer_rho
        bulk_window_definition = (
            "outside the solute extent plus one O-O first shell and inside "
            "one O-O first shell from the boundary"
        )
    else:
        solute_core_rho = 0.0
        first_shell_buffer_rho = 0.0
        bulk_lower_rho = 0.10
        bulk_upper_rho = 0.75
        bulk_window_definition = "fixed commissioning interval"
    bulk_mask = (
        (result.homothetic_rho >= bulk_lower_rho)
        & (result.homothetic_rho <= bulk_upper_rho)
    )
    if np.count_nonzero(bulk_mask) < 3:
        raise ValueError("bulk-like density window contains fewer than three shells")
    bulk_shell_volume = density_shell_volume[bulk_mask]
    density_replica_bulk = np.sum(
        density_replica_profiles[:, bulk_mask] * bulk_shell_volume,
        axis=1,
    ) / np.sum(bulk_shell_volume)

    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / "rdf.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("radius_angstrom", "g_OO", "g_OH", "g_HH"))
        writer.writerows(
            zip(
                result.radius_angstrom,
                result.rdf_central_central,
                result.rdf_central_hydrogen,
                result.rdf_hydrogen_hydrogen,
                strict=True,
            )
        )
    with (output_directory / "density_profile.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("homothetic_rho", "oxygen_number_density_angstrom-3"))
        writer.writerows(
            zip(
                result.homothetic_rho,
                result.central_site_density_angstrom3,
                strict=True,
            )
        )
    _write_xyz(
        output_directory / "representative_snapshot.xyz",
        frames[-1],
        solute_elements=solute_elements,
        solute_coordinates=solute_coordinates,
    )

    total_volume = 4.0 * math.pi / 3.0 * float(np.prod(axes))
    density = result.central_site_density_angstrom3
    donated = result.donated_hydrogen_bonds_per_molecule
    summary = {
        "schema": "matrix.zaff.tip3p_fb_ensemble_analysis.v1",
        "sampling_method": sampling_method,
        "ensemble": ensemble,
        "analysis_backend": "MATRIX_CYPHER_CKDTREE_VECTORIZED_THREADED",
        "analysis_workers": workers,
        "replicas": len(records),
        "analyzed_frames": len(frames),
        "water_count": count,
        "paper_20_angstrom_sphere_estimated_water_count": 1114.580813895591,
        "ellipsoid_semiaxes_angstrom": axes.tolist(),
        "ellipsoid_volume_angstrom3": total_volume,
        "target_water_count_without_solute_exclusion": (
            total_volume * TARGET_DENSITY_ANGSTROM3
        ),
        "sampling_efficiency": {
            "energy_integrated_autocorrelation_samples": energy_tau,
            "energy_effective_sample_sizes": energy_ess,
            "energy_integrated_autocorrelation_samples_median": float(
                np.median(energy_tau)
            ),
            "energy_effective_sample_size_total": float(np.sum(energy_ess)),
            "energy_last_quarter_minus_preceding_quarter_kcal_per_mol_per_water": (
                _replica_statistics(energy_quarter_shift)
            ),
        },
        "production_energy_kcal_per_mol_per_water": {
            "mean": float(np.mean(energy_matrix[:, minimum_length // 2 :])),
            "standard_deviation": float(np.std(energy_matrix[:, minimum_length // 2 :])),
            "between_replica_statistics": _replica_statistics(
                production_replica_means
            ),
        },
        "rdf": {
            "oo_first_peak_angstrom": result.central_central_first_peak_angstrom,
            "oo_first_minimum_angstrom": result.central_central_first_minimum_angstrom,
            "oo_coordination_number": result.central_central_coordination_number,
            "interior_reference_counts": list(result.interior_reference_counts),
        },
        "hydrogen_bonds": {
            "criterion": "H...O <= 2.50 A and O-H...O >= 135 degrees",
            "mean_total": float(np.mean(result.hydrogen_bonds_per_frame)),
            "standard_deviation_total": float(np.std(result.hydrogen_bonds_per_frame)),
            "mean_per_water": float(np.mean(donated)),
            "mean_per_water_between_replica_statistics": _replica_statistics(
                hbond_replica_means / count
            ),
            "fraction_waters_donating_two": float(np.mean(donated == 2)),
        },
        "tetrahedral_order": {
            "mean": float(np.mean(result.tetrahedral_order)),
            "standard_deviation": float(np.std(result.tetrahedral_order)),
            "between_replica_statistics": _replica_statistics(
                tetrahedral_replica_means
            ),
        },
        "total_dipole_debye": {
            "mean": float(np.mean(result.total_dipole_debye)),
            "standard_deviation": float(np.std(result.total_dipole_debye)),
            "between_replica_statistics": _replica_statistics(dipole_replica_means),
        },
        "oxygen_density_profile": {
            "target_angstrom-3": TARGET_DENSITY_ANGSTROM3,
            "interior_mean_angstrom-3": float(np.mean(density[2:14])),
            "interior_between_replica_statistics": _replica_statistics(
                density_replica_interior
            ),
            "interior_relative_rmse": float(
                np.sqrt(
                    np.mean(
                        (density[2:14] / TARGET_DENSITY_ANGSTROM3 - 1.0) ** 2
                    )
                )
            ),
            "bulk_like_window_definition": bulk_window_definition,
            "bulk_like_rho_bounds": [bulk_lower_rho, bulk_upper_rho],
            "solute_core_maximum_rho": solute_core_rho,
            "first_shell_buffer_rho": first_shell_buffer_rho,
            "bulk_like_shell_count": int(np.count_nonzero(bulk_mask)),
            "bulk_like_volume_weighted_mean_angstrom-3": float(
                np.sum(density[bulk_mask] * bulk_shell_volume)
                / np.sum(bulk_shell_volume)
            ),
            "bulk_like_between_replica_statistics": _replica_statistics(
                density_replica_bulk
            ),
            "bulk_like_relative_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            density[bulk_mask] / TARGET_DENSITY_ANGSTROM3
                            - 1.0
                        )
                        ** 2
                    )
                )
            ),
        },
        "sample_shape_axis_ratio": {
            "mean": float(np.mean(result.sample_shape_axis_ratio)),
            "standard_deviation": float(np.std(result.sample_shape_axis_ratio)),
            "between_replica_statistics": _replica_statistics(shape_replica_means),
        },
        "replica_elapsed_seconds": [
            float(record["elapsed_seconds"]) for record in records
        ],
    }
    if acceptance_matrix is not None and acceptance_replica_means is not None:
        summary["mean_acceptance"] = float(np.mean(acceptance_matrix))
        summary["sampling_efficiency"]["acceptance_between_replica_statistics"] = (
            _replica_statistics(acceptance_replica_means)
        )
    if all("block_attempted" in record.files for record in records):
        attempted = np.sum(
            [np.asarray(record["block_attempted"], dtype=int) for record in records],
            axis=0,
        )
        accepted_blocks = np.sum(
            [np.asarray(record["block_accepted"], dtype=int) for record in records],
            axis=0,
        )
        translation_esjd = np.sum(
            [
                np.asarray(record["block_translation_esjd"], dtype=float)
                for record in records
            ],
            axis=0,
        )
        rotation_esjd = np.sum(
            [
                np.asarray(record["block_rotation_esjd"], dtype=float)
                for record in records
            ],
            axis=0,
        )
        summary["sampling_efficiency"]["block_acceptance"] = (
            accepted_blocks / np.maximum(attempted, 1)
        ).tolist()
        summary["sampling_efficiency"]["translation_esjd_per_attempt"] = (
            translation_esjd / np.maximum(attempted, 1)
        ).tolist()
        summary["sampling_efficiency"]["rotation_esjd_per_attempt"] = (
            rotation_esjd / np.maximum(attempted, 1)
        ).tolist()
    cluster_result = None
    if solute_elements:
        if solute_elements != (
            "N", "C", "N", "C", "C", "C", "H", "O", "H", "H", "H", "O"
        ):
            raise ValueError(
                "the benchmark driver currently defines site-resolved H bonds for uracil"
            )
        site_labels = tuple(
            f"{element}{index + 1}" for index, element in enumerate(solute_elements)
        )
        fingerprints = solute_solvent_hydrogen_bond_fingerprints(
            solute_coordinates,
            frames,
            solute_acceptor_sites=(7, 11),
            solute_donor_pairs=((0, 6), (2, 8)),
            solute_site_labels=site_labels,
            maximum_hydrogen_acceptor_distance_angstrom=2.70,
            minimum_donor_angle_degree=None,
        )
        membership = solute_solvent_hydrogen_bond_membership(
            solute_coordinates,
            frames,
            solute_acceptor_sites=(7, 11),
            solute_donor_pairs=((0, 6), (2, 8)),
            solute_site_labels=site_labels,
            maximum_hydrogen_acceptor_distance_angstrom=2.70,
            minimum_donor_angle_degree=None,
        )
        radial_shell_membership = solute_solvent_radial_shell_membership(
            solute_coordinates,
            frames,
            maximum_distance_angstrom=2.70,
        )
        descriptors = solute_solvent_distance_descriptors(
            solute_coordinates,
            frames,
            solute_sites=(7, 11, 0, 2),
            neighbors_per_site=6,
        )
        cluster_result = cluster_solute_solvent_hydrogen_bonds_fast(
            fingerprints,
            descriptors,
            geometric_rms_threshold=0.35,
            config=FastClusteringConfig(workers=workers),
        )
        report(
            "solute_solvent_clustering_complete",
            cluster_count=len(cluster_result.populations),
        )
        with (output_directory / "uracil_water_hbond_clusters.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "cluster",
                    "population",
                    "fraction",
                    "representative_frame",
                    *cluster_result.feature_labels,
                )
            )
            for cluster_index in range(len(cluster_result.populations)):
                writer.writerow(
                    (
                        cluster_index + 1,
                        int(cluster_result.populations[cluster_index]),
                        float(cluster_result.population_fractions[cluster_index]),
                        int(cluster_result.representative_frame_indices[cluster_index]),
                        *cluster_result.hydrogen_bond_signatures[cluster_index].tolist(),
                    )
                )
        representative_directory = output_directory / "cluster_representatives"
        representative_directory.mkdir(exist_ok=True)
        for cluster_index, frame_index in enumerate(
            cluster_result.representative_frame_indices[:12]
        ):
            frame_index = int(frame_index)
            mobile_waters = np.flatnonzero(
                membership.molecule_membership[frame_index]
            )
            _write_xyz(
                representative_directory / f"cluster-{cluster_index + 1:02d}.xyz",
                frames[frame_index],
                solute_elements=solute_elements,
                solute_coordinates=solute_coordinates,
            )
            _write_xyz(
                representative_directory
                / f"cluster-{cluster_index + 1:02d}-active.xyz",
                frames[frame_index],
                solute_elements=solute_elements,
                solute_coordinates=solute_coordinates,
                water_indices=mobile_waters,
            )
            mobile_atoms = list(range(len(solute_elements)))
            for water_index in mobile_waters:
                start = len(solute_elements) + 3 * int(water_index)
                mobile_atoms.extend((start, start + 1, start + 2))
            atom_count = len(solute_elements) + 3 * count
            frozen_atoms = sorted(set(range(atom_count)) - set(mobile_atoms))
            mask = {
                "schema": "matrix.zaff.solvent_active_region.v1",
                "cluster": cluster_index + 1,
                "representative_frame": frame_index,
                "criterion": (
                    "first-shell direct hydration contact: H...A <= 2.70 A; "
                    "distance cutoff from the first solute-solvent RDF minimum; "
                    "no angular rejection"
                ),
                "mobile_solute_atoms_zero_based": list(range(len(solute_elements))),
                "mobile_water_molecules_zero_based": mobile_waters.tolist(),
                "mobile_atoms_zero_based": mobile_atoms,
                "frozen_atoms_zero_based": frozen_atoms,
                "mobile_atoms_one_based": [index + 1 for index in mobile_atoms],
                "frozen_atoms_one_based": [index + 1 for index in frozen_atoms],
                "feature_labels": list(membership.feature_labels),
                "water_feature_membership": {
                    str(int(water_index)): np.flatnonzero(
                        membership.feature_membership[
                            frame_index, int(water_index)
                        ]
                    ).tolist()
                    for water_index in mobile_waters
                },
            }
            (
                representative_directory
                / f"cluster-{cluster_index + 1:02d}-freeze-mask.json"
            ).write_text(
                json.dumps(mask, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        mean_site_counts = np.mean(fingerprints.counts, axis=0)
        fingerprint_blocks = _split_replica_frames(
            fingerprints.counts, replica_frame_counts
        )
        replica_site_counts = np.asarray(
            [np.mean(value, axis=0) for value in fingerprint_blocks]
        )
        direct_hydrogen_bonded_water_counts = np.sum(
            membership.molecule_membership,
            axis=1,
            dtype=int,
        )
        direct_hydrogen_bonded_blocks = _split_replica_frames(
            direct_hydrogen_bonded_water_counts,
            replica_frame_counts,
        )
        replica_direct_hydrogen_bonded_means = np.asarray(
            [np.mean(value) for value in direct_hydrogen_bonded_blocks]
        )
        replica_any_direct_hydrogen_bond = np.asarray(
            [np.mean(value > 0) for value in direct_hydrogen_bonded_blocks]
        )
        direct_values, direct_occurrences = np.unique(
            direct_hydrogen_bonded_water_counts,
            return_counts=True,
        )
        radial_shell_water_counts = np.sum(
            radial_shell_membership,
            axis=1,
            dtype=int,
        )
        radial_shell_blocks = _split_replica_frames(
            radial_shell_water_counts,
            replica_frame_counts,
        )
        replica_radial_shell_means = np.asarray(
            [np.mean(value) for value in radial_shell_blocks]
        )
        radial_values, radial_occurrences = np.unique(
            radial_shell_water_counts,
            return_counts=True,
        )
        signatures, populations = np.unique(
            fingerprints.counts, axis=0, return_counts=True
        )
        signature_records = []
        for signature, population in zip(signatures, populations, strict=True):
            replica_fraction = np.asarray(
                [
                    np.mean(np.all(value == signature, axis=1))
                    for value in fingerprint_blocks
                ]
            )
            signature_records.append(
                {
                    "signature": signature.tolist(),
                    "population": int(population),
                    "fraction": float(population / len(fingerprints.counts)),
                    "between_replica_statistics": _replica_statistics(
                        replica_fraction
                    ),
                }
            )
        signature_records.sort(key=lambda value: (-value["population"], value["signature"]))
        summary["uracil_water_hydrogen_bond_clustering"] = {
            "primary_partition": (
                "exact site-resolved first-shell hydration-contact signature"
            ),
            "contact_definition": (
                "distinct water molecules with H...solute-acceptor or "
                "O...solute-H distance <= 2.70 A; no angular rejection"
            ),
            "geometric_first_shell_definition": (
                "distinct water molecules with any water atom within 2.70 A "
                "of any solute atom; independent of hydrogen-bond assignment"
            ),
            "geometric_refinement": (
                "nearest-six water-oxygen distances at O8, O12, N1 and N3; "
                "CYPHER subset/expand/merge RMS threshold 0.35 A"
            ),
            "feature_labels": list(fingerprints.feature_labels),
            "mean_counts": mean_site_counts.tolist(),
            "mean_counts_between_replica_statistics": _replica_statistics(
                replica_site_counts
            ),
            "mean_site_contact_count_sum": float(np.sum(mean_site_counts)),
            "mean_site_contact_count_sum_between_replica_statistics": (
                _replica_statistics(np.sum(replica_site_counts, axis=1))
            ),
            "distinct_direct_hydrogen_bonded_waters": {
                "mean": float(np.mean(direct_hydrogen_bonded_water_counts)),
                "standard_deviation": float(
                    np.std(direct_hydrogen_bonded_water_counts)
                ),
                "median": float(np.median(direct_hydrogen_bonded_water_counts)),
                "minimum": int(np.min(direct_hydrogen_bonded_water_counts)),
                "maximum": int(np.max(direct_hydrogen_bonded_water_counts)),
                "quantiles_05_25_75_95": np.quantile(
                    direct_hydrogen_bonded_water_counts,
                    (0.05, 0.25, 0.75, 0.95),
                ).tolist(),
                "between_replica_statistics": _replica_statistics(
                    replica_direct_hydrogen_bonded_means
                ),
                "histogram": {
                    str(int(value)): int(occurrence)
                    for value, occurrence in zip(
                        direct_values,
                        direct_occurrences,
                        strict=True,
                    )
                },
            },
            "probability_at_least_one_direct_hydrogen_bonded_water": float(
                np.mean(direct_hydrogen_bonded_water_counts > 0)
            ),
            "probability_at_least_one_direct_hydrogen_bonded_water_between_replica_statistics": (
                _replica_statistics(replica_any_direct_hydrogen_bond)
            ),
            "geometric_first_shell_waters": {
                "mean": float(np.mean(radial_shell_water_counts)),
                "standard_deviation": float(np.std(radial_shell_water_counts)),
                "median": float(np.median(radial_shell_water_counts)),
                "minimum": int(np.min(radial_shell_water_counts)),
                "maximum": int(np.max(radial_shell_water_counts)),
                "quantiles_05_25_75_95": np.quantile(
                    radial_shell_water_counts,
                    (0.05, 0.25, 0.75, 0.95),
                ).tolist(),
                "between_replica_statistics": _replica_statistics(
                    replica_radial_shell_means
                ),
                "histogram": {
                    str(int(value)): int(occurrence)
                    for value, occurrence in zip(
                        radial_values,
                        radial_occurrences,
                        strict=True,
                    )
                },
            },
            "signature_populations": signature_records,
            "cluster_count": int(len(cluster_result.populations)),
            "top_clusters": [
                {
                    "cluster": index + 1,
                    "population": int(cluster_result.populations[index]),
                    "fraction": float(cluster_result.population_fractions[index]),
                    "signature": cluster_result.hydrogen_bond_signatures[index].tolist(),
                    "representative_frame": int(
                        cluster_result.representative_frame_indices[index]
                    ),
                }
                for index in range(min(12, len(cluster_result.populations)))
            ],
        }
    else:
        summary["pure_water_local_environment"] = (
            _solvent_shell_and_cluster_analysis(
                frames,
                axes,
                replica_frame_counts,
                output_directory,
                workers,
                shell_cutoff_angstrom=(
                    result.central_central_first_minimum_angstrom
                ),
            )
        )
        report(
            "pure_water_local_environment_complete",
            cluster_count=summary["pure_water_local_environment"][
                "central_environment_clustering"
            ]["cluster_count"],
        )
    summary["analysis_elapsed_seconds"] = time.perf_counter() - start_time
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    figure, panels = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)
    axis = panels[0, 0]
    axis.plot(result.radius_angstrom, result.rdf_central_central, label="O-O", lw=2.0)
    axis.plot(result.radius_angstrom, result.rdf_central_hydrogen, label="O-H", lw=1.5)
    axis.plot(result.radius_angstrom, result.rdf_hydrogen_hydrogen, label="H-H", lw=1.5)
    axis.axvline(
        result.central_central_first_minimum_angstrom,
        color="#777777",
        ls="--",
        lw=0.9,
    )
    axis.set(xlim=(0.0, 8.0), xlabel="r / Å", ylabel="g(r)", title="Radial distributions")
    axis.legend(frameon=False)

    axis = panels[0, 1]
    axis.plot(result.homothetic_rho, density, marker="o", ms=3)
    axis.axhline(TARGET_DENSITY_ANGSTROM3, color="#d28c18", ls="--", label="target")
    axis.set(
        xlabel="homothetic ellipsoid coordinate ρ",
        ylabel="oxygen number density / Å⁻³",
        title="Ellipsoidal density profile",
    )
    axis.legend(frameon=False)

    axis = panels[1, 0]
    values, occurrences = np.unique(donated, return_counts=True)
    axis.bar(values, occurrences / np.sum(occurrences), color="#d28c18")
    axis.set(
        xlabel="donated hydrogen bonds per water",
        ylabel="fraction",
        title=f"Hydrogen bonds: {np.mean(result.hydrogen_bonds_per_frame):.0f} per frame",
    )

    axis = panels[1, 1]
    sample = np.arange(1, minimum_length + 1)
    axis.plot(sample, mean_energy, color="#315da8")
    axis.set(
        xlabel="stored sample",
        ylabel="kcal mol⁻¹ water⁻¹",
        title="Energy" if mean_acceptance is None else "Energy and acceptance",
    )
    if mean_acceptance is not None:
        twin = axis.twinx()
        twin.plot(sample, mean_acceptance, color="#9a60bd", alpha=0.72)
        twin.set_ylabel("acceptance")
    figure.savefig(output_directory / "analysis.png", dpi=220)
    plt.close(figure)
    if cluster_result is not None:
        shown = min(12, len(cluster_result.populations))
        figure, axis = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
        x = np.arange(shown) + 1
        axis.bar(
            x,
            cluster_result.population_fractions[:shown],
            color="#315da8",
        )
        axis.set(
            xlabel="uracil-water H-bond/geometric cluster",
            ylabel="population fraction",
            title="Dominant microsolvation motifs",
            xticks=x,
        )
        figure.savefig(output_directory / "hbond_clusters.png", dpi=220)
        plt.close(figure)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(32, os.cpu_count() or 1),
    )
    arguments = parser.parse_args()
    analyze(
        arguments.inputs,
        arguments.output_directory,
        arguments.stride,
        arguments.workers,
    )


if __name__ == "__main__":
    main()
