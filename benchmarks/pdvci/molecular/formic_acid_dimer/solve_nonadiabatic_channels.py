"""Nonadiabatic harmonic-channel LOCK calculation on the formic-acid path."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import expm, logm
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf import (
    HarmonicPathChannelBasis, ReducedAnharmonicPathSurface,
    adaptive_surface_oscillator_matrices,
    anharmonic_channel_operators, cartesian_path_transverse_modes,
    contract_nmode_vscf_to_adaptive_surface,
    contract_one_mode_anharmonic_ground_states,
    harmonic_path_channel_overlap, harmonic_product_occupations,
)
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_rovib import isotopic_masses_amu
from matrix_smith import CurvilinearTunnelingPath, reconstruct_curvilinear_isotopologue


CM_PER_HARTREE = 219474.6313705
CM_TO_MHZ = 29979.2458
KINETIC_CM = 505379.0090099937 / CM_TO_MHZ


def read_operation(path: Path, label: str, atoms: int) -> tuple[np.ndarray, np.ndarray]:
    pattern = re.compile(rf"LABEL={re.escape(label)} .*PERMUTATION=([^ ]+) MATRIX=(.+)$")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            permutation = np.asarray([int(value) - 1 for value in match.group(1).split(",")])
            matrix = np.asarray([float(value) for value in match.group(2).split(",")]).reshape(3, 3)
            if permutation.shape != (atoms,):
                raise ValueError("ORACLE operation has the wrong atom count")
            return permutation, matrix
    raise ValueError(f"ORACLE operation {label!r} was not found")


def cartesian_action(permutation: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    atoms = len(permutation)
    action = np.zeros((3 * atoms, 3 * atoms))
    for source, target in enumerate(permutation):
        action[3 * target:3 * target + 3, 3 * source:3 * source + 3] = rotation
    return action


def sampled_modes(
    path: CurvilinearTunnelingPath, archive: np.lib.npyio.NpzFile,
    masses: np.ndarray, action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.asarray(path.coordinates)
    geometries = np.asarray(path.geometries_angstrom)
    center = path.center_index
    positive_indices = np.asarray(archive["indices"], dtype=int)
    positive_hessians = np.asarray(archive["hessians_hartree_per_bohr2"])
    by_index = dict(zip(positive_indices, positive_hessians, strict=True))
    hessians = []
    for index in range(len(coordinates)):
        if index >= center:
            hessians.append(by_index[index])
        else:
            source = 2 * center - index
            hessians.append(action @ by_index[source] @ action.T)
    tangent = np.gradient(geometries, coordinates, axis=0, edge_order=2)
    saddle = cartesian_normal_modes_from_hessian(
        hessians[center], masses, geometries[center], source="path saddle",
    )
    unstable = np.flatnonzero(saddle.frequencies_cm < 0.0)
    if len(unstable) != 1:
        raise RuntimeError("the path saddle must have one unstable mode")
    tangent[center] = saddle.cartesian_directions[unstable[0]]
    frames, frequencies = [], []
    for geometry, hessian, direction in zip(geometries, hessians, tangent, strict=True):
        modes = cartesian_path_transverse_modes(hessian, geometry, masses, direction)
        if modes.negative_mode_count:
            raise RuntimeError("a path image has an unstable transverse mode")
        frames.append(np.asarray(modes.transverse_basis))
        frequencies.append(np.asarray(modes.frequencies_cm))
    def align_modes(reference_frame, candidate_frame, candidate_frequency):
        overlap = np.abs(reference_frame.T @ candidate_frame)
        previous, current = linear_sum_assignment(-overlap)
        if not np.array_equal(previous, np.arange(len(previous))):
            raise RuntimeError("transverse-mode assignment is incomplete")
        aligned_frame = candidate_frame[:, current]
        aligned_frequency = candidate_frequency[current]
        phases = np.sign(np.sum(reference_frame * aligned_frame, axis=0))
        phases[phases == 0.0] = 1.0
        aligned_frame *= phases
        return aligned_frame, aligned_frequency

    for index in range(center + 1, len(frames)):
        frames[index], frequencies[index] = align_modes(
            frames[index - 1], frames[index], frequencies[index],
        )
    for index in range(center - 1, -1, -1):
        source = 2 * center - index
        symmetry_reference = action @ frames[source]
        frames[index], frequencies[index] = align_modes(
            symmetry_reference, frames[index], frequencies[index],
        )
    return np.asarray(frequencies), np.asarray(frames)


def transported_orientations(frames: np.ndarray) -> np.ndarray:
    modes = frames.shape[-1]
    orientations = [np.eye(modes)]
    for left, right in zip(frames[:-1], frames[1:], strict=True):
        u_matrix, _singular, vh = np.linalg.svd(left.T @ right)
        orientations.append(orientations[-1] @ (u_matrix @ vh))
    return np.asarray(orientations)


def interpolate_orientations(
    sampled_q: np.ndarray, sampled: np.ndarray, grid: np.ndarray,
) -> np.ndarray:
    result = []
    for coordinate in grid:
        interval = int(np.clip(np.searchsorted(sampled_q, coordinate) - 1, 0, len(sampled_q) - 2))
        fraction = (coordinate - sampled_q[interval]) / (sampled_q[interval + 1] - sampled_q[interval])
        relative = sampled[interval].T @ sampled[interval + 1]
        generator = np.real_if_close(logm(relative), tol=1000).real
        orientation = sampled[interval] @ expm(float(fraction) * generator)
        u_matrix, _singular, vh = np.linalg.svd(orientation)
        result.append(u_matrix @ vh)
    return np.asarray(result)


def solve_channels(
    grid: np.ndarray, electronic_cm: np.ndarray, frequencies: np.ndarray,
    orientations: np.ndarray, selected_modes: np.ndarray,
    *,
    maximum_quanta: int = 2,
    anharmonic_coefficients_cm: np.ndarray | None = None,
    anharmonic_powers: tuple[tuple[int, ...], ...] | None = None,
    anharmonic_matrices_cm: np.ndarray | None = None,
    onsite_scalar_cm: np.ndarray | None = None,
    overlap_frequencies_cm: np.ndarray | None = None,
    overlap_centers: np.ndarray | None = None,
) -> dict[str, object]:
    mode_count = len(selected_modes)
    occupations = harmonic_product_occupations(mode_count, maximum_quanta)
    channels = len(occupations)
    anharmonic_operators = None
    if anharmonic_coefficients_cm is not None:
        if anharmonic_powers is None or anharmonic_coefficients_cm.shape[0] != len(grid):
            raise ValueError("anharmonic path correction does not match the DVR grid")
        anharmonic_operators = anharmonic_channel_operators(
            anharmonic_powers, occupations,
        )
    if anharmonic_matrices_cm is not None and np.asarray(
        anharmonic_matrices_cm
    ).shape != (len(grid), channels, channels):
        raise ValueError("direct anharmonic matrices do not match the DVR path and channels")
    if onsite_scalar_cm is not None and onsite_scalar_cm.shape != grid.shape:
        raise ValueError("contracted on-site correction does not match the DVR grid")
    overlap_frequencies = (
        frequencies if overlap_frequencies_cm is None
        else np.asarray(overlap_frequencies_cm, dtype=float)
    )
    if overlap_frequencies.shape != frequencies.shape or np.any(overlap_frequencies <= 0.0):
        raise ValueError("contracted overlap frequencies do not match the path modes")
    centers = (
        np.zeros((len(grid), orientations.shape[1])) if overlap_centers is None
        else np.asarray(overlap_centers, dtype=float)
    )
    if centers.shape != (len(grid), orientations.shape[1]):
        raise ValueError("contracted overlap centers do not match the path modes")
    interior = len(grid) - 2
    step = float(grid[1] - grid[0])
    coupling = KINETIC_CM / step**2
    bases = [HarmonicPathChannelBasis(freq, frame, KINETIC_CM, center)
             for freq, frame, center in zip(
                 overlap_frequencies, orientations, centers, strict=True,
             )]
    rows, columns, values = [], [], []
    for site in range(interior):
        full_index = site + 1
        local = electronic_cm[full_index] + 0.5 * float(np.sum(frequencies[full_index]))
        if onsite_scalar_cm is not None:
            local += float(onsite_scalar_cm[full_index])
        selected_frequency = frequencies[full_index, selected_modes]
        excitations = occupations @ selected_frequency
        onsite = np.diag(local + excitations + 2 * coupling)
        if anharmonic_coefficients_cm is not None:
            onsite += np.tensordot(
                anharmonic_coefficients_cm[full_index], anharmonic_operators,
                axes=1,
            )
        if anharmonic_matrices_cm is not None:
            onsite += anharmonic_matrices_cm[full_index]
        for channel in range(channels):
            for target in range(channels):
                value = float(onsite[channel, target])
                if value != 0.0:
                    rows.append(site * channels + channel)
                    columns.append(site * channels + target)
                    values.append(value)
        if site + 1 == interior:
            continue
        overlap = harmonic_path_channel_overlap(
            bases[full_index], bases[full_index + 1],
            maximum_quanta=maximum_quanta,
            active_modes=selected_modes,
        )
        for left in range(channels):
            for right in range(channels):
                first = site * channels + left
                second = (site + 1) * channels + right
                value = -coupling * float(overlap[left, right])
                rows.extend((first, second)); columns.extend((second, first))
                values.extend((value, value))
    size = interior * channels
    hamiltonian = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    energies, vectors = eigsh(hamiltonian, k=4, which="SA", tol=1e-10,
                              v0=np.linspace(1.0, 2.0, size))
    order = np.argsort(energies)
    energies, vectors = energies[order], vectors[:, order]
    residuals = np.linalg.norm(hamiltonian @ vectors - vectors * energies, axis=0)
    return {
        "channels": channels, "maximum_transverse_quanta": maximum_quanta,
        "grid_points": len(grid), "matrix_dimension": size,
        "selected_transverse_modes_one_based": (selected_modes + 1).tolist(),
        "anharmonic_surface": (
            anharmonic_coefficients_cm is not None or anharmonic_matrices_cm is not None
        ),
        "contracted_nmode_corrections": onsite_scalar_cm is not None,
        "energies_cm-1": energies.tolist(),
        "splitting_MHz": float((energies[1] - energies[0]) * CM_TO_MHZ),
        "maximum_eigen_residual_cm-1": float(np.max(residuals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--hessians", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--electronic-profile", type=Path, required=True)
    parser.add_argument("--symmetry-xyzin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-points", type=int, default=401)
    parser.add_argument("--mode-counts", type=int, nargs="+", default=(0, 2, 4, 6, 8, 10))
    parser.add_argument(
        "--selection", choices=("frequency", "splitting-sensitivity"),
        default="frequency",
    )
    parser.add_argument("--anharmonic-surface", type=Path)
    parser.add_argument("--nmode-surfaces", type=Path)
    parser.add_argument("--nmode-pair-surfaces", type=Path, nargs="+")
    parser.add_argument("--anharmonic-quanta", type=int, nargs="+", default=(2, 4, 6, 8))
    parser.add_argument("--nmode-maximum-quanta", type=int, default=16)
    parser.add_argument("--nmode-effective-degree", type=int, default=4)
    parser.add_argument("--nmode-effective-maximum-degree", type=int, default=8)
    parser.add_argument("--nmode-effective-fit-tolerance-cm-1", type=float, default=2.0)
    parser.add_argument("--nmode-vscf-density-mixing", type=float, default=0.5)
    parser.add_argument("--nmode-vscf-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--nmode-vscf-maximum-iterations", type=int, default=100)
    parser.add_argument("--skip-anharmonic-baseline", action="store_true")
    args = parser.parse_args()
    raw = json.loads(args.path.read_text(encoding="utf-8"))
    parent = CurvilinearTunnelingPath.from_dict(raw["path"])
    reference = read_gaussian_fchk(args.reference)
    symbols = tuple({1: "H", 6: "C", 8: "O"}[int(value)] for value in reference.atomic_numbers)
    masses = isotopic_masses_amu(symbols, {2: 2})
    path = reconstruct_curvilinear_isotopologue(parent, masses, label="DCOOH-HCOOH", substitutions={2: 2})
    permutation, rotation = read_operation(args.symmetry_xyzin, "C2x^1", len(symbols))
    action = cartesian_action(permutation, rotation)
    frequencies, frames = sampled_modes(path, np.load(args.hessians), masses, action)
    q_sample = np.asarray(path.coordinates)
    orientations = transported_orientations(frames)
    q_grid = np.linspace(q_sample[0], q_sample[-1], args.grid_points)
    fine_frequencies = PchipInterpolator(q_sample, frequencies, axis=0)(q_grid)
    fine_orientations = interpolate_orientations(q_sample, orientations, q_grid)
    profile = json.loads(args.electronic_profile.read_text(encoding="utf-8"))
    sampled_electronic = np.asarray(profile["symmetrized_energies_hartree"])
    sampled_electronic = (sampled_electronic - sampled_electronic.min()) * CM_PER_HARTREE
    electronic = PchipInterpolator(q_sample, sampled_electronic)(q_grid)
    minimum = int(np.argmin(sampled_electronic))
    frequency_order = np.argsort(frequencies[minimum])
    ground_calculation = solve_channels(
        q_grid, electronic, fine_frequencies, fine_orientations,
        np.empty(0, dtype=int),
    )
    mode_screen = []
    for mode in range(frequencies.shape[1]):
        calculation = solve_channels(
            q_grid, electronic, fine_frequencies, fine_orientations,
            np.asarray([mode], dtype=int),
        )
        mode_screen.append({
            "transverse_mode_one_based": mode + 1,
            "frequency_at_path_minimum_cm-1": float(frequencies[minimum, mode]),
            "splitting_MHz": calculation["splitting_MHz"],
            "absolute_splitting_change_MHz": abs(
                calculation["splitting_MHz"] - ground_calculation["splitting_MHz"]
            ),
        })
    sensitivity_order = np.asarray([
        item["transverse_mode_one_based"] - 1
        for item in sorted(
            mode_screen, key=lambda item: item["absolute_splitting_change_MHz"],
            reverse=True,
        )
    ], dtype=int)
    mode_order = frequency_order if args.selection == "frequency" else sensitivity_order
    calculations = [
        ground_calculation if count == 0 else solve_channels(
            q_grid, electronic, fine_frequencies, fine_orientations,
            mode_order[:count],
        )
        for count in args.mode_counts
    ]
    anharmonic_calculations = []
    nmode_calculation = None
    if args.anharmonic_surface is not None:
        surface = ReducedAnharmonicPathSurface.from_dict(json.loads(
            args.anharmonic_surface.read_text(encoding="utf-8")
        ))
        if (not np.allclose(surface.path_coordinates, q_sample, atol=1.0e-10, rtol=0.0)
                or np.any(surface.active_modes >= frequencies.shape[1])):
            raise ValueError("anharmonic surface does not match the reaction path")
        fine_coefficients = PchipInterpolator(
            surface.path_coordinates, surface.coefficients_cm, axis=0,
        )(q_grid)
        if not args.skip_anharmonic_baseline:
            for maximum_quanta in args.anharmonic_quanta:
                calculation = solve_channels(
                    q_grid, electronic, fine_frequencies, fine_orientations,
                    surface.active_modes,
                    maximum_quanta=maximum_quanta,
                    anharmonic_coefficients_cm=fine_coefficients,
                    anharmonic_powers=surface.powers,
                )
                calculation["surface_maximum_fit_rms_cm-1"] = float(
                    np.max(surface.fit_rms_cm)
                )
                anharmonic_calculations.append(calculation)
        if args.nmode_surfaces is not None:
            nmode_record = json.loads(args.nmode_surfaces.read_text(encoding="utf-8"))
            if nmode_record.get("schema") != "matrix.lock.nmode_path_surface.v1":
                raise ValueError("unsupported n-mode surface schema")
            onsite_correction = np.zeros(len(q_grid))
            overlap_frequencies = fine_frequencies.copy()
            overlap_centers = np.zeros((len(q_grid), fine_orientations.shape[1]))
            contracted_modes = []
            one_mode_surfaces = {}
            oscillator_position = np.zeros(
                (args.nmode_maximum_quanta + 1, args.nmode_maximum_quanta + 1)
            )
            for state in range(args.nmode_maximum_quanta):
                value = np.sqrt((state + 1) / 2.0)
                oscillator_position[state, state + 1] = value
                oscillator_position[state + 1, state] = value
            for item in nmode_record["components"]:
                component = ReducedAnharmonicPathSurface.from_dict(item)
                if (len(component.active_modes) != 1
                        or not np.allclose(
                            component.path_coordinates, q_sample,
                            atol=1.0e-10, rtol=0.0,
                        )):
                    raise ValueError("n-mode component does not match the reaction path")
                mode = int(component.active_modes[0])
                one_mode_surfaces[mode] = component
                coefficients = PchipInterpolator(
                    component.path_coordinates, component.coefficients_cm, axis=0,
                )(q_grid)
                correction, vectors = contract_one_mode_anharmonic_ground_states(
                    coefficients, component.powers, fine_frequencies[:, mode],
                    maximum_quanta=args.nmode_maximum_quanta,
                )
                onsite_correction += correction
                means = np.einsum(
                    "ij,jk,ik->i", vectors, oscillator_position, vectors,
                )
                second_moments = np.einsum(
                    "ij,jk,ik->i", vectors,
                    oscillator_position @ oscillator_position, vectors,
                )
                variances = second_moments - means**2
                if np.any(variances <= 0.0):
                    raise RuntimeError("contracted mode has nonpositive variance")
                overlap_frequencies[:, mode] = (
                    fine_frequencies[:, mode] / (2.0 * variances)
                )
                shifts = means * np.sqrt(
                    2.0 * KINETIC_CM / fine_frequencies[:, mode]
                )
                overlap_centers += fine_orientations[:, :, mode] * shifts[:, None]
                contracted_modes.append(mode + 1)
            combined_powers = list(surface.powers)
            combined_coefficients = [fine_coefficients]
            contracted_pairs = []
            pair_contraction_maximum_error = 0.0
            adaptive_anharmonic_matrices = None
            effective_representation = None
            vscf_maximum_iterations = 0
            if args.nmode_pair_surfaces is not None:
                explicit_modes = list(map(int, surface.active_modes))
                pair_items = []
                for path_value in args.nmode_pair_surfaces:
                    pair_record = json.loads(path_value.read_text(encoding="utf-8"))
                    if pair_record.get("schema") != "matrix.lock.nmode_interaction_path_surface.v1":
                        raise ValueError("unsupported n-mode pair surface schema")
                    pair_items.extend(pair_record["components"])
                seen_pairs = set()
                contracted_order = sorted(one_mode_surfaces)
                contracted_index = {
                    mode: index for index, mode in enumerate(contracted_order)
                }
                active_pair_components = []
                contracted_pair_components = []
                for item in pair_items:
                    pair_surface = ReducedAnharmonicPathSurface.from_dict(item)
                    if not np.allclose(
                        pair_surface.path_coordinates, q_sample,
                        atol=1.0e-10, rtol=0.0,
                    ):
                        raise ValueError("n-mode pair surface does not match the path")
                    pair_key = tuple(sorted(map(int, pair_surface.active_modes)))
                    if pair_key in seen_pairs:
                        raise ValueError("duplicate n-mode pair surface")
                    seen_pairs.add(pair_key)
                    explicit = [mode for mode in pair_surface.active_modes
                                if int(mode) in explicit_modes]
                    contracted = [mode for mode in pair_surface.active_modes
                                  if int(mode) in one_mode_surfaces]
                    if len(explicit) == 0 and len(contracted) == 2:
                        first_mode, second_mode = map(int, pair_surface.active_modes)
                        contracted_pair_components.append((
                            contracted_index[first_mode],
                            contracted_index[second_mode],
                            pair_surface.coefficients_cm,
                            pair_surface.powers,
                            0,
                        ))
                        contracted_pairs.append([
                            first_mode + 1, second_mode + 1,
                        ])
                        continue
                    if len(explicit) != 1 or len(contracted) != 1:
                        raise ValueError(
                            "pair increment is outside the selected n-mode partition"
                        )
                    active_mode, contracted_mode = int(explicit[0]), int(contracted[0])
                    active_pair_components.append((
                        contracted_index[contracted_mode],
                        pair_surface.coefficients_cm,
                        pair_surface.powers,
                        explicit_modes.index(active_mode),
                        list(pair_surface.active_modes).index(active_mode),
                    ))
                    contracted_pairs.append([
                        active_mode + 1, contracted_mode + 1,
                    ])
                (effective_surface, sampled_scalar,
                 sampled_vectors, vscf_diagnostics) = (
                    contract_nmode_vscf_to_adaptive_surface(
                        [one_mode_surfaces[mode].coefficients_cm
                         for mode in contracted_order],
                        [one_mode_surfaces[mode].powers
                         for mode in contracted_order],
                        frequencies[:, contracted_order],
                        active_pair_components,
                        contracted_pair_components,
                        active_dimension=len(explicit_modes),
                        maximum_quanta=args.nmode_maximum_quanta,
                        minimum_effective_degree=args.nmode_effective_degree,
                        maximum_effective_degree=args.nmode_effective_maximum_degree,
                        effective_fit_tolerance_cm=(
                            args.nmode_effective_fit_tolerance_cm_1
                        ),
                        density_mixing=args.nmode_vscf_density_mixing,
                        convergence_tolerance=args.nmode_vscf_tolerance,
                        maximum_iterations=args.nmode_vscf_maximum_iterations,
                    )
                )
                effective_representation = effective_surface.to_dict()
                selected_occupations = harmonic_product_occupations(
                    len(explicit_modes), args.nmode_maximum_quanta
                )
                sampled_effective_matrices = adaptive_surface_oscillator_matrices(
                    effective_surface, selected_occupations
                )
                adaptive_anharmonic_matrices = PchipInterpolator(
                    q_sample, sampled_effective_matrices, axis=0,
                )(q_grid)
                onsite_correction = PchipInterpolator(
                    q_sample, sampled_scalar,
                )(q_grid)
                pair_contraction_maximum_error = float(
                    effective_surface.maximum_training_error
                )
                if not effective_surface.qualified:
                    raise RuntimeError(effective_surface.reason)
                vscf_maximum_iterations = int(np.max(vscf_diagnostics[:, 1]))
                sampled_means = np.einsum(
                    "pmi,ij,pmj->pm", sampled_vectors,
                    oscillator_position, sampled_vectors,
                )
                sampled_second_moments = np.einsum(
                    "pmi,ij,pmj->pm", sampled_vectors,
                    oscillator_position @ oscillator_position, sampled_vectors,
                )
                fine_means = PchipInterpolator(
                    q_sample, sampled_means, axis=0,
                )(q_grid)
                fine_variances = PchipInterpolator(
                    q_sample, sampled_second_moments - sampled_means**2, axis=0,
                )(q_grid)
                if np.any(fine_variances <= 0.0):
                    raise RuntimeError("VSCF contracted mode has nonpositive variance")
                overlap_frequencies = fine_frequencies.copy()
                overlap_centers = np.zeros(
                    (len(q_grid), fine_orientations.shape[1])
                )
                for local_mode, mode in enumerate(contracted_order):
                    overlap_frequencies[:, mode] = (
                        fine_frequencies[:, mode]
                        / (2.0 * fine_variances[:, local_mode])
                    )
                    shifts = fine_means[:, local_mode] * np.sqrt(
                        2.0 * KINETIC_CM / fine_frequencies[:, mode]
                    )
                    overlap_centers += (
                        fine_orientations[:, :, mode] * shifts[:, None]
                    )
            nmode_calculation = solve_channels(
                q_grid, electronic, fine_frequencies, fine_orientations,
                surface.active_modes,
                maximum_quanta=args.nmode_maximum_quanta,
                anharmonic_coefficients_cm=np.concatenate(
                    combined_coefficients, axis=1,
                ),
                anharmonic_powers=tuple(combined_powers),
                anharmonic_matrices_cm=adaptive_anharmonic_matrices,
                onsite_scalar_cm=onsite_correction,
                overlap_frequencies_cm=overlap_frequencies,
                overlap_centers=overlap_centers,
            )
            nmode_calculation.update({
                "explicit_pair_modes_one_based": (surface.active_modes + 1).tolist(),
                "contracted_one_mode_components_one_based": contracted_modes,
                "contracted_pair_components_one_based": contracted_pairs,
                "pair_contraction_maximum_fit_error_cm-1": (
                    pair_contraction_maximum_error
                ),
                "pair_contraction_fit_tolerance_cm-1": (
                    args.nmode_effective_fit_tolerance_cm_1
                ),
                "effective_surface_representation": effective_representation,
                "vscf_maximum_iterations": vscf_maximum_iterations,
                "vscf_density_mixing": args.nmode_vscf_density_mixing,
                "vscf_convergence_tolerance": args.nmode_vscf_tolerance,
                "vscf_iteration_limit": args.nmode_vscf_maximum_iterations,
                "maximum_absolute_onsite_correction_cm-1": float(
                    np.max(np.abs(onsite_correction))
                ),
                "maximum_overlap_center_norm_sqrt_amu_angstrom": float(
                    np.max(np.linalg.norm(overlap_centers, axis=1))
                ),
                "minimum_overlap_frequency_scale": float(np.min(
                    overlap_frequencies / fine_frequencies
                )),
            })
    result = {
        "schema": "matrix.lock.formic_acid_dimer_nonadiabatic_channels.v1",
        "isotopologue": "DCOOH-HCOOH",
        "model": "CCSD(T)-quality electronic path with transported harmonic or reduced anharmonic channels",
        "kinetic_coupling": "analytic Gaussian Duschinsky overlaps",
        "mode_selection": args.selection,
        "sampled_path_points": len(q_sample), "transverse_mode_count": frequencies.shape[1],
        "single_mode_sensitivity": mode_screen,
        "sensitivity_order_one_based": (sensitivity_order + 1).tolist(),
        "calculations": calculations,
        "anharmonic_calculations": anharmonic_calculations,
        "nmode_calculation": nmode_calculation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
