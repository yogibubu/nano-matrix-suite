"""Qualify an archived multichannel DVR and its two-dimensional geometry grid.

The published PES shared library is used only to reconstruct the TS normal
coordinates recorded by the source benchmark. No new PES optimization or fit
is performed. The source-specific atom ordering is an input-format adapter.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.interpolate import RectBivariateSpline

from matrix_chem import (
    PermutationInversionGridAction, derive_permutation_inversion_grid_action,
    permutation_inversion_from_point_symmetry,
)
from matrix_chem.geometry import MolecularGeometry
from matrix_chem.isotopes_table import get_default_isotope, get_isotope
from matrix_chem.symmetry import analyze_molecular_symmetry
from matrix_chem.topology.elements import atomic_number
from matrix_dvr.lam_metric import HARTREE_TO_MHZ, lam_rotation_surface_from_cartesian_grid
from matrix_rovib import (
    GeneralLAMCoordinate,
    LocalChannelDVR, LocalChannelDVRResult, LocalChannelFDComponents,
    coarsen_local_channel_components, contract_local_channel_field,
    contract_local_channel_rotation, reassemble_local_channel_metric,
    general_lam_surface, local_channel_geometric_accounting,
    refine_scalar_local_channel_components,
    solve_local_channel_dvr, solve_local_channel_rotational_block,
)
from matrix_smith import build_tunneling_coordinate_contract


PES_ATOM_ORDER = np.asarray((3, 7, 0, 5, 1, 8, 6, 4, 2))
PES_ARCHIVE_MASSES = np.asarray((12, 1.007825, 12, 1.007825, 12,
                                 1.007825, 1.007825, 15.9949, 15.9949))
BOHR_ANGSTROM = 0.529177210903
CM_TO_MHZ = 29979.2458


def read_xyz(path: Path):
    rows = [line.split() for line in path.read_text().splitlines()[2:]]
    return tuple(row[0] for row in rows), np.asarray(
        [[float(value) for value in row[1:4]] for row in rows], dtype=float,
    )


def pes_evaluator(library: Path):
    fn = ctypes.CDLL(str(library.resolve())).pes_eval_c
    fn.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ]
    order = np.asarray([3 * atom + axis for atom in PES_ATOM_ORDER for axis in range(3)])

    def evaluate(xyz, *, hessian=False):
        coordinates = np.asfortranarray(xyz[np.argsort(PES_ATOM_ORDER)].T / BOHR_ANGSTROM)
        energy = ctypes.c_double()
        gradient = np.zeros(27)
        packed = np.zeros(378)
        fn(coordinates, 0, ctypes.byref(energy), gradient, packed)
        result = energy.value
        if not hessian:
            return result
        fn(coordinates, 2, ctypes.byref(energy), gradient, packed)
        matrix = np.empty((27, 27))
        lower = np.tril_indices(27)
        matrix[lower] = packed
        matrix[(lower[1], lower[0])] = packed
        return result, matrix[np.ix_(order, order)]

    return evaluate


def qualify(
    source_dir: Path, library: Path, *, model_output: Path | None = None,
    geometry_output: Path | None = None, dms_path: Path | None = None,
) -> dict:
    atoms, saddle = read_xyz(source_dir / "transfer_ts.xyz")
    minimum_atoms, minimum = read_xyz(source_dir / "minimum.xyz")
    if atoms != minimum_atoms:
        raise ValueError("saddle and minimum use different atom orders")
    isotopes = [get_default_isotope(atomic_number(atom)) for atom in atoms]
    masses = np.asarray([isotope.mass for isotope in isotopes])
    labels = tuple(f"{atom}:{isotope.A}" for atom, isotope in zip(atoms, isotopes, strict=True))
    # Reconstruct the archived normal coordinates with the exact masses used
    # by their producer; retain canonical ORACLE isotope masses for the new
    # physical metric and PI action below.
    sqrt_masses = np.sqrt(np.repeat(PES_ARCHIVE_MASSES, 3))
    evaluate = pes_evaluator(library)
    _, hessian = evaluate(saddle, hessian=True)
    generators = []
    for axis in np.eye(3):
        generators.extend((np.tile(axis, (len(atoms), 1)).ravel() * sqrt_masses,
                           np.cross(np.tile(axis, (len(atoms), 1)), saddle).ravel() * sqrt_masses))
    vibration = null_space(np.stack(generators, axis=1).T)
    eigenvalues, eigenvectors = np.linalg.eigh(
        vibration.T @ (hessian / sqrt_masses[:, None] / sqrt_masses[None, :]) @ vibration,
    )
    modes = vibration @ eigenvectors
    if modes[:, 0] @ ((minimum - saddle).ravel() * sqrt_masses) < 0:
        modes[:, 0] *= -1
    source = json.loads((source_dir / "transverse_mode5_probe.json").read_text())
    with np.load(source_dir / "six_mode_local_states_n16_cap4_c16.npz") as archive:
        q = np.asarray(archive["q"])
        u = np.asarray(archive["u"])
        electronic = np.asarray(archive["electronic_hartree"])
        residual_zpe = np.asarray(archive["residual_harmonic_zpe_cm"])
        local_levels = np.asarray(archive["local_levels_cm"])
        active_ts_modes = np.asarray(archive["active_ts_modes"], dtype=int) - 1
        local_ground = local_levels[..., 0]
    source_q, source_u = np.asarray(source["q"]), np.asarray(source["u"])
    if (not np.array_equal(q, source_q[:len(q)]) or not np.array_equal(u, source_u)
            or electronic.shape != (len(q), len(u))):
        raise ValueError("multichannel archive and geometry probe grids disagree")
    records = np.asarray(source["records"], dtype=object).reshape(len(source_q), len(u))[:len(q)]
    positive = np.empty((len(q), len(u), len(atoms), 3))
    energy_error = 0.0
    worst_point = None
    for i, qi in enumerate(q):
        for j, uj in enumerate(u):
            row = records[i, j]
            if abs(row["q"] - qi) > 1e-10 or abs(row["u"] - uj) > 1e-10:
                raise ValueError("geometry probe record order disagrees with channel grid")
            bath = np.asarray(row["bath_coordinates"])
            xyz = saddle + ((modes[:, 0] * qi + modes[:, 1:] @ bath) / sqrt_masses).reshape(len(atoms), 3)
            positive[i, j] = xyz
            difference = abs(evaluate(xyz) - row["energy_hartree"])
            if difference > energy_error:
                energy_error, worst_point = difference, (float(qi), float(uj))
    if energy_error > 1e-8:
        raise ValueError(f"reconstructed grid PES error {energy_error:.6g} Hartree at {worst_point}")
    geometry = MolecularGeometry(atoms, saddle)
    symmetry = analyze_molecular_symmetry(
        geometry, distance_tolerance=1e-5, inertia_tolerance=1e-5, max_rotation_order=6,
    )
    contract = permutation_inversion_from_point_symmetry(geometry, symmetry, nuclear_labels=labels)
    center_u = int(np.argmin(np.abs(u)))
    tangent = positive[1, center_u] - saddle
    norm = float(np.sum(masses[:, None] * tangent**2))
    partners = []
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation) - 1
        rotation = np.asarray(operation.rotation)
        transformed = positive[:, :, permutation] @ rotation.T
        parity = float(np.sum(masses[:, None] * tangent * (transformed[1, center_u] - saddle)) / norm)
        if parity < -0.5 and np.max(np.abs(transformed[0] - positive[0])) < 2e-4:
            partners.append((operation.label, transformed))
    if not partners:
        raise ValueError("ORACLE finds no operation that reverses transfer and preserves the transverse coordinate")
    disagreement = max(float(np.max(np.abs(value - partners[0][1]))) for _, value in partners)
    if disagreement > 2e-4:
        raise ValueError("different symmetry operations produce inequivalent partner grids")
    xyz = np.concatenate((partners[0][1][1:][::-1], positive), axis=0)
    q_full = np.concatenate((-q[1:][::-1], q))
    cartesian_actions = {}
    cartesian_basis = np.eye(3 * len(atoms)).reshape((3 * len(atoms), len(atoms), 3))
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation) - 1
        transformed_basis = cartesian_basis[:, permutation] @ np.asarray(operation.rotation).T
        cartesian_actions[operation.label] = transformed_basis.reshape((3 * len(atoms), -1)).T
    qim_contract = build_tunneling_coordinate_contract(
        hessian,
        PES_ARCHIVE_MASSES,
        q_full,
        periodic=False,
        label="proton_transfer_Qim",
        oracle_point_group=symmetry.point_group,
        oracle_symmetry_actions=cartesian_actions,
    )
    source_direction = modes[:, 0] / sqrt_masses
    source_direction /= np.sqrt(np.dot(
        source_direction * np.repeat(PES_ARCHIVE_MASSES, 3), source_direction,
    ))
    qim_direction_overlap = abs(float(np.dot(
        np.asarray(qim_contract.cartesian_direction)
        * np.asarray(qim_contract.cartesian_masses),
        source_direction,
    )))
    if 1.0 - qim_direction_overlap > 1.0e-10:
        raise ValueError("automatic SMITH Qim direction disagrees with the archived saddle mode")
    atom_participation = np.sum(
        np.asarray(qim_contract.cartesian_direction).reshape((-1, 3)) ** 2
        * PES_ARCHIVE_MASSES[:, None],
        axis=1,
    )
    transferred_atom = int(np.argmax(atom_participation))
    if atomic_number(atoms[transferred_atom]) != 1:
        raise ValueError("dominant Qim displacement is not carried by a hydrogen atom")
    deuterium = get_isotope(1, 2)
    if deuterium is None:
        raise ValueError("ORACLE isotope table does not contain deuterium")
    deuterated_masses = PES_ARCHIVE_MASSES.copy()
    deuterated_masses[transferred_atom] = deuterium.mass
    deuterated_qim_contract = build_tunneling_coordinate_contract(
        hessian,
        deuterated_masses,
        q_full,
        periodic=False,
        label="proton_transfer_Qim_D",
        oracle_point_group=symmetry.point_group,
        oracle_symmetry_actions=cartesian_actions,
    )
    outer_tangents = (
        np.gradient(xyz, q_full, axis=0, edge_order=2),
        np.gradient(xyz, u, axis=1, edge_order=2),
    )
    weighted_inner = (
        modes[:, active_ts_modes]
        * np.sqrt(np.repeat(masses / PES_ARCHIVE_MASSES, 3))[:, None]
    )
    weighted_inner /= np.linalg.norm(weighted_inner, axis=0, keepdims=True)
    cross_metric = []
    for tangent in outer_tangents:
        weighted = tangent.reshape(tangent.shape[:2] + (27,)) * np.sqrt(
            np.repeat(masses, 3)
        )
        weighted /= np.maximum(np.linalg.norm(weighted, axis=-1, keepdims=True), 1e-300)
        cross_metric.append(np.einsum("...x,xm->...m", weighted, weighted_inner))
    outer_local_metric_cross_max = float(max(np.max(np.abs(value)) for value in cross_metric))
    action = derive_permutation_inversion_grid_action(contract, xyz.reshape(-1, len(atoms), 3), masses)
    if geometry_output is not None:
        geometry_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            geometry_output, atoms=np.asarray(atoms), q=q_full, u=u, xyz_angstrom=xyz,
            nuclear_masses_amu=masses,
            pi_targets=np.asarray(action.targets, dtype=int),
            pi_compensating_rotations=np.asarray(action.compensating_rotations),
        )
    scalar_positive = ((electronic - electronic.min()) * HARTREE_TO_MHZ
                       + (residual_zpe + local_ground) * CM_TO_MHZ)
    scalar = np.concatenate((scalar_positive[1:][::-1], scalar_positive))
    cartesian_surface = lam_rotation_surface_from_cartesian_grid(
        (q_full, u), scalar, masses, xyz, periodic=(False, False),
        permutation_inversion_contract=contract,
    )
    # Route the geometry-derived ORACLE/SMITH fields through the general LOCK
    # product-DVR contract used for arbitrary nonperiodic LAM coordinates.
    surface = general_lam_surface(
        (
            GeneralLAMCoordinate(
                "proton_transfer", tuple(float(value) for value in q_full), False,
                "minimum_energy_path",
            ),
            GeneralLAMCoordinate(
                "transverse_relaxation", tuple(float(value) for value in u), False,
                "orthogonal_relaxation",
            ),
        ),
        potential_MHz=cartesian_surface.potential_MHz,
        F_MHz=cartesian_surface.F_MHz,
        rho=cartesian_surface.rho,
        R_MHz=cartesian_surface.R_MHz,
        dipole_au=cartesian_surface.dipole_au,
        geometric_potential_MHz=cartesian_surface.geometric_potential_MHz,
        spin_tensor_surfaces_MHz=cartesian_surface.spin_tensor_surfaces_MHz,
        permutation_inversion_symmetry=cartesian_surface.permutation_inversion_symmetry,
        metadata=cartesian_surface.metadata,
    )
    general_surface_error = max(
        float(np.max(np.abs(getattr(surface, name) - getattr(cartesian_surface, name))))
        for name in ("potential_MHz", "F_MHz", "rho", "R_MHz", "geometric_potential_MHz")
    )
    if general_surface_error != 0.0:
        raise ValueError("general LAM contract changed a geometry-derived surface")
    frame_action = PermutationInversionGridAction.from_dict(surface.metadata["oracle_pi_grid_action"])
    potential_error = frame_action.validate_scalar_field(surface.potential_MHz)
    F = np.asarray(surface.F_MHz).reshape((-1, 2, 2))
    rho = np.asarray(surface.rho).reshape((-1, 3, 2))
    R = np.asarray(surface.R_MHz).reshape((-1, 3, 3))
    geometric = np.asarray(surface.geometric_potential_MHz).reshape(-1)
    q_points = np.repeat(q_full, len(u))
    u_points = np.tile(u, len(q_full))
    covariance = {"F_MHz": 0.0, "rho": 0.0, "R_MHz": 0.0,
                  "geometric_potential_MHz": 0.0}
    for g, targets in enumerate(action.targets):
        reversed_q = np.allclose(q_points[targets], -q_points, atol=1e-10, rtol=0)
        fixed_q = np.allclose(q_points[targets], q_points, atol=1e-10, rtol=0)
        if not (reversed_q or fixed_q) or not np.allclose(u_points[targets], u_points, atol=1e-10, rtol=0):
            raise ValueError("PI operation does not act as a certified grid-axis reflection")
        signs = np.diag((-1.0 if reversed_q and not fixed_q else 1.0, 1.0))
        rotations = action.compensating_rotations[g]
        expected_F = np.einsum("ab,qbc,cd->qad", signs, F, signs)
        expected_rho = np.einsum("qai,qab,bc->qic", rotations, rho, signs)
        expected_R = np.einsum("qai,qab,qbj->qij", rotations, R, rotations)
        for name, actual, expected in (
            ("F_MHz", F[targets], expected_F),
            ("rho", rho[targets], expected_rho),
            ("R_MHz", R[targets], expected_R),
            ("geometric_potential_MHz", geometric[targets], geometric),
        ):
            covariance[name] = max(covariance[name], float(np.max(np.abs(actual - expected))))
    scales = {"F_MHz": np.max(np.abs(F)), "rho": np.max(np.abs(rho)),
              "R_MHz": np.max(np.abs(R)),
              "geometric_potential_MHz": np.max(np.abs(geometric))}
    relative_covariance = {name: value / max(float(scales[name]), 1e-12)
                           for name, value in covariance.items()}
    if max(relative_covariance.values()) > 1e-4:
        raise ValueError(f"two-dimensional geometry metric violates PI covariance: {relative_covariance}")
    matrix_path = source_dir / "six_mode_c16_vpt2_protocol.npz"
    manifest_path = source_dir / "six_mode_c16_vpt2_protocol.json"
    model = LocalChannelDVR.from_archive(matrix_path, manifest_path)
    if model.grid_shape != (len(q_full) - 2, len(u) - 2):
        raise ValueError("channel Hamiltonian and Cartesian grid interiors disagree")
    components = model.finite_difference_components(
        (float(q[1] - q[0]), float(u[1] - u[0])),
        kinetic_coefficient_cm=16.857629206, order=4,
    )
    local_reference = ((electronic - electronic.min())[..., None] * 219474.6313705
                       + residual_zpe[..., None] + local_levels)
    local_reference = np.concatenate((local_reference[1:][::-1], local_reference), axis=0)
    local_error = float(np.max(np.abs(
        components.local_energies_cm - local_reference[1:-1, 1:-1, :model.channels],
    )))
    if local_error > 1e-7:
        raise ValueError("recovered channel energies disagree with the original local states")
    solved = solve_local_channel_dvr(model, state_count=4)
    archive_result = json.loads((source_dir / "six_mode_multichannel_2d_c16_order4.json").read_text())
    level_error = float(np.max(np.abs(solved.energies_cm - archive_result["levels_cm"])))
    if level_error > 1e-5 or np.max(solved.residual_norms_cm) > 1e-5:
        raise ValueError("LOCK sparse channel eigensystem differs from its source archive")
    constant_metric = np.zeros_like(surface.F_MHz)
    constant_metric[..., 0, 0] = 16.857629206 * CM_TO_MHZ
    constant_metric[..., 1, 1] = 16.857629206 * CM_TO_MHZ
    order2 = reassemble_local_channel_metric(components, (q_full, u), constant_metric)
    order2_result = solve_local_channel_dvr(order2, state_count=4)
    order2_reference = json.loads(
        (source_dir / "six_mode_multichannel_2d_c16_order2.json").read_text()
    )
    order2_error = float(np.max(np.abs(
        order2_result.energies_cm - order2_reference["levels_cm"]
    )))
    if order2_error > 1e-5 or np.max(order2_result.residual_norms_cm) > 1e-5:
        raise ValueError("constant-metric reassembly does not reproduce source order-2 DVR")
    channel_convergence = []
    for count in (1, 4, 8, model.channels):
        subset = LocalChannelFDComponents(
            components.local_energies_cm[..., :count],
            components.q_link_overlaps[..., :count, :count],
            components.u_link_overlaps[..., :count, :count],
        )
        constant_subset = solve_local_channel_dvr(reassemble_local_channel_metric(
            subset, (q_full, u), constant_metric,
        ), state_count=2)
        source_subset = json.loads((source_dir / f"six_mode_multichannel_2d_c{count}_order2.json").read_text())
        source_error = float(np.max(np.abs(
            constant_subset.energies_cm - source_subset["levels_cm"][:2]
        )))
        if source_error > 1e-5:
            raise ValueError(f"the first {count} local channels do not reproduce their source archive")
        variable_subset = solve_local_channel_dvr(reassemble_local_channel_metric(
            subset, (q_full, u), surface.F_MHz,
            geometric_potential_MHz=surface.geometric_potential_MHz,
        ), state_count=2)
        channel_convergence.append({
            "channels": count,
            "constant_metric_max_source_error_cm": source_error,
            "qim_constant_metric_ground_cm": float(constant_subset.energies_cm[0]),
            "qim_constant_metric_splitting_cm": float(
                constant_subset.energies_cm[1] - constant_subset.energies_cm[0]),
            "variable_metric_ground_cm": float(variable_subset.energies_cm[0]),
            "variable_metric_splitting_cm": float(
                variable_subset.energies_cm[1] - variable_subset.energies_cm[0]),
        })
    full_metric = reassemble_local_channel_metric(
        components, (q_full, u), surface.F_MHz,
        geometric_potential_MHz=surface.geometric_potential_MHz,
    )
    full_metric_result = solve_local_channel_dvr(full_metric, state_count=4)
    geometric_accounting = local_channel_geometric_accounting(
        components, (q_full, u), surface.F_MHz,
        geometric_potential_MHz=surface.geometric_potential_MHz,
    )
    if np.max(full_metric_result.residual_norms_cm) > 1e-5:
        raise ValueError("full-metric channel DVR eigensystem has an excessive residual")
    grid_convergence = []
    for stride in (4, 2):
        coarse_components = coarsen_local_channel_components(components, stride)
        coarse_model = reassemble_local_channel_metric(
            coarse_components, (q_full[::stride], u[::stride]),
            surface.F_MHz[::stride, ::stride],
            geometric_potential_MHz=surface.geometric_potential_MHz[::stride, ::stride],
        )
        coarse_result = solve_local_channel_dvr(coarse_model, state_count=2)
        grid_convergence.append({
            "stride": stride,
            "full_grid_shape": [len(q_full[::stride]), len(u[::stride])],
            "splitting_cm": float(coarse_result.energies_cm[1] - coarse_result.energies_cm[0]),
            "maximum_residual_cm": float(np.max(coarse_result.residual_norms_cm)),
        })
    grid_convergence.append({
        "stride": 1,
        "full_grid_shape": [len(q_full), len(u)],
        "splitting_cm": float(full_metric_result.energies_cm[1] - full_metric_result.energies_cm[0]),
        "maximum_residual_cm": float(np.max(full_metric_result.residual_norms_cm[:2])),
    })
    scalar_components = LocalChannelFDComponents(
        components.local_energies_cm[..., :1],
        components.q_link_overlaps[..., :1, :1],
        components.u_link_overlaps[..., :1, :1],
    )

    def interpolate_field(field: np.ndarray, qtarget: np.ndarray, utarget: np.ndarray) -> np.ndarray:
        values = np.asarray(field)
        result = np.empty((len(qtarget), len(utarget)) + values.shape[2:])
        for index in np.ndindex(values.shape[2:]):
            result[(slice(None), slice(None)) + index] = RectBivariateSpline(
                q_full, u, values[(slice(None), slice(None)) + index], kx=3, ky=3, s=0,
            )(qtarget, utarget, grid=True)
        return result

    scalar_refinement = []
    for factor in (1, 2, 4, 8):
        if factor == 1:
            refined_components, refined_coordinates = scalar_components, (q_full, u)
        else:
            refined_components, refined_coordinates = refine_scalar_local_channel_components(
                scalar_components, (q_full, u), factor,
            )
        refined_metric = interpolate_field(
            surface.F_MHz, refined_coordinates[0], refined_coordinates[1],
        )
        refined_geometric = interpolate_field(
            surface.geometric_potential_MHz, refined_coordinates[0], refined_coordinates[1],
        )
        refined_result = solve_local_channel_dvr(reassemble_local_channel_metric(
            refined_components, refined_coordinates, refined_metric,
            geometric_potential_MHz=refined_geometric,
        ), state_count=2)
        scalar_refinement.append({
            "factor": factor,
            "full_grid_shape": [len(refined_coordinates[0]), len(refined_coordinates[1])],
            "splitting_cm": float(refined_result.energies_cm[1] - refined_result.energies_cm[0]),
            "maximum_residual_cm": float(np.max(refined_result.residual_norms_cm)),
        })
    y2, y4, y8 = (row["splitting_cm"] for row in scalar_refinement[-3:])
    refinement_order = float(np.log2((y2 - y4) / (y4 - y8)))
    refinement_limit = float(y8 + (y8 - y4) / (2.0**refinement_order - 1.0))
    scalar_extrapolation = {
        "method": "three-grid Richardson estimate from factors 2, 4, and 8",
        "observed_order": refinement_order,
        "limit_cm": refinement_limit,
        "last_grid_error_estimate_cm": abs(refinement_limit - y8),
    }
    diagonal_metric = surface.F_MHz.copy()
    diagonal_metric[..., 0, 1] = 0.0
    diagonal_metric[..., 1, 0] = 0.0
    diagonal_result = solve_local_channel_dvr(reassemble_local_channel_metric(
        components, (q_full, u), diagonal_metric,
        geometric_potential_MHz=surface.geometric_potential_MHz,
    ), state_count=2)
    no_geometric_result = solve_local_channel_dvr(reassemble_local_channel_metric(
        components, (q_full, u), surface.F_MHz,
    ), state_count=2)
    # An arbitrary local phase change of every channel is a basis change.
    # Exact agreement checks that both axial and mixed kinetic terms retain
    # the transport encoded by the overlap matrices.
    phases = np.exp(1j * np.random.default_rng(20261017).uniform(
        -np.pi, np.pi, size=components.local_energies_cm.shape,
    ))
    gauge_components = LocalChannelFDComponents(
        components.local_energies_cm,
        phases[:-1, :, :, None].conj() * components.q_link_overlaps * phases[1:, :, None, :],
        phases[:, :-1, :, None].conj() * components.u_link_overlaps * phases[:, 1:, None, :],
    )
    gauge_result = solve_local_channel_dvr(reassemble_local_channel_metric(
        gauge_components, (q_full, u), surface.F_MHz,
        geometric_potential_MHz=surface.geometric_potential_MHz,
    ), state_count=2)
    gauge_level_error = float(np.max(np.abs(
        gauge_result.energies_cm - full_metric_result.energies_cm[:2]
    )))
    if gauge_level_error > 1e-5:
        raise ValueError("multichannel metric reassembly depends on arbitrary local channel phases")
    induced_linear, induced_quadratic = contract_local_channel_rotation(
        components, (q_full, u), full_metric_result,
        surface.F_MHz, surface.rho, surface.R_MHz,
    )
    induced_j0 = solve_local_channel_rotational_block(
        full_metric_result, induced_linear, induced_quadratic, 0,
    )
    induced_j0_error = float(np.max(np.abs(
        induced_j0 - full_metric_result.energies_MHz
    )))
    induced_j1 = solve_local_channel_rotational_block(
        full_metric_result, induced_linear, induced_quadratic, 1,
    )
    gauge_linear, gauge_quadratic = contract_local_channel_rotation(
        gauge_components, (q_full, u), gauge_result,
        surface.F_MHz, surface.rho, surface.R_MHz,
    )
    original_two = LocalChannelDVRResult(
        full_metric_result.energies_cm[:2], full_metric_result.vectors[:, :2],
        full_metric_result.residual_norms_cm[:2],
    )
    original_two_linear, original_two_quadratic = contract_local_channel_rotation(
        components, (q_full, u), original_two,
        surface.F_MHz, surface.rho, surface.R_MHz,
    )
    j1_gauge_error = float(np.max(np.abs(
        solve_local_channel_rotational_block(gauge_result, gauge_linear, gauge_quadratic, 1)
        - solve_local_channel_rotational_block(
            original_two, original_two_linear, original_two_quadratic, 1,
        )
    )))
    if j1_gauge_error > 1e-3:
        raise ValueError("contracted rotation depends on arbitrary local channel phases")
    # Bowman Qim production model: Qim and the retained real TS coordinate are
    # rectilinear mass-scaled saddle normal modes.  All remaining coordinates
    # relax in the potential, but their displacement must not be folded into
    # an induced path-length mass.  Consistently with the Qim approximation,
    # vibrational-angular-momentum terms are omitted.  Rotation therefore
    # enters through the geometry-dependent inverse inertia tensor only.
    contracted_R = contract_local_channel_field(
        model, solved, surface.R_MHz[1:-1, 1:-1],
    )
    tensor_hermiticity = float(np.max(np.abs(
        contracted_R - contracted_R.conj().swapaxes(0, 1)
    )))
    if tensor_hermiticity > 1e-7:
        raise ValueError("contracted rotational tensor is not Hermitian in vibrational states")
    linear = np.zeros((3, len(solved.energies_cm), len(solved.energies_cm)))
    quadratic = contracted_R.transpose(2, 3, 0, 1)
    j0 = solve_local_channel_rotational_block(solved, linear, quadratic, 0)
    j0_error = float(np.max(np.abs(j0 - solved.energies_MHz)))
    if j0_error > 1e-6:
        raise ValueError("Qim contracted rotation does not recover its J=0 levels")
    j1 = solve_local_channel_rotational_block(solved, linear, quadratic, 1)
    contracted_dipole = None
    dipole_hermiticity = None
    if dms_path is not None:
        with np.load(dms_path) as dms:
            if (not np.allclose(dms["q"], q_full, atol=1e-12)
                    or not np.allclose(dms["u"], u, atol=1e-12)):
                raise ValueError("DMS and contracted DVR use different coordinate grids")
            contracted_dipole = contract_local_channel_field(
                model, solved, np.asarray(dms["dipole_debye"])[1:-1, 1:-1],
            )
        dipole_hermiticity = float(np.max(np.abs(
            contracted_dipole - contracted_dipole.conj().swapaxes(0, 1)
        )))
        if dipole_hermiticity > 1e-9:
            raise ValueError("contracted dipole is not Hermitian in vibrational states")
    if model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            energies_MHz=solved.energies_MHz,
            linear_MHz=linear,
            quadratic_MHz=quadratic,
            source_grid_shape=np.asarray((len(q_full), len(u)), dtype=int),
            channel_count=np.asarray(model.channels, dtype=int),
            kinetic_model=np.asarray("rectilinear saddle normal coordinates; constant mass"),
            vam_treatment=np.asarray("omitted in Bowman Qim approximation"),
        )
        if contracted_dipole is not None:
            payload["dipole_D"] = contracted_dipole
        np.savez_compressed(model_output, **payload)
    return {
        "source": str(source_dir), "source_pes": json.loads((source_dir / "metadata.json").read_text())["source"],
        "positive_grid_shape": [len(q), len(u)],
        "full_grid_shape": [len(q_full), len(u)],
        "channel_grid_shape": list(model.grid_shape), "channels": model.channels,
        "hamiltonian_dimension": model.dimension,
        "hamiltonian_nonzeros": model.hamiltonian_cm.nnz,
        "reconstructed_pes_max_energy_error_hartree": energy_error,
        "oracle_point_group": symmetry.point_group,
        "partner_operations": [name for name, _ in partners],
        "partner_max_disagreement_angstrom": disagreement,
        "pi_group_order": contract.order,
        "pi_grid_max_rmsd_angstrom": action.maximum_rmsd_angstrom,
        "potential_symmetry_error_MHz": potential_error,
        "tensor_covariance_max_absolute_errors": covariance,
        "tensor_covariance_max_relative_errors": relative_covariance,
        "general_lam_coordinate_kinds": list(surface.metadata["coordinate_kinds"]),
        "general_lam_surface_roundtrip_max_error": general_surface_error,
        "rotational_tensor_min_eigenvalue_MHz": float(np.min(np.linalg.eigvalsh(surface.R_MHz))),
        "maximum_lam_metric_cross_fraction": float(np.max(
            np.abs(F[:, 0, 1]) / np.sqrt(F[:, 0, 0] * F[:, 1, 1]))),
        "outer_local_metric_cross_max": outer_local_metric_cross_max,
        "metric_consistent_local_contraction": outer_local_metric_cross_max < 1e-8,
        "levels_cm": solved.energies_cm.tolist(),
        "splitting_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
        "production_kinetic_model": (
            "Bowman Qim: rectilinear mass-scaled saddle normal coordinates; "
            "orthogonal modes relaxed in the potential; constant kinetic mass"
        ),
        "production_vam_treatment": "omitted",
        "smith_qim_contract": qim_contract.to_dict(),
        "smith_qim_source_direction_overlap": qim_direction_overlap,
        "smith_qim_isotopologue_diagnostic": {
            "substituted_atom_index_zero_based": transferred_atom,
            "substitution": "1H->2H",
            "parent_imaginary_curvature": qim_contract.imaginary_curvature,
            "deuterated_imaginary_curvature": deuterated_qim_contract.imaginary_curvature,
            "curvature_ratio_D_over_H": (
                deuterated_qim_contract.imaginary_curvature
                / qim_contract.imaginary_curvature
            ),
            "coordinate_rebuilt": True,
        },
        "level_max_difference_from_source_cm": level_error,
        "constant_metric_order2_level_max_difference_from_source_cm": order2_error,
        "channel_count_diagnostic": channel_convergence,
        "induced_metric_grid_stride_diagnostic": grid_convergence,
        "induced_metric_scalar_geodesic_refinement": scalar_refinement,
        "induced_metric_scalar_geodesic_extrapolation": scalar_extrapolation,
        "full_metric_reassembly_levels_cm": full_metric_result.energies_cm.tolist(),
        "full_metric_reassembly_splitting_cm": float(
            full_metric_result.energies_cm[1] - full_metric_result.energies_cm[0]),
        "full_metric_reassembly_residual_norms_cm": full_metric_result.residual_norms_cm.tolist(),
        "full_metric_reassembly_nonzeros": full_metric.hamiltonian_cm.nnz,
        "born_huang_transport_included_once": geometric_accounting.nonadiabatic_transport_included,
        "born_huang_minimum_eigenvalue_MHz": (
            geometric_accounting.minimum_born_huang_eigenvalue_MHz),
        "born_huang_maximum_diagonal_MHz": float(np.max(np.real(np.diagonal(
            geometric_accounting.born_huang_MHz, axis1=-2, axis2=-1)))),
        "geometric_scalar_accounting": "target minus source; no duplicate Born-Huang addition",
        "full_metric_local_phase_gauge_level_error_cm": gauge_level_error,
        "diagonal_metric_reassembly_splitting_cm": float(
            diagonal_result.energies_cm[1] - diagonal_result.energies_cm[0]),
        "no_geometric_scalar_reassembly_splitting_cm": float(
            no_geometric_result.energies_cm[1] - no_geometric_result.energies_cm[0]),
        "contracted_J0_max_difference_MHz": j0_error,
        "contracted_J1_lowest_levels_above_J0_ground_MHz": (
            j1[:6] - j0[0]).tolist(),
        "contracted_linear_rotation_max_MHz": float(np.max(np.abs(linear))),
        "induced_metric_contracted_J0_max_difference_MHz": induced_j0_error,
        "induced_metric_contracted_J1_lowest_levels_above_J0_ground_MHz": (
            induced_j1[:6] - induced_j0[0]).tolist(),
        "induced_metric_contracted_linear_rotation_max_MHz": float(
            np.max(np.abs(induced_linear))
        ),
        "induced_metric_contracted_J1_local_phase_gauge_max_error_MHz": j1_gauge_error,
        "eigenpair_residual_norms_cm": solved.residual_norms_cm.tolist(),
        "recovered_local_energies_max_error_cm": local_error,
        "nearest_q_link_max_singular_value": float(np.max(np.linalg.svd(
            components.q_link_overlaps, compute_uv=False))),
        "nearest_u_link_max_singular_value": float(np.max(np.linalg.svd(
            components.u_link_overlaps, compute_uv=False))),
        "contracted_rotational_tensor_hermiticity_error_MHz": tensor_hermiticity,
        "first_doublet_rotational_principal_values_MHz": [
            np.linalg.eigvalsh(contracted_R[index, index].real).tolist()
            for index in (0, 1)
        ],
        "first_doublet_offdiagonal_rotational_tensor_max_MHz": float(
            np.max(np.abs(contracted_R[0, 1]))),
        "contracted_dipole_hermiticity_error_D": dipole_hermiticity,
        "contracted_dipole_max_D": (
            None if contracted_dipole is None else float(np.max(np.abs(contracted_dipole)))
        ),
        "scope": (
            "Bowman Qim constant-mass multichannel Hamiltonian is the production model; "
            "the induced relaxed-manifold metric is retained only as a reaction-path "
            "diagnostic; the physical catalog uses the general local-channel API"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("pes_library", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--geometry-output", type=Path)
    parser.add_argument("--dms", type=Path)
    args = parser.parse_args()
    result = qualify(
        args.source_dir, args.pes_library, model_output=args.model_output,
        geometry_output=args.geometry_output, dms_path=args.dms,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
