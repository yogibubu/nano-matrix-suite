"""Fit H2O2 ZAFF from acquired QM energies/gradients and calculate GVPT2 bands."""

from __future__ import annotations

import json
from glob import glob
from itertools import combinations_with_replacement
from math import sin, sqrt
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages/matrix-architect/src"))
sys.path.insert(0, str(ROOT / "packages/matrix-chem/src"))
sys.path.insert(0, str(ROOT / "packages/matrix-gaussian/src"))
sys.path.insert(0, str(ROOT / "packages/matrix-trinity/src"))

from matrix_architect import (  # noqa: E402
    fit_native_sparse_refinement, fit_zaff_reflection_symmetric_torsion,
    native_zaff_value_gradient, select_native_support,
)
from matrix_architect.mm3_morse import load_mm3_morse_catalog  # noqa: E402
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components  # noqa: E402
from matrix_gaussian import read_gaussian_fchk_point_result  # noqa: E402
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM  # noqa: E402
from matrix_trinity import SonicVPT2Input, solve_sonic_gvpt2  # noqa: E402
from benchmarks.trinity_esalci_h2o2_b3lyp.compare import h2o2_chart  # noqa: E402
from tools.benchmarks.architect_zaff_h2o2_hierarchy import (  # noqa: E402
    HARTREE_TO_WAVENUMBER,
    inverse_coordinate_series,
    native_displacement,
    nonbonded_taylor,
    q_polynomial_tensors,
    quartic_value_gradient,
)

POINTS = Path("/tmp/architect_h2o2_real_fit_20261014_truecoords")
WIDE_POINTS = Path("/tmp/architect_h2o2_real_fit_20261014_wide")
SCAN = ROOT / "tests/fixtures/pdvci_h2o2_torsion_scan_g16.npz"
SCAN_META = ROOT / "tests/fixtures/trinity_h2o2_torsion_scan_g16.json"
DATA = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp"
CHARGES = ROOT / "data/lcb26/enriched/PCS2/hydrogen_peroxide.cm5_mayer.json"
OUTPUT = ROOT / "docs/reports/architect_zaff_h2o2_real_fit_20261014.json"
BOHR_TO_ANGSTROM = 0.529177210903
KINDS = ("inverse_distance",) * 3 + ("cosine",) * 2 + ("sine",)


def native_monomial_value_gradient(x, reference, transform, powers):
    return native_zaff_value_gradient(x, reference, transform, powers, KINDS)


def _nonbonded(xyz_bohr: np.ndarray, charges: np.ndarray):
    return nonbonded_cartesian_hessian_components(
        xyz_bohr, (8, 8, 1, 1), ((0, 1), (0, 2), (1, 3)),
        charges=charges, charge_source="LCB26_PBE0_CM5_FROZEN",
        electrostatic=True, uff_vdw=True,
        vdw_model="damped_exppe_from_uff", vdw_damping_scale=0.8,
        vdw_damping_exponent=24, one_four_scale=1.0,
        electrostatic_model="gaussian_erf_all_pairs",
        topology_scaling="collective_all_pairs",
    )


def _qm_point(path: Path, input_xyz_angstrom: np.ndarray) -> tuple[float, np.ndarray]:
    data = read_gaussian_fchk_point_result(path)
    if tuple(data.atomic_numbers) != (8, 8, 1, 1):
        raise ValueError(f"unexpected atoms at {path}")
    observed = np.asarray(data.cartesian_coordinates_bohr).reshape(4, 3) * BOHR_TO_ANGSTROM
    source = input_xyz_angstrom - input_xyz_angstrom.mean(axis=0)
    target = observed - observed.mean(axis=0)
    u, _, vt = np.linalg.svd(source.T @ target)
    rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
    if np.max(np.abs(source @ rotation - target)) > 2.0e-7:
        raise ValueError(f"QM orientation does not match input at {path}")
    transform = np.kron(np.eye(4), rotation.T)
    gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
    return float(data.total_energy_hartree), gradient


def _primitive_coordinates(xyz_bohr: np.ndarray) -> np.ndarray:
    oo = xyz_bohr[1] - xyz_bohr[0]
    ex = oo / np.linalg.norm(oo)
    oh1 = xyz_bohr[2] - xyz_bohr[0]
    oh2 = xyz_bohr[3] - xyz_bohr[1]
    ey = oh1 - (oh1 @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    transverse2 = oh2 - (oh2 @ ex) * ex
    return np.asarray((
        np.linalg.norm(oh1), np.linalg.norm(oh2), np.linalg.norm(oo),
        np.arccos(np.clip(oh1 @ ex / np.linalg.norm(oh1), -1.0, 1.0)),
        np.arccos(np.clip(-oh2 @ ex / np.linalg.norm(oh2), -1.0, 1.0)),
        np.arctan2(transverse2 @ ez, transverse2 @ ey),
    ))


def _cached_points(reference: np.ndarray, transform: np.ndarray,
                   cartesian) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]:
    result = []
    inverse_transform = np.linalg.inv(transform)
    for path in glob(str(DATA / "analytic_point_cache" / "*.npz")):
        with np.load(path) as saved:
            xyz_angstrom = np.asarray(saved["xyz"], dtype=float)
            energy = float(saved["energy"])
            gradient = np.asarray(saved["gradient"], dtype=float).reshape(4, 3)
        x = _primitive_coordinates(xyz_angstrom / BOHR_TO_ANGSTROM) - reference
        x[5] = np.arctan2(np.sin(x[5]), np.cos(x[5]))
        q = inverse_transform @ x
        source = cartesian(q).reshape(4, 3) * BOHR_TO_ANGSTROM
        left = source - source.mean(axis=0)
        right = xyz_angstrom - xyz_angstrom.mean(axis=0)
        u, _, vt = np.linalg.svd(left.T @ right)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(np.abs(left @ rotation - right)) > 2.0e-4:
            raise ValueError(f"cached point geometry differs from ESALC chart: {path}")
        gradient_model = (gradient @ rotation.T).reshape(-1)
        result.append((q, energy, gradient_model, xyz_angstrom))
    return result


def run() -> dict[str, object]:
    metadata = json.loads((POINTS / "points.json").read_text())
    points = metadata["points"]
    if len(points) != 85:
        raise ValueError("expected 84 displaced QM points plus the reference")
    reference_record = json.loads((DATA / "comparison_single_mode.json").read_text())
    reference_xyz = np.asarray(reference_record["optimized_geometry_angstrom"], dtype=float)
    geometry, _, _ = h2o2_chart(reference_xyz)
    reference = np.asarray(reference_record["reference_internals_bohr_rad"], dtype=float)
    sonic = np.asarray(
        reference_record["esalci_acquisition"]["sonic_displacements_per_dimensionless_mode"]
    )
    primitive_from_sonic = np.eye(6)
    primitive_from_sonic[:2, :2] = np.asarray(((1, 1), (1, -1))) / sqrt(2)
    primitive_from_sonic[3:5, 3:5] = primitive_from_sonic[:2, :2]
    transform = primitive_from_sonic @ sonic

    def cartesian(q: np.ndarray) -> np.ndarray:
        return np.asarray(geometry(sonic @ q), dtype=float).reshape(-1)

    def jacobian(q: np.ndarray) -> np.ndarray:
        step = 1.0e-5
        identity = np.eye(6)
        return np.column_stack([
            (cartesian(q + step * row) - cartesian(q - step * row)) / (2 * step)
            for row in identity
        ])

    with np.load(DATA / "full_analytic_dipole_field.npz") as saved:
        modal = tuple(np.asarray(saved[f"esalci_{name}_sonic"], dtype=float)
                      for name in ("harmonic", "cubic", "quartic"))
        kinetic = {f"{key}_sonic": np.asarray(saved[f"esalci_{key}_sonic"], dtype=float)
                   for key in ("metric", "metric_first", "metric_second")}
        pseudopotential = float(saved["esalci_pseudopotential_cm"])
    frequency = np.sqrt(np.diag(modal[0])) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequency * HARTREE_TO_WAVENUMBER) / HESSIAN_EIGENVALUE_TO_CM
    qm_tensors = (
        modal[0] / np.outer(gamma, gamma),
        modal[1] / np.einsum("i,j,k->ijk", gamma, gamma, gamma),
        modal[2] / np.einsum("i,j,k,l->ijkl", gamma, gamma, gamma, gamma),
    )
    nb_gradient, nb_hessian, nb_cubic, nb_quartic, _, _ = (
        nonbonded_taylor(reference_record, sonic)
    )
    corrected_hessian = qm_tensors[0] - nb_hessian
    inverse = np.linalg.inv(transform)
    local_hessian = inverse.T @ corrected_hessian @ inverse
    curvature = np.diag(local_hessian)
    _, slopes = inverse_coordinate_series(reference)
    mixed_quadratic = {
        tuple(int(index == i) + int(index == j) for index in range(6)):
        float(local_hessian[i, j] / (slopes[i] * slopes[j]))
        for i in range(6) for j in range(i + 1, 6)
    }
    catalog = load_mm3_morse_catalog()
    depths = np.asarray([
        next(entry.d_e_hartree for entry in catalog.entries if entry.pair == pair)
        for pair in ((6, 21), (6, 21), (6, 6))
    ])
    alpha = np.sqrt(curvature[:3] / (2 * depths))
    charges = np.asarray(json.loads(CHARGES.read_text())["cm5_charges_e"])
    nb_origin = _nonbonded(cartesian(np.zeros(6)).reshape(4, 3), charges)

    scan = np.load(SCAN)
    scan_meta = json.loads(SCAN_META.read_text())
    scan_angle = np.asarray(scan["angles_rad"])
    scan_xyz = np.asarray(scan["geometry_bohr"])
    scan_gradient = np.asarray(scan["gradient_hartree_per_bohr"]).reshape(24, 4, 3)
    scan_axis = scan_xyz[:, 1] - scan_xyz[:, 0]
    scan_axis /= np.linalg.norm(scan_axis, axis=1)[:, None]
    scan_tangent = np.cross(scan_axis, scan_xyz[:, 3] - scan_xyz[:, 1])
    scan_nb = [_nonbonded(xyz, charges) for xyz in scan_xyz]
    scan_residual_energy = np.asarray(scan["energy_hartree"]) - np.asarray(
        [item.total_energy for item in scan_nb]
    )
    scan_residual_gradient = np.asarray([
        np.dot(qm[3] - nb.total_gradient.reshape(4, 3)[3], tangent)
        for qm, nb, tangent in zip(scan_gradient, scan_nb, scan_tangent, strict=True)
    ])
    origin_qm_energy, origin_qm_gradient = _qm_point(
        POINTS / "085/point.fchk", reference_xyz
    )
    torsion = fit_zaff_reflection_symmetric_torsion(
        scan_angle[[0, 4, 8, 12]],
        scan_residual_energy[[0, 4, 8, 12]],
        scan_residual_gradient[[0, 4, 8, 12]],
        minimum_angle_radian=float(scan_meta["reference_dihedral_rad"]),
        minimum_energy_hartree=origin_qm_energy - nb_origin.total_energy,
        reference_curvature_hartree_per_radian2=float(curvature[5]),
    )
    phi0 = float(scan_meta["reference_dihedral_rad"])
    torsion_gradient0 = torsion.phase_gradient(phi0)
    origin_q_gradient = jacobian(np.zeros(6)).T @ origin_qm_gradient
    nb_q_gradient0 = jacobian(np.zeros(6)).T @ nb_origin.total_gradient
    linear = origin_q_gradient - nb_q_gradient0 - torsion_gradient0 * transform[5]

    def baseline(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = transform @ q
        u = native_displacement(x, reference)
        value = 0.0
        derivative = np.zeros(6)
        for i in range(3):
            exponential = np.exp(-alpha[i] * x[i])
            delta = 1 - exponential
            value += depths[i] * delta**2
            derivative += 2 * depths[i] * delta * alpha[i] * exponential * transform[i]
        for i in (3, 4):
            value += curvature[i] * u[i] ** 2 / (2 * slopes[i] ** 2)
            derivative += (curvature[i] * u[i] *
                           -sin(reference[i] + x[i]) / slopes[i] ** 2) * transform[i]
        value += torsion.energy(phi0 + x[5]) - torsion.energy(phi0)
        derivative += torsion.phase_gradient(phi0 + x[5]) * transform[5]
        for power, coefficient in mixed_quadratic.items():
            term, gradient = native_monomial_value_gradient(x, reference, transform, power)
            value += coefficient * term
            derivative += coefficient * gradient
        nonbonded = _nonbonded(cartesian(q).reshape(4, 3), charges)
        value += nonbonded.total_energy - nb_origin.total_energy + linear @ q
        derivative += jacobian(q).T @ nonbonded.total_gradient + linear
        return float(value), derivative

    candidate_powers = [
        tuple(indices.count(i) for i in range(6))
        for degree in (3, 4)
        for indices in combinations_with_replacement(range(6), degree)
        if len(set(indices)) <= 3 and set(indices) != {5}
    ]
    rows = []
    observations = []
    for point_index, point in enumerate(points[:-1]):
        q = np.asarray(point["normal_q"], dtype=float)
        x = np.asarray(point["primitive_x"], dtype=float)
        xyz = np.asarray(point["geometry_angstrom"], dtype=float)
        energy, gradient = _qm_point(POINTS / point["id"] / "point.fchk", xyz)
        qm_gradient = jacobian(q).T @ gradient
        baseline_energy, baseline_gradient = baseline(q)
        target_energy = energy - origin_qm_energy - baseline_energy
        target_gradient = qm_gradient - baseline_gradient
        observations.extend((target_energy / 0.08, *target_gradient))
        columns = [native_monomial_value_gradient(x, reference, transform, power)
                   for power in candidate_powers]
        rows.extend(np.asarray([(value / 0.08, *grad) for value, grad in columns]).T)
    wide = json.loads((WIDE_POINTS / "points.json").read_text())["points"]
    wide_data = []
    for point in wide:
        q = np.asarray(point["q"], dtype=float)
        xyz = np.asarray(point["geometry_angstrom"], dtype=float)
        energy, gradient = _qm_point(WIDE_POINTS / point["id"] / "point.fchk", xyz)
        measured_gradient = jacobian(q).T @ gradient
        baseline_energy, baseline_gradient = baseline(q)
        wide_data.append((q, energy, measured_gradient,
                          (baseline_energy, baseline_gradient)))
        target_energy = energy - origin_qm_energy - baseline_energy
        target_gradient = measured_gradient - baseline_gradient
        observations.extend((target_energy / 0.5, *target_gradient))
        x = transform @ q
        columns = [native_monomial_value_gradient(x, reference, transform, power)
                   for power in candidate_powers]
        rows.extend(np.asarray([(value / 0.5, *grad) for value, grad in columns]).T)
    design = np.asarray(rows)
    observations = np.asarray(observations)
    energy_scales = np.asarray([0.08] * (len(points) - 1) + [0.5] * len(wide))
    path = fit_native_sparse_refinement(design, observations, max_terms=120)
    support = list(path.support_order)
    column_scale = np.linalg.norm(design, axis=0)
    normalized = design / column_scale
    support_snapshots: dict[int, dict[tuple[int, ...], float]] = {}
    support_residuals = {0: float(np.max(
        np.abs(observations.reshape(-1, 7)[:, 0] * energy_scales)
    ) * HARTREE_TO_WAVENUMBER)}
    for count, coefficients in path.coefficients_by_size.items():
        if count in (*range(1, 21), 30, 40, 60, 80, 100, 120):
            fit_residual = observations - design[:, support[:count]] @ coefficients
            support_residuals[count] = float(
                np.max(np.abs(fit_residual.reshape(-1, 7)[:, 0] * energy_scales))
                * HARTREE_TO_WAVENUMBER
            )
            support_snapshots[count] = {
                candidate_powers[index]: float(coefficient)
                for index, coefficient in zip(support[:count], coefficients, strict=True)
            }
    harmonics = np.asarray(torsion.harmonics, dtype=float)
    cosine = np.asarray(torsion.cosine_coefficients)
    sine = np.asarray(torsion.sine_coefficients)
    phase = harmonics * phi0
    third = float(np.sum(harmonics**3 * (cosine * np.sin(phase) - sine * np.cos(phase))))
    fourth = float(np.sum(harmonics**4 * (cosine * np.cos(phase) + sine * np.sin(phase))))
    torsion_vector = transform[5]

    def model_tensors(terms):
        result = list(q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, terms, (nb_hessian, nb_cubic, nb_quartic),
        ))
        result[1] += third * np.einsum(
            "i,j,k->ijk", torsion_vector, torsion_vector, torsion_vector
        )
        result[2] += (fourth + curvature[5]) * np.einsum(
            "i,j,k,l->ijkl", torsion_vector, torsion_vector,
            torsion_vector, torsion_vector
        )
        return result

    tensors = model_tensors({})
    harmonic_error = float(np.max(np.abs(tensors[0] - qm_tensors[0])))

    def frequencies(field_tensors):
        modal_tensors = (
            field_tensors[0] * np.outer(gamma, gamma),
            field_tensors[1] * np.einsum("i,j,k->ijk", gamma, gamma, gamma),
            field_tensors[2] * np.einsum("i,j,k,l->ijkl", gamma, gamma, gamma, gamma),
        )
        field = SonicVPT2Input(
            harmonic_sonic=modal_tensors[0], cubic_sonic=modal_tensors[1],
            quartic_sonic=modal_tensors[2], **kinetic,
            pseudopotential_cm=pseudopotential,
        )
        spectrum = solve_sonic_gvpt2(
            field, max_quanta=2, max_states=30, resonance_policy="none"
        )
        return spectrum.frequencies_cm.tolist(), spectrum.fundamentals_cm.tolist()

    qm_harmonic, qm_fundamental = frequencies(qm_tensors)
    support_diagnostics = {}
    cache = _cached_points(reference, transform, cartesian)
    cache_origin = min(cache, key=lambda row: float(np.linalg.norm(row[0])))
    if np.linalg.norm(cache_origin[0]) > 1.0e-3:
        raise ValueError("no reference point in independent cache")
    cache_baseline = [baseline(q) for q, _, _, _ in cache]
    cache_gradient = [jacobian(q).T @ gradient for q, _, gradient, _ in cache]
    for count, terms in ((0, {}), *support_snapshots.items()):
        trial_tensors = model_tensors(terms)
        _, trial_fundamental = frequencies(trial_tensors)
        cache_errors = []
        cache_gradient_errors = []
        for (q, energy, _, _), (baseline_energy, baseline_gradient), measured_gradient in zip(
            cache, cache_baseline, cache_gradient, strict=True
        ):
            correction = [
                native_monomial_value_gradient(transform @ q, reference, transform, power)
                for power in terms
            ]
            predicted_energy = baseline_energy + sum(
                coefficient * value
                for coefficient, (value, _) in zip(terms.values(), correction, strict=True)
            )
            predicted_gradient = baseline_gradient + sum(
                (coefficient * derivative for coefficient, (_, derivative) in
                 zip(terms.values(), correction, strict=True)), np.zeros(6)
            )
            cache_errors.append(
                (energy - cache_origin[1] - predicted_energy) * HARTREE_TO_WAVENUMBER
            )
            cache_gradient_errors.append(
                np.max(np.abs(measured_gradient - predicted_gradient))
            )
        wide_errors = []
        wide_gradient_errors = []
        for q, energy, measured_gradient, (baseline_energy, baseline_gradient) in wide_data:
            correction = [native_monomial_value_gradient(
                transform @ q, reference, transform, power
            ) for power in terms]
            predicted_energy = baseline_energy + sum(
                coefficient * value for coefficient, (value, _) in
                zip(terms.values(), correction, strict=True)
            )
            predicted_gradient = baseline_gradient + sum((
                coefficient * derivative for coefficient, (_, derivative) in
                zip(terms.values(), correction, strict=True)
            ), np.zeros(6))
            wide_errors.append((energy - origin_qm_energy - predicted_energy)
                               * HARTREE_TO_WAVENUMBER)
            wide_gradient_errors.append(float(np.max(np.abs(
                measured_gradient - predicted_gradient
            ))))
        support_diagnostics[str(count)] = {
            "fundamentals_cm_1": trial_fundamental,
            "max_abs_cubic_hartree_per_q3": float(np.max(np.abs(trial_tensors[1]))),
            "max_abs_quartic_hartree_per_q4": float(np.max(np.abs(trial_tensors[2]))),
            "max_energy_residual_cm_1": support_residuals[count],
            "independent_cache_energy_rmse_cm_1": float(np.sqrt(np.mean(np.square(cache_errors)))),
            "independent_cache_max_energy_residual_cm_1": float(np.max(np.abs(cache_errors))),
            "independent_cache_max_gradient_residual_hartree_per_q": float(
                np.max(cache_gradient_errors)
            ),
            "wide_max_energy_residual_cm_1": float(np.max(np.abs(wide_errors))),
            "wide_energy_rmse_cm_1": float(np.sqrt(np.mean(np.square(wide_errors)))),
            "wide_max_gradient_residual_hartree_per_q": float(np.max(wide_gradient_errors)),
        }
    torsion_order_diagnostics = {}
    for order in range(2, 7):
        alternate = fit_zaff_reflection_symmetric_torsion(
            scan_angle[[0, 4, 8, 12]],
            scan_residual_energy[[0, 4, 8, 12]],
            scan_residual_gradient[[0, 4, 8, 12]],
            minimum_angle_radian=phi0,
            minimum_energy_hartree=origin_qm_energy - nb_origin.total_energy,
            reference_curvature_hartree_per_radian2=float(curvature[5]),
            maximum_harmonic=order,
        )
        alternate_harmonics = np.asarray(alternate.harmonics, dtype=float)
        alternate_cosine = np.asarray(alternate.cosine_coefficients)
        alternate_phase = alternate_harmonics * phi0
        alternate_third = float(np.sum(
            alternate_harmonics**3 * alternate_cosine * np.sin(alternate_phase)
        ))
        alternate_fourth = float(np.sum(
            alternate_harmonics**4 * alternate_cosine * np.cos(alternate_phase)
        ))
        alternate_tensors = model_tensors({})
        alternate_tensors[1] += (alternate_third - third) * np.einsum(
            "i,j,k->ijk", torsion_vector, torsion_vector, torsion_vector
        )
        alternate_tensors[2] += (alternate_fourth - fourth) * np.einsum(
            "i,j,k,l->ijkl", torsion_vector, torsion_vector,
            torsion_vector, torsion_vector
        )
        _, alternate_fundamental = frequencies(alternate_tensors)
        holdout_mask = np.ones(24, dtype=bool)
        holdout_mask[[0, 4, 8, 12]] = False
        predicted_scan = np.asarray([alternate.energy(angle) for angle in scan_angle])
        residual_scan = predicted_scan - scan_residual_energy
        residual_scan -= np.mean(residual_scan[[0, 4, 8, 12]])
        torsion_order_diagnostics[str(order)] = {
            "max_heldout_energy_residual_cm_1": float(
                np.max(np.abs(residual_scan[holdout_mask])) * HARTREE_TO_WAVENUMBER
            ),
            "rms_heldout_energy_residual_cm_1": float(
                np.sqrt(np.mean(np.square(residual_scan[holdout_mask])))
                * HARTREE_TO_WAVENUMBER
            ),
            "fundamentals_cm_1": alternate_fundamental,
        }
    candidate_counts = tuple(range(1, 21))
    selected_count = select_native_support(
        path,
        {count: support_diagnostics[str(count)]["independent_cache_energy_rmse_cm_1"]
         for count in candidate_counts},
        margin=0.01, maximum_size=20,
        admissible={count: (
            support_diagnostics[str(count)]["wide_max_energy_residual_cm_1"] <= 0.75
            and min(support_diagnostics[str(count)]["fundamentals_cm_1"]) > 0.0
        ) for count in candidate_counts},
    )
    fitted_terms = support_snapshots[selected_count]
    selected_support = support[:selected_count]
    selected_condition_number = float(np.linalg.cond(normalized[:, selected_support]))
    tensors = model_tensors(fitted_terms)
    harmonic, fundamental = frequencies(tuple(tensors))
    qm_quartic_wide_residuals = [
        (quartic_value_gradient(qm_tensors, q)[0] + origin_q_gradient @ q
         - (energy - origin_qm_energy)) * HARTREE_TO_WAVENUMBER
        for q, energy, _, _ in wide_data
    ]
    report = {
        "schema": "matrix.architect.h2o2_true_energy_gradient_fit.v1",
        "method": metadata["method"],
        "point_count": len(points) - 1 + len(wide),
        "qm_reference_energy_hartree": origin_qm_energy,
        "torsion_harmonics": list(torsion.harmonics),
        "torsion_curvature_at_reference_hartree_per_radian2": float(curvature[5]),
        "torsion_reference_curvature_residual": float(
            -np.sum(harmonics**2 * (cosine * np.cos(phase) + sine * np.sin(phase)))
            - curvature[5]
        ),
        "candidate_high_order_count": len(candidate_powers),
        "selected_high_order_count": len(fitted_terms),
        "selection_policy": {
            "candidate_support_range": [1, 20],
            "independent_cache_rmse_margin_cm_1": 0.01,
            "maximum_wide_point_energy_residual_cm_1": 0.75,
            "positive_fundamentals_required": True,
            "choice": "minimum eligible support",
        },
        "selected_normalized_design_condition_number": selected_condition_number,
        "selected_native_powers": [list(candidate_powers[index]) for index in selected_support],
        "support_diagnostics": support_diagnostics,
        "torsion_order_diagnostics": torsion_order_diagnostics,
        "training_combined_energy_gradient_rmse": float(np.sqrt(np.mean(
            np.square(observations - design[:, selected_support]
                      @ (np.asarray([fitted_terms[candidate_powers[index]]
                                     for index in selected_support])
                         * column_scale[selected_support]))
        ))),
        "training_max_energy_residual_cm_1": support_residuals[selected_count],
        "harmonic_hessian_max_error_hartree_per_q2": harmonic_error,
        "harmonic_cm_1": harmonic,
        "fundamentals_cm_1": fundamental,
        "qm_quartic_harmonic_cm_1": qm_harmonic,
        "qm_quartic_fundamentals_cm_1": qm_fundamental,
        "fundamental_difference_from_qm_quartic_cm_1": (
            np.asarray(fundamental) - qm_fundamental
        ).tolist(),
        "maximum_fundamental_difference_cm_1": float(np.max(np.abs(
            np.asarray(fundamental) - qm_fundamental
        ))),
        "qm_quartic_wide_max_energy_residual_cm_1": float(
            np.max(np.abs(qm_quartic_wide_residuals))
        ),
        "note": (
            "ZAFF high-order coefficients fitted to G16 energies and gradients "
            "on primitive single/pair and independent larger normal-mode displacements. "
            "The QM quartic is used only for the harmonic Hessian and an independent "
            "spectral comparison. The high-order support is chosen by held-out "
            "energy validation and positive-frequency stability; dense supports "
            "overfit the acquired energy-gradient points."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({key: result[key] for key in (
        "point_count", "training_max_energy_residual_cm_1", "harmonic_hessian_max_error_hartree_per_q2",
        "fundamentals_cm_1", "maximum_fundamental_difference_cm_1",
    )}, indent=2))
