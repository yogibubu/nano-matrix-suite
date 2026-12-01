"""Reuse the saved H2CO QM points to test sparse native ZAFF refinement."""

from __future__ import annotations

import json
from glob import glob
from itertools import combinations_with_replacement, permutations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-architect", "matrix-chem", "matrix-gaussian", "matrix-trinity", "matrix-qm"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))
sys.path.insert(0, str(ROOT))

from matrix_architect import (  # noqa: E402
    fit_native_sparse_refinement, native_zaff_hessian,
    native_zaff_value_gradient, select_native_support,
)
from matrix_architect.mm3_morse import load_mm3_morse_catalog  # noqa: E402
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components  # noqa: E402
from matrix_gaussian import read_gaussian_fchk  # noqa: E402
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM  # noqa: E402
from matrix_trinity import SonicVPT2Input, solve_sonic_gvpt2  # noqa: E402
from benchmarks.trinity_esalci_h2co_gdv.compare import h2co_chart  # noqa: E402
HARTREE_TO_WAVENUMBER = 219474.63136320
KINDS = ("inverse_distance",) * 3 + ("cosine",) * 2 + ("sine",)
HYDROGEN_EXCHANGE = (0, 2, 1, 4, 3, 5)


def symmetry_adapted_monomial(x, reference, transform, powers):
    partner = tuple(powers[index] for index in HYDROGEN_EXCHANGE)
    first = native_zaff_value_gradient(x, reference, transform, powers, KINDS)
    if partner == powers:
        return first
    second = native_zaff_value_gradient(x, reference, transform, partner, KINDS)
    return ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)


def symmetry_adapted_hessian(x, reference, transform, powers):
    partner = tuple(powers[index] for index in HYDROGEN_EXCHANGE)
    first = native_zaff_hessian(x, reference, transform, powers, KINDS)
    if partner == powers:
        return first
    second = native_zaff_hessian(x, reference, transform, partner, KINDS)
    return (first + second) / 2

DATA = ROOT / "benchmarks/trinity_esalci_h2co_gdv"
TWO_DELTA = DATA / "architect_zaff_2delta"
CHARGES = ROOT / "data/lcb26/enriched/PCS2/formaldehyde.cm5_mayer.json"
OUTPUT = ROOT / "docs/reports/architect_zaff_h2co_real_fit_20261014.json"
BOHR_TO_ANGSTROM = 0.529177210903


def primitive(xyz: np.ndarray) -> np.ndarray:
    oc = xyz[1] - xyz[0]
    ex = oc / np.linalg.norm(oc)
    ch1, ch2 = xyz[2] - xyz[1], xyz[3] - xyz[1]
    r1, r2 = np.linalg.norm(ch1), np.linalg.norm(ch2)
    t1 = np.arccos(np.clip(ch1 @ ex / r1, -1, 1))
    t2 = np.arccos(np.clip(ch2 @ ex / r2, -1, 1))
    ey = ch1 - (ch1 @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    transverse = ch2 - (ch2 @ ex) * ex
    return np.array((np.linalg.norm(oc), r1, r2, t1, t2,
                     np.arctan2(transverse @ ez, transverse @ ey)))


def run() -> dict[str, object]:
    record = json.loads((DATA / "comparison.json").read_text())
    with np.load(DATA / "field_diagnostic.npz") as saved:
        harmonic_s = np.asarray(saved["esalci_harmonic_sonic"])
    source = Path(record["source_geometry_fchk"])
    if not source.exists():
        source = DATA / "reference_gaussian_h2co.fchk"
    reference_xyz = np.asarray(read_gaussian_fchk(source).cartesian_coordinates_bohr)
    geometry, _ = h2co_chart(reference_xyz)
    reference_xyz = geometry(np.zeros(6))
    reference = primitive(reference_xyz)
    sonic = np.asarray(record["esalci_acquisition"]["sonic_displacements_per_dimensionless_mode"])
    primitive_from_sonic = np.eye(6)
    primitive_from_sonic[1:3, 1:3] = np.asarray(((1, 1), (1, -1))) / np.sqrt(2)
    primitive_from_sonic[3:5, 3:5] = primitive_from_sonic[1:3, 1:3]
    transform = primitive_from_sonic @ sonic
    inverse = np.linalg.inv(transform)
    charges = np.asarray(json.loads(CHARGES.read_text())["cm5_charges_e"])

    def cartesian(q: np.ndarray) -> np.ndarray:
        return np.asarray(geometry(sonic @ q)).reshape(4, 3)

    def jacobian(q: np.ndarray) -> np.ndarray:
        identity = np.eye(6) * 1.0e-5
        return np.column_stack([((cartesian(q + step) - cartesian(q - step))
                                 / (2.0e-5)).reshape(-1) for step in identity])

    def qm_modal_hessian(q: np.ndarray, gradient: np.ndarray,
                         hessian: np.ndarray) -> np.ndarray:
        tangent = jacobian(q)
        result = tangent.T @ hessian @ tangent
        step = 1.0e-4
        for j, direction in enumerate(np.eye(6)):
            tangent_derivative = (jacobian(q + step * direction)
                                  - jacobian(q - step * direction)) / (2 * step)
            result[:, j] += tangent_derivative.T @ gradient
        return (result + result.T) / 2

    def nonbonded(q: np.ndarray):
        return nonbonded_cartesian_hessian_components(
            cartesian(q), (8, 6, 1, 1), ((0, 1), (1, 2), (1, 3)),
            charges=charges, charge_source="LCB26_PBE0_CM5_FROZEN",
            electrostatic=True, uff_vdw=True,
            vdw_model="damped_exppe_from_uff", vdw_damping_scale=0.8,
            vdw_damping_exponent=24, one_four_scale=1.0,
            electrostatic_model="gaussian_erf_all_pairs",
            topology_scaling="collective_all_pairs",
        )

    origin_nb = nonbonded(np.zeros(6))
    nb_gradient = jacobian(np.zeros(6)).T @ origin_nb.total_gradient
    step = 2.0e-4
    nb_hessian = np.column_stack([
        (jacobian(step * e).T @ nonbonded(step * e).total_gradient
         - jacobian(-step * e).T @ nonbonded(-step * e).total_gradient) / (2 * step)
        for e in np.eye(6)
    ])
    nb_hessian = (nb_hessian + nb_hessian.T) / 2
    frequencies = np.sqrt(np.diag(harmonic_s)) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies * HARTREE_TO_WAVENUMBER) / HESSIAN_EIGENVALUE_TO_CM
    harmonic_q = harmonic_s / np.outer(gamma, gamma)
    corrected_hessian = harmonic_q - nb_hessian
    local_hessian = inverse.T @ corrected_hessian @ inverse
    curvature = np.diag(local_hessian)
    if np.any(curvature[:5] <= 0):
        raise ValueError("H2CO corrected diagonal harmonic curvature is not positive")
    slopes = np.concatenate((-1 / reference[:3]**2, -np.sin(reference[3:5]), (1.0,)))
    mixed = {
        tuple(int(k == i) + int(k == j) for k in range(6)):
        local_hessian[i, j] / (slopes[i] * slopes[j])
        for i in range(6) for j in range(i + 1, 6)
    }
    catalog = load_mm3_morse_catalog()
    depths = np.asarray([catalog.exact(*pair).d_e_hartree
                         for pair in ((3, 7), (3, 5), (3, 5))])
    alpha = np.sqrt(curvature[:3] / (2 * depths))
    origin = None
    cached = []
    for path in sorted(glob(str(DATA / "point_cache/*.npz"))):
        with np.load(path) as saved:
            xyz = np.asarray(saved["xyz"]) / BOHR_TO_ANGSTROM
            energy = float(saved["energy"])
            gradient = np.asarray(saved["gradient"])
            hessian = np.asarray(saved["hessian"])
        x = primitive(xyz) - reference
        x[5] = np.arctan2(np.sin(x[5]), np.cos(x[5]))
        q = inverse @ x
        if np.max(np.abs(cartesian(q) - xyz)) > 3.0e-4:
            raise ValueError(f"H2CO cached geometry is outside the internal chart: {path}")
        cached.append((q, energy, jacobian(q).T @ gradient,
                       qm_modal_hessian(q, gradient, hessian), path))
        if origin is None or np.linalg.norm(q) < np.linalg.norm(origin[0]):
            origin = cached[-1]
    if origin is None or np.linalg.norm(origin[0]) > 1.0e-4:
        raise ValueError("H2CO reference is absent from cache")
    reference_energy, reference_gradient = origin[1:3]
    linear = reference_gradient - nb_gradient

    def baseline(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = transform @ q
        native = np.concatenate((
            1 / (reference[:3] + x[:3]) - 1 / reference[:3],
            np.cos(reference[3:5] + x[3:5]) - np.cos(reference[3:5]),
            (np.sin(x[5]),),
        ))
        value = 0.0
        gradient_x = np.zeros(6)
        for i in range(3):
            exponential = np.exp(-alpha[i] * x[i])
            value += depths[i] * (1 - exponential)**2
            gradient_x[i] += 2 * depths[i] * alpha[i] * exponential * (1 - exponential)
        for i in (3, 4):
            value += curvature[i] * native[i]**2 / (2 * slopes[i]**2)
            gradient_x[i] += (curvature[i] * native[i]
                              * -np.sin(reference[i] + x[i]) / slopes[i]**2)
        value += curvature[5] * (1 - np.cos(x[5]))
        gradient_x[5] += curvature[5] * np.sin(x[5])
        gradient = transform.T @ gradient_x
        for power, coefficient in mixed.items():
            energy_term, gradient_term = native_zaff_value_gradient(
                x, reference, transform, power, KINDS
            )
            value += coefficient * energy_term
            gradient += coefficient * gradient_term
        nb = nonbonded(q)
        value += nb.total_energy - origin_nb.total_energy + linear @ q
        gradient += jacobian(q).T @ nb.total_gradient + linear
        return float(value), gradient

    candidate_powers = sorted({
        min(power, tuple(power[index] for index in HYDROGEN_EXCHANGE))
        for degree in (3, 4)
        for indices in combinations_with_replacement(range(6), degree)
        if len(set(indices)) <= 3
        for power in (tuple(indices.count(i) for i in range(6)),)
        if power[5] % 2 == 0
    })
    points = [row for row in cached if np.linalg.norm(row[0]) > 1.0e-4]
    # Keep both signs of each displacement on the same side of the split.
    groups = {}
    for q, energy, gradient, hessian, path in points:
        key = tuple(np.round(np.sort(np.abs(q)), 4))
        groups.setdefault(key, []).append((q, energy, gradient, hessian, path))
    train, validation = [], []
    for index, group in enumerate(groups.values()):
        (validation if index % 5 == 0 else train).extend(group)
    two_delta = []
    two_delta_count = 0
    if (TWO_DELTA / "points.json").exists():
        metadata = json.loads((TWO_DELTA / "points.json").read_text())
        for point in metadata["points"]:
            path = TWO_DELTA / point["id"] / "point.npz"
            if not path.exists():
                continue
            with np.load(path) as saved:
                q = np.asarray(saved["q"])
                xyz = np.asarray(saved["xyz"]) / BOHR_TO_ANGSTROM
                if np.max(np.abs(cartesian(q) - xyz)) > 1.0e-8:
                    raise ValueError(f"two-delta chart mismatch: {path}")
                energy = float(saved["energy"])
                gradient = jacobian(q).T @ np.asarray(saved["gradient"])
            two_delta.append((q, energy, gradient, path))
            two_delta_count += 1
    triangle = np.triu_indices(6)

    def baseline_hessian(q):
        step = 3.0e-4
        hessian = np.column_stack([
            (baseline(q + step * direction)[1]
             - baseline(q - step * direction)[1]) / (2 * step)
            for direction in np.eye(6)
        ])
        return (hessian + hessian.T) / 2

    def matrices(rows, *, include_hessian):
        design, targets, energies = [], [], []
        for row in rows:
            q, energy, gradient = row[:3]
            base_energy, base_gradient = baseline(q)
            scale = max(0.05, float(np.linalg.norm(q)))
            point_target = [(energy - reference_energy - base_energy) / scale,
                            *(gradient - base_gradient)]
            columns = [symmetry_adapted_monomial(transform @ q, reference,
                       transform, power) for power in candidate_powers]
            point_columns = [(value / scale, *grad) for value, grad in columns]
            if include_hessian:
                hessian_weight = scale / np.sqrt(6)
                point_target.extend((hessian_weight * (
                    row[3] - baseline_hessian(q))[triangle]).tolist())
                point_columns = [(*column, *(hessian_weight
                    * symmetry_adapted_hessian(transform @ q, reference,
                                               transform, power)[triangle]))
                    for column, power in zip(point_columns, candidate_powers,
                                             strict=True)]
            targets.extend(point_target)
            design.extend(np.asarray(point_columns).T)
            energies.append(scale)
        return np.asarray(design), np.asarray(targets), np.asarray(energies)
    design, target, scales = matrices(train, include_hessian=True)
    validation_design, validation_target, validation_scales = matrices(
        validation, include_hessian=True)
    if two_delta:
        two_delta_design, two_delta_target, two_delta_scales = matrices(
            two_delta, include_hessian=False)
    else:
        two_delta_design = np.empty((0, len(candidate_powers)))
        two_delta_target = np.empty(0)
        two_delta_scales = np.empty(0)
    maximum_support = len(candidate_powers)
    path = fit_native_sparse_refinement(design, target, max_terms=maximum_support)
    diagnostics = {}
    for size in path.coefficients_by_size:
        coefficients = path.coefficients(size, len(candidate_powers))
        residual = validation_target - validation_design @ coefficients
        blocks = residual.reshape(-1, 28)
        energy_residual = blocks[:, 0] * validation_scales
        diagnostics[size] = {
            "heldout_weighted_rmse_hartree_per_q": float(np.sqrt(np.mean(
                residual**2))),
            "heldout_energy_rmse_cm_1": float(np.sqrt(np.mean(energy_residual**2))
                                               * HARTREE_TO_WAVENUMBER),
            "heldout_max_energy_cm_1": float(np.max(np.abs(energy_residual))
                                              * HARTREE_TO_WAVENUMBER),
            "heldout_max_gradient_hartree_per_q": float(np.max(np.abs(
                blocks[:, 1:7]))),
            "heldout_hessian_rmse_hartree_per_q2": float(np.sqrt(np.mean(
                (blocks[:, 7:] / (validation_scales[:, None]
                                  / np.sqrt(6)))**2))),
            "condition": path.condition_by_size[size],
        }
    best_validation = min(row["heldout_weighted_rmse_hartree_per_q"]
                          for row in diagnostics.values())
    selected = select_native_support(path,
        {size: row["heldout_weighted_rmse_hartree_per_q"]
         for size, row in diagnostics.items()},
        margin=0.05 * best_validation, maximum_size=maximum_support)
    coefficients = path.coefficients(selected, len(candidate_powers))
    residual = target - design @ coefficients
    two_delta_residual = (two_delta_target - two_delta_design @ coefficients)
    two_delta_energy_residual = (
        two_delta_residual.reshape(-1, 7)[:, 0] * two_delta_scales)

    def model_gradient(q: np.ndarray) -> np.ndarray:
        gradient = baseline(q)[1]
        x = transform @ q
        for index in path.support_order[:selected]:
            gradient += coefficients[index] * symmetry_adapted_monomial(
                x, reference, transform, candidate_powers[index]
            )[1]
        return gradient

    def model_hessian(q: np.ndarray) -> np.ndarray:
        delta = 3.0e-4 * np.eye(6)
        hessian = np.column_stack([
            (model_gradient(q + row) - model_gradient(q - row)) / 6.0e-4
            for row in delta
        ])
        return (hessian + hessian.T) / 2

    derivative_step = 0.16
    hessian0 = model_hessian(np.zeros(6))
    cubic = np.zeros((6, 6, 6))
    quartic = np.zeros((6, 6, 6, 6))
    quartic_counts = np.zeros_like(quartic)
    for mode, direction in enumerate(np.eye(6)):
        plus = model_hessian(derivative_step * direction)
        minus = model_hessian(-derivative_step * direction)
        cubic[:, :, mode] = (plus - minus) / (2 * derivative_step)
        second = (plus + minus - 2 * hessian0) / derivative_step**2
        for i in range(6):
            for j in range(6):
                for indices in set(permutations((i, j, mode, mode))):
                    quartic[indices] += second[i, j]
                    quartic_counts[indices] += 1
    cubic = sum(np.transpose(cubic, order) for order in set(permutations((0, 1, 2)))) / 6
    np.divide(quartic, quartic_counts, out=quartic, where=quartic_counts > 0)
    with np.load(DATA / "field_diagnostic.npz") as saved:
        kinetic = {f"{name}_sonic": np.asarray(saved[f"esalci_{name}_sonic"])
                   for name in ("metric", "metric_first", "metric_second")}
        pseudopotential = float(saved["esalci_pseudopotential_cm"])
        reference_cubic = np.asarray(saved["esalci_cubic_sonic"])
        reference_quartic = np.asarray(saved["esalci_quartic_sonic"])
    model_cubic = cubic * np.einsum("i,j,k->ijk", gamma, gamma, gamma)
    model_quartic = quartic * np.einsum(
        "i,j,k,l->ijkl", gamma, gamma, gamma, gamma)
    field = SonicVPT2Input(
        harmonic_sonic=harmonic_s, cubic_sonic=model_cubic,
        quartic_sonic=model_quartic,
        **kinetic, pseudopotential_cm=pseudopotential,
    )
    spectrum = solve_sonic_gvpt2(
        field, max_quanta=4, max_states=300, resonance_policy="fermi_auto"
    )
    reference_spectrum = solve_sonic_gvpt2(
        SonicVPT2Input(
            harmonic_sonic=harmonic_s, cubic_sonic=reference_cubic,
            quartic_sonic=reference_quartic, **kinetic,
            pseudopotential_cm=pseudopotential,
        ), max_quanta=4, max_states=300, resonance_policy="fermi_auto"
    )
    report = {
        "schema": "matrix.architect.h2co_native_mixed_derivative_fit.v1",
        "source": "saved G16 B3LYP/6-31G(d) H2CO analytic point cache",
        "train_points": len(train), "heldout_points": len(validation),
        "two_delta_points": two_delta_count,
        "reference_energy_hartree": reference_energy,
        "harmonic_hessian_max_residual_hartree_per_q2": float(np.max(np.abs(
            transform.T @ local_hessian @ transform + nb_hessian
            - harmonic_q))),
        "cached_reference_hessian_difference_hartree_per_q2": float(np.max(
            np.abs(origin[3] - harmonic_q))),
        "morse_depths_hartree": depths.tolist(),
        "selected_terms": selected,
        "candidate_terms": len(candidate_powers),
        "fit_observables": ["energy", "gradient", "curvilinear_hessian"],
        "selected_native_powers": [list(candidate_powers[index])
                                    for index in path.support_order[:selected]],
        "candidate_symmetry": "C2v: molecular-plane reflection and hydrogen exchange",
        "selected_coefficients": path.coefficients_by_size[selected].tolist(),
        "training_max_energy_residual_cm_1": float(np.max(np.abs(
            residual.reshape(-1, 28)[:, 0] * scales)) * HARTREE_TO_WAVENUMBER),
        "heldout": diagnostics[selected],
        "two_delta_validation_max_energy_cm_1": (
            float(np.max(np.abs(two_delta_energy_residual))
                  * HARTREE_TO_WAVENUMBER)
            if two_delta_count else None
        ),
        "numerical_model_hessian_max_error_hartree_per_q2": float(np.max(
            np.abs(hessian0 - harmonic_q))),
        "model_fundamentals_cm_1": spectrum.fundamentals_cm.tolist(),
        "saved_qm_quartic_fundamentals_cm_1": reference_spectrum.fundamentals_cm.tolist(),
        "maximum_fundamental_difference_cm_1": float(np.max(np.abs(
            spectrum.fundamentals_cm - reference_spectrum.fundamentals_cm))),
        "spectral_field_status": (
            "SUB_WAVENUMBER_AGREEMENT_WITH_SAVED_QM_QUARTIC"
            if np.max(np.abs(spectrum.fundamentals_cm
                             - reference_spectrum.fundamentals_cm)) < 1.0
            else "FUNDAMENTALS_NOT_YET_CONVERGED"
        ),
        "cubic_max_difference_hartree_per_s3": float(np.max(np.abs(
            model_cubic - reference_cubic))),
        "quartic_max_difference_hartree_per_s4": float(np.max(np.abs(
            model_quartic - reference_quartic))),
        "diagonal_cubic_model": np.einsum("iii->i", model_cubic).tolist(),
        "diagonal_cubic_saved_qm": np.einsum("iii->i", reference_cubic).tolist(),
        "diagonal_quartic_model": np.einsum("iiii->i", model_quartic).tolist(),
        "diagonal_quartic_saved_qm": np.einsum("iiii->i", reference_quartic).tolist(),
        "support_diagnostics": {str(size): row for size, row in diagnostics.items()},
        "note": "The QM reference Hessian fixes F2 after frozen CM5/dispersion subtraction. Existing displaced QM energies, gradients and Hessians determine native c3/c4 terms through a symmetry-adapted, rank-certified fit with held-out validation. The later plus/minus two-delta energy/gradient points are external validation only; they do not select or fit terms. The saved QM quartic is an independent spectral comparison, never a fitting target.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({key: result[key] for key in (
        "train_points", "heldout_points", "selected_terms",
        "training_max_energy_residual_cm_1", "heldout",
    )}, indent=2))
