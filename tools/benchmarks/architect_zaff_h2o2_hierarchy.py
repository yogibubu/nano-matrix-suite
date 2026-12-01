#!/usr/bin/env python3
"""Compare native-variable ZAFF truncations with the saved H2O2 QM quartic field.

This is a local tensor benchmark. It uses the existing B3LYP/6-31G* ESALC-I
field, without requesting any new electronic-structure calculations.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations_with_replacement, permutations, product
import json
from math import cos, factorial, sin, sqrt
from pathlib import Path
import sys

import numpy as np
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp"
OUT = ROOT / "docs/reports/architect_zaff_h2o2_hierarchy_20261014.json"
HARTREE_TO_WAVENUMBER = 219474.6313632
N = 6
ZERO = (0,) * N
CHARGES = ROOT / "data/lcb26/enriched/PCS2/hydrogen_peroxide.cm5_mayer.json"


def multiply(left: dict[tuple[int, ...], float],
             right: dict[tuple[int, ...], float]) -> dict[tuple[int, ...], float]:
    result: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for a, av in left.items():
        for b, bv in right.items():
            powers = tuple(x + y for x, y in zip(a, b, strict=True))
            if sum(powers) <= 4:
                result[powers] += av * bv
    return dict(result)


def add_scaled(target: defaultdict[tuple[int, ...], float],
               source: dict[tuple[int, ...], float], scale: float) -> None:
    for powers, value in source.items():
        target[powers] += scale * value


def unit(index: int, power: int = 1) -> tuple[int, ...]:
    return tuple(power if i == index else 0 for i in range(N))


def inverse_coordinate_series(reference: np.ndarray):
    series = []
    slopes = []
    for index, value in enumerate(reference):
        if index < 3:  # native ZAFF inverse distance, 1/r
            d, e, f = -1 / value**2, 2 / value**3, -6 / value**4
        elif index < 5:  # native ZAFF cosine angle
            d, e, f = -sin(value), -cos(value), sin(value)
        else:  # local periodic Fourier chart, sin(phi-phi0)
            d, e, f = 1.0, 0.0, -1.0
        slopes.append(d)
        series.append({
            unit(index, 1): 1 / d,
            unit(index, 2): -e / (2 * d**3),
            unit(index, 3): e**2 / (2 * d**5) - f / (6 * d**4),
        })
    return series, np.asarray(slopes)


def tensor_polynomial(tensors: tuple[np.ndarray, ...],
                      coordinate_series: list[dict[tuple[int, ...], float]]):
    coefficients: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for order, tensor in enumerate(tensors, start=2):
        for indices in product(range(N), repeat=order):
            value = float(tensor[indices])
            if abs(value) < 1e-15:
                continue
            term = {ZERO: 1.0}
            for index in indices:
                term = multiply(term, coordinate_series[index])
            add_scaled(coefficients, term, value / factorial(order))
    return dict(coefficients)


def native_displacement(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    values = np.empty(N)
    values[:3] = 1 / (reference[:3] + x[:3]) - 1 / reference[:3]
    values[3:5] = np.cos(reference[3:5] + x[3:5]) - np.cos(reference[3:5])
    values[5] = np.sin(x[5])
    return values


def native_monomial_hessian(
    x: np.ndarray, reference: np.ndarray, transform: np.ndarray,
    powers: tuple[int, ...],
) -> np.ndarray:
    """Hessian of one native monomial at an acquired internal-coordinate point."""

    u = native_displacement(x, reference)
    first = np.empty(N)
    second = np.empty(N)
    first[:3] = -1 / (reference[:3] + x[:3])**2
    second[:3] = 2 / (reference[:3] + x[:3])**3
    first[3:5] = -np.sin(reference[3:5] + x[3:5])
    second[3:5] = -np.cos(reference[3:5] + x[3:5])
    first[5] = cos(x[5])
    second[5] = -sin(x[5])
    hessian = np.zeros((N, N))
    for i, power_i in enumerate(powers):
        if not power_i:
            continue
        others = np.prod([u[k]**powers[k] for k in range(N) if k != i])
        diagonal = power_i * u[i]**(power_i - 1) * second[i]
        if power_i > 1:
            diagonal += power_i * (power_i - 1) * u[i]**(power_i - 2) * first[i]**2
        hessian[i, i] = diagonal * others
        for j in range(i + 1, N):
            power_j = powers[j]
            if not power_j:
                continue
            outside = np.prod([u[k]**powers[k] for k in range(N) if k not in (i, j)])
            value = (power_i * power_j * u[i]**(power_i - 1)
                     * u[j]**(power_j - 1) * first[i] * first[j] * outside)
            hessian[i, j] = hessian[j, i] = value
    return transform.T @ hessian @ transform


def native_monomial_value_gradient(
    x: np.ndarray, reference: np.ndarray, transform: np.ndarray,
    powers: tuple[int, ...],
) -> tuple[float, np.ndarray]:
    """Energy basis value and dimensionless-mode gradient at a primitive point."""

    u = native_displacement(x, reference)
    first = np.empty(N)
    first[:3] = -1 / (reference[:3] + x[:3])**2
    first[3:5] = -np.sin(reference[3:5] + x[3:5])
    first[5] = cos(x[5])
    value = float(np.prod(u**powers))
    gradient_x = np.zeros(N)
    for i, power in enumerate(powers):
        if power:
            gradient_x[i] = (
                power * u[i]**(power - 1) * first[i]
                * np.prod([u[j]**powers[j] for j in range(N) if j != i])
            )
    return value, transform.T @ gradient_x


def quartic_value_gradient(
    tensors: tuple[np.ndarray, ...], q: np.ndarray,
) -> tuple[float, np.ndarray]:
    energy = (np.einsum("ij,i,j", tensors[0], q, q) / 2
              + np.einsum("ijk,i,j,k", tensors[1], q, q, q) / 6
              + np.einsum("ijkl,i,j,k,l", tensors[2], q, q, q, q) / 24)
    gradient = (tensors[0] @ q
                + np.einsum("ijk,j,k->i", tensors[1], q, q) / 2
                + np.einsum("ijkl,j,k,l->i", tensors[2], q, q, q) / 6)
    return float(energy), gradient


def quartic_hessian(tensors: tuple[np.ndarray, ...], q: np.ndarray) -> np.ndarray:
    return (tensors[0] + np.einsum("ijk,k->ij", tensors[1], q)
            + np.einsum("ijkl,k,l->ij", tensors[2], q, q) / 2)


def polynomial_value(coefficients: dict[tuple[int, ...], float],
                     values: np.ndarray, minimum_degree: int = 2) -> float:
    return sum(
        coefficient * float(np.prod(values**powers))
        for powers, coefficient in coefficients.items()
        if sum(powers) >= minimum_degree
    )


def native_q_series(reference: np.ndarray, transform: np.ndarray):
    """Taylor-expand the six physical ZAFF variables in dimensionless modes."""

    primitive = [
        {unit(j): float(transform[i, j]) for j in range(N)
         if abs(transform[i, j]) > 1.0e-15}
        for i in range(N)
    ]
    native = []
    for i, x in enumerate(primitive):
        terms: defaultdict[tuple[int, ...], float] = defaultdict(float)
        if i < 3:
            factors = (-1 / reference[i]**2, 1 / reference[i]**3,
                       -1 / reference[i]**4)
        elif i < 5:
            factors = (-sin(reference[i]), -cos(reference[i]) / 2,
                       sin(reference[i]) / 6)
        else:
            factors = (1.0, 0.0, -1 / 6)
        powered = {ZERO: 1.0}
        for factor in factors:
            powered = multiply(powered, x)
            add_scaled(terms, powered, factor)
        native.append(dict(terms))
    return primitive, native


def q_polynomial_tensors(
    reference: np.ndarray, transform: np.ndarray,
    depths: np.ndarray, alpha: np.ndarray, curvature: np.ndarray,
    slopes: np.ndarray, mixed_quadratic: dict,
    fitted_higher: dict, nb_tensors: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    """Reduce the fitted native ZAFF functions to exact local F2/F3/F4."""

    primitive, native = native_q_series(reference, transform)
    coefficients: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for i in range(3):
        powered = {ZERO: 1.0}
        for factor in (
            0.0, depths[i] * alpha[i]**2,
            -depths[i] * alpha[i]**3,
            7 * depths[i] * alpha[i]**4 / 12,
        ):
            powered = multiply(powered, primitive[i])
            add_scaled(coefficients, powered, factor)
    for i in (3, 4):
        add_scaled(coefficients, multiply(native[i], native[i]),
                   curvature[i] / (2 * slopes[i]**2))
    torsion_squared = multiply(primitive[5], primitive[5])
    add_scaled(coefficients, torsion_squared, curvature[5] / 2)
    add_scaled(coefficients, multiply(torsion_squared, torsion_squared),
               -curvature[5] / 24)
    for powers, factor in (*mixed_quadratic.items(), *fitted_higher.items()):
        term = {ZERO: 1.0}
        for i, exponent in enumerate(powers):
            for _ in range(exponent):
                term = multiply(term, native[i])
        add_scaled(coefficients, term, factor)
    add_scaled(coefficients, tensor_polynomial(
        nb_tensors, [{unit(i): 1.0} for i in range(N)]
    ), 1.0)
    tensors = [np.zeros((N,) * order) for order in (2, 3, 4)]
    for powers, coefficient in coefficients.items():
        order = sum(powers)
        if order not in (2, 3, 4):
            continue
        value = coefficient * np.prod([factorial(p) for p in powers])
        indices = tuple(i for i, power in enumerate(powers) for _ in range(power))
        for ordering in set(permutations(indices)):
            tensors[order - 2][ordering] = value
    return tuple(tensors)


def nonbonded_taylor(acquisition: dict, sonic_transform: np.ndarray):
    """Fit only higher derivatives; use analytic Cartesian E/G/H at the origin."""

    sys.path.insert(0, str(ROOT))
    from benchmarks.trinity_esalci_h2o2_b3lyp.compare import h2o2_chart

    charge_record = json.loads(CHARGES.read_text())
    charges = np.asarray(charge_record["cm5_charges_e"], dtype=float)
    geometry, _b, _reference = h2o2_chart(
        np.asarray(acquisition["optimized_geometry_angstrom"], dtype=float)
    )

    def cartesian(q: np.ndarray) -> np.ndarray:
        return np.asarray(geometry(sonic_transform @ q), dtype=float).reshape(-1)

    def components(q: np.ndarray):
        return nonbonded_cartesian_hessian_components(
            cartesian(q).reshape(4, 3), (8, 8, 1, 1),
            ((0, 1), (0, 2), (1, 3)),
            charges=charges, charge_source="LCB26_PBE0_CM5_FROZEN",
            electrostatic=True, uff_vdw=True,
            vdw_model="damped_exppe_from_uff",
            vdw_damping_scale=0.8, vdw_damping_exponent=24,
            one_four_scale=1.0, electrostatic_model="gaussian_erf_all_pairs",
            topology_scaling="collective_all_pairs",
        )

    origin = np.zeros(N)
    at_origin = components(origin)
    step = 2.0e-4
    identity = np.eye(N)
    jacobian = np.column_stack([
        (cartesian(step * row) - cartesian(-step * row)) / (2 * step)
        for row in identity
    ])
    coordinate_second = np.empty((N, N, 12))
    x0 = cartesian(origin)
    for i in range(N):
        coordinate_second[i, i] = (
            cartesian(step * identity[i]) - 2 * x0
            + cartesian(-step * identity[i])
        ) / step**2
        for j in range(i + 1, N):
            ei, ej = step * identity[i], step * identity[j]
            value = (
                cartesian(ei + ej) - cartesian(ei - ej)
                - cartesian(-ei + ej) + cartesian(-ei - ej)
            ) / (4 * step**2)
            coordinate_second[i, j] = coordinate_second[j, i] = value
    gradient = jacobian.T @ at_origin.total_gradient
    hessian = (jacobian.T @ at_origin.total @ jacobian
               + np.einsum("a,ija->ij", at_origin.total_gradient, coordinate_second))
    hessian = 0.5 * (hessian + hessian.T)

    multiindices = []
    for order in (3, 4):
        for indices in combinations_with_replacement(range(N), order):
            multiindices.append(tuple(indices.count(i) for i in range(N)))
    rng = np.random.default_rng(20261015)
    directions = rng.normal(size=(750, N))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = rng.uniform(0.05, 0.17, size=(750, 1))
    training = np.vstack((directions * radii, -directions * radii))
    scale = 0.16
    design = np.asarray([
        np.prod((training / scale)**powers, axis=1) for powers in multiindices
    ]).T
    origin_energy = at_origin.total_energy
    energy = np.asarray([components(q).total_energy for q in training])
    target = (energy - origin_energy - training @ gradient
              - np.einsum("ni,ij,nj->n", training, hessian, training) / 2)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    tensors = [np.zeros((N,) * order) for order in (3, 4)]
    for powers, coefficient in zip(multiindices, coefficients, strict=True):
        order = sum(powers)
        tensor_value = float(coefficient) * np.prod([
            factorial(power) for power in powers
        ]) / scale**order
        for indices in set(permutations(
            tuple(i for i, power in enumerate(powers) for _ in range(power))
        )):
            tensors[order - 3][indices] = tensor_value

    def energy_at(q: np.ndarray) -> float:
        return components(q).total_energy - origin_energy

    check_step = 2.0e-3
    numeric_gradient = np.asarray([
        (energy_at(check_step * row) - energy_at(-check_step * row))
        / (2 * check_step) for row in identity
    ])
    numeric_hessian = np.empty((N, N))
    for i in range(N):
        ei = check_step * identity[i]
        numeric_hessian[i, i] = (
            energy_at(ei) + energy_at(-ei)
        ) / check_step**2
        for j in range(i + 1, N):
            ej = check_step * identity[j]
            value = (
                energy_at(ei + ej) - energy_at(ei - ej)
                - energy_at(-ei + ej) + energy_at(-ei - ej)
            ) / (4 * check_step**2)
            numeric_hessian[i, j] = numeric_hessian[j, i] = value

    def expansion_at(q: np.ndarray) -> float:
        return (float(gradient @ q) + float(q @ hessian @ q) / 2
                + float(np.einsum("ijk,i,j,k", tensors[0], q, q, q)) / 6
                + float(np.einsum("ijkl,i,j,k,l", tensors[1], q, q, q, q)) / 24)

    validation_rng = np.random.default_rng(20261016)
    validation = validation_rng.normal(size=(128, N))
    validation *= (validation_rng.uniform(0.04, 0.24, size=(128, 1))
                   / np.linalg.norm(validation, axis=1, keepdims=True))
    expansion_errors_cm = np.asarray([
        (expansion_at(q) - energy_at(q)) * HARTREE_TO_WAVENUMBER
        for q in validation
    ])
    if np.max(np.abs(expansion_errors_cm)) > 1.0e-3:
        raise ValueError("nonbonded quartic extraction exceeds its validation tolerance")
    if np.max(np.abs(gradient - numeric_gradient)) > 1.0e-6 or np.max(
        np.abs(hessian - numeric_hessian)
    ) > 1.0e-6:
        raise ValueError("nonbonded analytic derivatives disagree with energy differences")

    return gradient, hessian, tensors[0], tensors[1], energy_at, {
        "charge_source": "LCB26_PBE0_CM5_FROZEN",
        "charges_e": charges.tolist(),
        "charge_geometry_sha256": charge_record["geometry_sha256"],
        "charge_electronic_level": charge_record["electronic_level"],
        "vdw_model": "damped_exppe_from_uff",
        "vdw_damping_scale": 0.8,
        "vdw_damping_exponent": 24,
        "electrostatic_model": "gaussian_erf_all_pairs",
        "electrostatic_reference_energy_hartree": at_origin.electrostatic_energy,
        "vdw_reference_energy_hartree": at_origin.uff_vdw_energy,
        "taylor_training_count": len(training),
        "analytic_cartesian_hessian_used": True,
        "gradient_max_difference_from_energy_stencil_hartree_per_q": float(
            np.max(np.abs(gradient - numeric_gradient))
        ),
        "hessian_max_difference_from_energy_stencil_hartree_per_q2": float(
            np.max(np.abs(hessian - numeric_hessian))
        ),
        "taylor_validation_count": len(validation),
        "taylor_validation_rmse_cm": float(np.sqrt(np.mean(expansion_errors_cm**2))),
        "taylor_validation_max_abs_error_cm": float(np.max(np.abs(expansion_errors_cm))),
    }


def run() -> dict[str, object]:
    with np.load(DATA / "full_analytic_dipole_field.npz") as stored:
        modal_tensors = tuple(np.asarray(stored[f"esalci_{name}"], dtype=float)
                          for name in ("harmonic_sonic", "cubic_sonic", "quartic_sonic"))
        kinetic = {
            name: np.asarray(stored[f"esalci_{name}"], dtype=float)
            for name in ("metric_sonic", "metric_first_sonic", "metric_second_sonic")
        }
        pseudopotential = float(stored["esalci_pseudopotential_cm"])
    acquisition = json.loads((DATA / "comparison_single_mode.json").read_text())
    reference = np.asarray(acquisition["reference_internals_bohr_rad"], dtype=float)
    sonic_transform = np.asarray(
        acquisition["esalci_acquisition"]["sonic_displacements_per_dimensionless_mode"],
        dtype=float,
    )
    # The acquired rows are (OH1+OH2)/sqrt(2), (OH1-OH2)/sqrt(2), OO,
    # (angle1+angle2)/sqrt(2), (angle1-angle2)/sqrt(2), and torsion.
    # ZAFF's native functions instead act on the physical primitive values.
    primitive_from_sonic = np.eye(N)
    primitive_from_sonic[:2, :2] = np.asarray(((1, 1), (1, -1))) / sqrt(2)
    primitive_from_sonic[3:5, 3:5] = np.asarray(((1, 1), (1, -1))) / sqrt(2)
    transform = primitive_from_sonic @ sonic_transform
    frequencies_cm = np.sqrt(np.diag(modal_tensors[0])) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies_cm * HARTREE_TO_WAVENUMBER) / HESSIAN_EIGENVALUE_TO_CM
    qm_tensors_q = (
        modal_tensors[0] / np.outer(gamma, gamma),
        modal_tensors[1] / np.einsum("i,j,k->ijk", gamma, gamma, gamma),
        modal_tensors[2] / np.einsum("i,j,k,l->ijkl", gamma, gamma, gamma, gamma),
    )
    nb_gradient_q, nb_hessian_q, nb_cubic_q, nb_quartic_q, nb_energy, nb_audit = (
        nonbonded_taylor(acquisition, sonic_transform)
    )
    tensors_q = tuple(
        qm - nb for qm, nb in zip(
            qm_tensors_q, (nb_hessian_q, nb_cubic_q, nb_quartic_q), strict=True
        )
    )
    inverse = np.linalg.inv(transform)
    tensors_s = (
        np.einsum("ij,ia,jb->ab", tensors_q[0], inverse, inverse),
        np.einsum("ijk,ia,jb,kc->abc", tensors_q[1], inverse, inverse, inverse),
        np.einsum("ijkl,ia,jb,kc,ld->abcd", tensors_q[2],
                  inverse, inverse, inverse, inverse),
    )
    coordinate_series, slopes = inverse_coordinate_series(reference)
    qm_native = tensor_polynomial(tensors_s, coordinate_series)
    quadratic = {power: value for power, value in qm_native.items() if sum(power) == 2}
    # Fixed library depth for O-H and O-O: MM3 Morse catalog entries 6/21 and 6/6.
    # These are native ZAFF library priors; the reference QM curvature fixes alpha.
    from matrix_architect.mm3_morse import load_mm3_morse_catalog

    catalog = load_mm3_morse_catalog()
    depths = np.asarray((
        next(entry.d_e_hartree for entry in catalog.entries if entry.pair == (6, 21)),
        next(entry.d_e_hartree for entry in catalog.entries if entry.pair == (6, 21)),
        next(entry.d_e_hartree for entry in catalog.entries if entry.pair == (6, 6)),
    ))
    curvature = np.diag(tensors_s[0])
    if np.any(curvature <= 0):
        raise ValueError("H2O2 primitive diagonal has a nonpositive curvature")
    alpha = np.sqrt(curvature[:3] / (2 * depths))
    diagonal_series: defaultdict[tuple[int, ...], float] = defaultdict(float)
    for index in range(3):
        # D(1-exp(-alpha*x))^2 through fourth order.
        x = coordinate_series[index]
        for power, coefficient in (
            (2, depths[index] * alpha[index]**2),
            (3, -depths[index] * alpha[index]**3),
            (4, 7 * depths[index] * alpha[index]**4 / 12),
        ):
            term = {ZERO: 1.0}
            for _ in range(power):
                term = multiply(term, x)
            add_scaled(diagonal_series, term, coefficient)
    for index in (3, 4):
        diagonal_series[unit(index, 2)] += curvature[index] / (2 * slopes[index]**2)
    x = coordinate_series[5]
    for power, coefficient in ((2, curvature[5] / 2), (4, -curvature[5] / 24)):
        term = {ZERO: 1.0}
        for _ in range(power):
            term = multiply(term, x)
        add_scaled(diagonal_series, term, coefficient)
    mixed_quadratic = {
        power: value for power, value in quadratic.items()
        if sum(p > 0 for p in power) > 1
    }
    residual_high = {
        power: value - diagonal_series.get(power, 0.0)
        for power, value in qm_native.items()
        if sum(power) in (3, 4)
    }

    def levels(q: np.ndarray) -> tuple[float, float, float, float]:
        x = transform @ q
        u = native_displacement(x, reference)
        baseline = float(np.sum(depths * (1 - np.exp(-alpha * x[:3]))**2))
        baseline += sum(
            curvature[i] * u[i]**2 / (2 * slopes[i]**2) for i in (3, 4)
        )
        baseline += curvature[5] * (1 - cos(x[5]))
        z2 = baseline + polynomial_value(mixed_quadratic, u)
        z3 = z2 + polynomial_value(residual_high, u, minimum_degree=3)
        linear_local = -float(nb_gradient_q @ q)
        total_qm = sum(
            np.einsum("ij,i,j", qm_tensors_q[0], q, q) / 2
            if order == 2 else
            np.einsum("ijk,i,j,k", qm_tensors_q[1], q, q, q) / 6
            if order == 3 else
            np.einsum("ijkl,i,j,k,l", qm_tensors_q[2], q, q, q, q) / 24
            for order in (2, 3, 4)
        )
        restored_nonbonded = nb_energy(q)
        return (
            total_qm,
            linear_local + baseline + restored_nonbonded,
            linear_local + z2 + restored_nonbonded,
            linear_local + z3 + restored_nonbonded,
        )

    points = []
    for i in range(N):
        for sign in (-1, 1):
            q = np.zeros(N)
            q[i] = sign * 0.16
            points.append(q)
    for i in range(N):
        for j in range(i + 1, N):
            for sign in (-1, 1):
                q = np.zeros(N)
                q[i], q[j] = 0.16 / sqrt(2), sign * 0.16 / sqrt(2)
                points.append(q)
    values = np.asarray([levels(q) for q in points])
    errors = (values[:, 1:] - values[:, :1]) * HARTREE_TO_WAVENUMBER
    high_terms = sorted(residual_high.items())
    native_points = np.asarray([
        native_displacement(transform @ q, reference) for q in points
    ])
    columns = np.asarray([
        coefficient * np.prod(native_points**powers, axis=1)
        for powers, coefficient in high_terms
    ]).T
    importance = np.max(np.abs(columns), axis=0)
    ranking = np.argsort(-importance, kind="stable")
    selected = np.zeros(len(points))
    selected_indices: list[int] = []
    for index in ranking:
        if np.max(np.abs((values[:, 2] + selected - values[:, 0])
                         * HARTREE_TO_WAVENUMBER)) <= 0.1:
            break
        selected += columns[:, index]
        selected_indices.append(int(index))
    selected_error = (values[:, 2] + selected - values[:, 0]) * HARTREE_TO_WAVENUMBER
    # The sparse mask is fixed above. These points are independent of its selection.
    rng = np.random.default_rng(20261014)
    holdout = rng.normal(size=(256, N))
    holdout *= (rng.uniform(0.04, 0.24, size=(256, 1))
                / np.linalg.norm(holdout, axis=1, keepdims=True))
    holdout_values = np.asarray([levels(q) for q in holdout])
    holdout_native = np.asarray([
        native_displacement(transform @ q, reference) for q in holdout
    ])
    selected_holdout = np.asarray([
        sum(high_terms[index][1] * float(np.prod(u**high_terms[index][0]))
            for index in selected_indices)
        for u in holdout_native
    ])
    holdout_errors = (holdout_values[:, 1:] - holdout_values[:, :1]) * HARTREE_TO_WAVENUMBER
    selected_holdout_error = (
        holdout_values[:, 2] + selected_holdout - holdout_values[:, 0]
    ) * HARTREE_TO_WAVENUMBER
    if np.max(np.abs(selected_holdout_error)) > 0.35:
        raise ValueError("selected ZAFF3 field exceeds the H2O2 energy tolerance")

    from matrix_trinity import SonicVPT2Input, solve_sonic_gvpt2

    def solve(tensors: tuple[np.ndarray, ...]) -> tuple[list[float], list[float]]:
        modal = (
            tensors[0] * np.outer(gamma, gamma),
            tensors[1] * np.einsum("i,j,k->ijk", gamma, gamma, gamma),
            tensors[2] * np.einsum("i,j,k,l->ijkl", gamma, gamma, gamma, gamma),
        )
        field = SonicVPT2Input(
            harmonic_sonic=modal[0], cubic_sonic=modal[1], quartic_sonic=modal[2],
            **kinetic, pseudopotential_cm=pseudopotential,
        )
        result = solve_sonic_gvpt2(
            field, max_quanta=2, max_states=30, resonance_policy="none"
        )
        return result.frequencies_cm.tolist(), result.fundamentals_cm.tolist()

    nb_tensors = (nb_hessian_q, nb_cubic_q, nb_quartic_q)
    model_tensors = {
        "ZAFF1": q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            {}, {}, nb_tensors,
        ),
        "ZAFF2": q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, {}, nb_tensors,
        ),
        "ZAFF3_selected": q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, dict(high_terms[index] for index in selected_indices),
            nb_tensors,
        ),
        "ZAFF3_complete": q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, residual_high, nb_tensors,
        ),
    }
    harmonic_qm, fundamental_qm = solve(qm_tensors_q)
    spectra = {"QM_quartic": {
        "harmonic_cm": harmonic_qm,
        "fundamentals_cm": fundamental_qm,
    }}
    for name, tensors in model_tensors.items():
        harmonic, fundamental = solve(tensors)
        spectra[name] = {
            "harmonic_cm": harmonic,
            "fundamentals_cm": fundamental,
            "fundamental_difference_from_qm_cm": (
                np.asarray(fundamental) - np.asarray(fundamental_qm)
            ).tolist(),
            "maximum_force_constant_difference_from_qm": [
                float(np.max(np.abs(model - qm)))
                for model, qm in zip(tensors, qm_tensors_q, strict=True)
            ],
        }
    # Blind acquisition experiment: the saved QM quartic supplies displaced
    # Hessians as a stand-in for electronic jobs, but its cubic/quartic
    # coefficients do not enter the regression or the choice of fit terms.
    candidate_powers = [
        tuple(indices.count(i) for i in range(N))
        for degree in (3, 4)
        for indices in combinations_with_replacement(range(N), degree)
        if len(set(indices)) <= 3
    ]
    baseline_tensors = model_tensors["ZAFF2"]
    upper = np.triu_indices(N)
    internal_inverse = np.linalg.inv(transform)
    acquired = []
    for i in range(N):
        step = 0.16 / np.linalg.norm(internal_inverse[:, i])
        for sign in (-1, 1):
            x = np.zeros(N)
            x[i] = sign * step
            acquired.append(x)
    design = []
    observations = []
    for x in acquired:
        q = internal_inverse @ x
        target = quartic_hessian(qm_tensors_q, q) - quartic_hessian(baseline_tensors, q)
        observations.extend(target[upper])
        design.extend(np.asarray([
            native_monomial_hessian(x, reference, transform, powers)[upper]
            for powers in candidate_powers
        ]).T)
    design = np.asarray(design)
    observations = np.asarray(observations)
    scales = np.linalg.norm(design, axis=0)
    identifiable = scales > 1.0e-14
    scaled_design = design[:, identifiable] / scales[identifiable]
    scaled_coefficients, *_ = np.linalg.lstsq(
        scaled_design, observations, rcond=1.0e-10
    )
    acquired_coefficients = np.zeros(len(candidate_powers))
    acquired_coefficients[identifiable] = scaled_coefficients / scales[identifiable]
    acquired_tensors = q_polynomial_tensors(
        reference, transform, depths, alpha, curvature, slopes,
        mixed_quadratic,
        dict(zip(candidate_powers, acquired_coefficients, strict=True)),
        nb_tensors,
    )
    _acquired_harmonic, acquired_fundamentals = solve(acquired_tensors)
    point_acquisition = {
        "acquisition_source": (
            "displaced Hessians evaluated on the saved QM quartic as a proxy; "
            "no new electronic-structure jobs"
        ),
        "selection_objective": "fit displaced Hessians without reference spectral targets",
        "training_displaced_hessian_count": len(acquired),
        "candidate_high_order_term_count": len(candidate_powers),
        "identifiable_term_count": int(np.count_nonzero(identifiable)),
        "design_rank": int(np.linalg.matrix_rank(scaled_design, tol=1.0e-10)),
        "fundamentals_cm": acquired_fundamentals,
        "fundamental_difference_from_qm_cm": (
            np.asarray(acquired_fundamentals) - fundamental_qm
        ).tolist(),
    }
    identifiable_indices = np.flatnonzero(identifiable)
    point_ranking = identifiable_indices[np.argsort(
        -np.abs(scaled_coefficients), kind="stable"
    )]
    point_fit_candidates = []
    for count in (30, 50, 70, 85, 100, 120, 140, 167):
        mask = point_ranking[:count]
        matrix = design[:, mask]
        norms = np.linalg.norm(matrix, axis=0)
        fit_scaled, *_ = np.linalg.lstsq(
            matrix / norms, observations, rcond=1.0e-10
        )
        fit_coefficients = fit_scaled / norms
        fitted_terms = {
            candidate_powers[index]: float(coefficient)
            for index, coefficient in zip(mask, fit_coefficients, strict=True)
        }
        fitted_tensors = q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, fitted_terms, nb_tensors,
        )
        _harmonic, fitted_fundamentals = solve(fitted_tensors)
        heldout_hessian_error = max(
            float(np.max(np.abs(
                quartic_hessian(qm_tensors_q, q)
                - quartic_hessian(fitted_tensors, q)
            ))) for q in holdout
        )
        heldout_high = np.asarray([
            polynomial_value(fitted_terms, u, minimum_degree=3)
            for u in holdout_native
        ])
        heldout_energy_error = (
            holdout_values[:, 2] + heldout_high - holdout_values[:, 0]
        ) * HARTREE_TO_WAVENUMBER
        point_fit_candidates.append({
            "higher_term_count": count,
            "fundamentals_cm": fitted_fundamentals,
            "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
                np.asarray(fitted_fundamentals) - fundamental_qm
            ))),
            "maximum_holdout_hessian_error_hartree_per_q2": heldout_hessian_error,
            "maximum_holdout_energy_error_cm": float(np.max(np.abs(heldout_energy_error))),
            "training_hessian_rmse_hartree_per_q2": float(np.sqrt(np.mean(
                (matrix @ fit_coefficients - observations)**2
            ))),
        })
    point_acquisition["ranked_sparse_candidates"] = point_fit_candidates
    pursuit_columns = scaled_design
    pursuit_observations = observations.copy()
    pursuit_support: list[int] = []
    pursuit_candidates = []
    pursuit_residual = pursuit_observations.copy()
    checkpoints = {50, 70, 85, 100, 120}
    for count in range(1, 121):
        correlations = np.abs(pursuit_columns.T @ pursuit_residual)
        correlations[pursuit_support] = -1.0
        chosen = int(np.argmax(correlations))
        pursuit_support.append(chosen)
        pursuit_scaled, *_ = np.linalg.lstsq(
            pursuit_columns[:, pursuit_support], pursuit_observations,
            rcond=1.0e-10,
        )
        pursuit_residual = (pursuit_observations
                            - pursuit_columns[:, pursuit_support] @ pursuit_scaled)
        if count not in checkpoints:
            continue
        support_indices = identifiable_indices[pursuit_support]
        fitted_terms = {
            candidate_powers[index]: float(coefficient / scales[index])
            for index, coefficient in zip(
                support_indices, pursuit_scaled, strict=True
            )
        }
        fitted_tensors = q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, fitted_terms, nb_tensors,
        )
        _harmonic, fitted_fundamentals = solve(fitted_tensors)
        heldout_hessian_error = max(
            float(np.max(np.abs(
                quartic_hessian(qm_tensors_q, q)
                - quartic_hessian(fitted_tensors, q)
            ))) for q in holdout
        )
        heldout_high = np.asarray([
            polynomial_value(fitted_terms, u, minimum_degree=3)
            for u in holdout_native
        ])
        heldout_energy_error = (
            holdout_values[:, 2] + heldout_high - holdout_values[:, 0]
        ) * HARTREE_TO_WAVENUMBER
        pursuit_candidates.append({
            "higher_term_count": count,
            "fundamentals_cm": fitted_fundamentals,
            "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
                np.asarray(fitted_fundamentals) - fundamental_qm
            ))),
            "maximum_holdout_hessian_error_hartree_per_q2": heldout_hessian_error,
            "maximum_holdout_energy_error_cm": float(np.max(np.abs(heldout_energy_error))),
            "training_hessian_rmse_hartree_per_q2": float(np.sqrt(np.mean(
                pursuit_residual**2
            ))),
            "retained_native_powers": [list(powers) for powers in fitted_terms],
        })
    point_acquisition["orthogonal_pursuit_candidates"] = pursuit_candidates
    # Cheaper constructive route: request energy and Cartesian gradients at
    # single-primitive points, then at pair points. Their q gradients are only
    # used here because the stored quartic is already expressed in q; a real
    # acquisition uses LINK/SMITH to transform the backend Cartesian gradient.
    energy_gradient_points = []
    acquisition_step = 0.08
    primitive_steps = np.asarray([
        acquisition_step / np.linalg.norm(internal_inverse[:, i]) for i in range(N)
    ])
    for i in range(N):
        for multiplier in (-2, -1, 1, 2):
            x = np.zeros(N)
            x[i] = multiplier * primitive_steps[i]
            energy_gradient_points.append(x)
    pair_ranking = sorted(
        combinations_with_replacement(range(N), 2),
        key=lambda pair: (
            -abs(tensors_s[0][pair[0], pair[1]])
            / sqrt(curvature[pair[0]] * curvature[pair[1]]), pair
        ),
    )
    pair_ranking = [pair for pair in pair_ranking if pair[0] != pair[1]]
    for i, j in pair_ranking:
        for sign_i, sign_j in product((-1, 1), repeat=2):
            x = np.zeros(N)
            x[i] = sign_i * primitive_steps[i] / sqrt(2)
            x[j] = sign_j * primitive_steps[j] / sqrt(2)
            energy_gradient_points.append(x)
    eg_design = []
    eg_observations = []
    for x in energy_gradient_points:
        q = internal_inverse @ x
        qm_energy, qm_gradient = quartic_value_gradient(qm_tensors_q, q)
        base_energy, base_gradient = quartic_value_gradient(baseline_tensors, q)
        eg_observations.extend(((qm_energy - base_energy) / acquisition_step,
                                *(qm_gradient - base_gradient)))
        columns = [
            native_monomial_value_gradient(x, reference, transform, powers)
            for powers in candidate_powers
        ]
        eg_design.extend(np.asarray([
            (value / acquisition_step, *gradient) for value, gradient in columns
        ]).T)
    eg_design = np.asarray(eg_design)
    eg_observations = np.asarray(eg_observations)
    eg_scales = np.linalg.norm(eg_design, axis=0)
    eg_columns = eg_design / eg_scales
    eg_full_scaled, *_ = np.linalg.lstsq(
        eg_columns, eg_observations, rcond=1.0e-10
    )
    eg_full_terms = {
        powers: float(coefficient / scale)
        for powers, coefficient, scale in zip(
            candidate_powers, eg_full_scaled, eg_scales, strict=True
        )
    }
    eg_full_tensors = q_polynomial_tensors(
        reference, transform, depths, alpha, curvature, slopes,
        mixed_quadratic, eg_full_terms, nb_tensors,
    )
    _harmonic, eg_full_fundamentals = solve(eg_full_tensors)
    pair_acquisition_candidates = []
    for pair_count in (5, 10, 15):
        row_count = (24 + 4 * pair_count) * (N + 1)
        subset_design = eg_design[:row_count]
        subset_observations = eg_observations[:row_count]
        subset_scales = np.linalg.norm(subset_design, axis=0)
        active = subset_scales > 1.0e-14
        subset_columns = subset_design[:, active] / subset_scales[active]
        subset_full, *_ = np.linalg.lstsq(
            subset_columns, subset_observations, rcond=1.0e-10
        )
        active_indices = np.flatnonzero(active)
        order = np.argsort(-np.abs(subset_full), kind="stable")
        support = active_indices[order[:min(120, len(order))]]
        refit, *_ = np.linalg.lstsq(
            subset_design[:, support] / subset_scales[support],
            subset_observations, rcond=1.0e-10,
        )
        terms = {
            candidate_powers[index]: float(coefficient / subset_scales[index])
            for index, coefficient in zip(support, refit, strict=True)
        }
        tensors = q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, terms, nb_tensors,
        )
        _harmonic, fundamentals = solve(tensors)
        pair_acquisition_candidates.append({
            "pair_count": pair_count,
            "energy_gradient_point_count": 24 + 4 * pair_count,
            "fitted_higher_term_count": len(support),
            "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
                np.asarray(fundamentals) - fundamental_qm
            ))),
            "fundamentals_cm": fundamentals,
            "retained_native_powers": [list(powers) for powers in terms],
        })
    eg_support: list[int] = []
    eg_residual = eg_observations.copy()
    eg_candidates = []
    for count in range(1, 121):
        correlations = np.abs(eg_columns.T @ eg_residual)
        correlations[eg_support] = -1.0
        chosen = int(np.argmax(correlations))
        eg_support.append(chosen)
        eg_scaled, *_ = np.linalg.lstsq(
            eg_columns[:, eg_support], eg_observations, rcond=1.0e-10
        )
        eg_residual = eg_observations - eg_columns[:, eg_support] @ eg_scaled
        if count not in (50, 70, 85, 100, 120):
            continue
        eg_terms = {
            candidate_powers[index]: float(coefficient / eg_scales[index])
            for index, coefficient in zip(eg_support, eg_scaled, strict=True)
        }
        eg_tensors = q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, eg_terms, nb_tensors,
        )
        _harmonic, eg_fundamentals = solve(eg_tensors)
        heldout_energy = np.asarray([
            polynomial_value(eg_terms, u, minimum_degree=3)
            for u in holdout_native
        ])
        heldout_energy_error = (
            holdout_values[:, 2] + heldout_energy - holdout_values[:, 0]
        ) * HARTREE_TO_WAVENUMBER
        heldout_hessian_error = max(
            float(np.max(np.abs(
                quartic_hessian(qm_tensors_q, q)
                - quartic_hessian(eg_tensors, q)
            ))) for q in holdout
        )
        eg_candidates.append({
            "higher_term_count": count,
            "fundamentals_cm": eg_fundamentals,
            "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
                np.asarray(eg_fundamentals) - fundamental_qm
            ))),
            "maximum_holdout_energy_error_cm": float(np.max(np.abs(heldout_energy_error))),
            "maximum_holdout_hessian_error_hartree_per_q2": heldout_hessian_error,
            "training_energy_gradient_rmse": float(np.sqrt(np.mean(eg_residual**2))),
            "retained_native_powers": [list(powers) for powers in eg_terms],
        })
    point_acquisition["energy_gradient_acquisition"] = {
        "source": "saved QM quartic used only as a synthetic point evaluator",
        "single_primitive_point_count": 24,
        "pair_primitive_point_count": 60,
        "pair_priority_from_corrected_harmonic_coupling": [
            list(pair) for pair in pair_ranking
        ],
        "base_dimensionless_displacement": acquisition_step,
        "selection_objective": "energy and gradient residuals, without spectral targets",
        "design_rank": int(np.linalg.matrix_rank(eg_columns, tol=1.0e-10)),
        "full_basis_maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
            np.asarray(eg_full_fundamentals) - fundamental_qm
        ))),
        "pair_acquisition_candidates": pair_acquisition_candidates,
        "candidates": eg_candidates,
    }
    preliminary_fundamentals = np.asarray(eg_candidates[-1]["fundamentals_cm"])
    harmonic = np.asarray(spectra["ZAFF2"]["harmonic_cm"])
    anharmonic_mode_indices = np.argsort(
        -np.abs(preliminary_fundamentals - harmonic), kind="stable"
    )[:3]
    normal_mode_step = 2 * acquisition_step
    normal_mode_design = []
    normal_mode_observations = []
    for mode in anharmonic_mode_indices:
        for sign in (-1, 1):
            q = np.zeros(N)
            q[mode] = sign * normal_mode_step
            x = transform @ q
            qm_energy, qm_gradient = quartic_value_gradient(qm_tensors_q, q)
            base_energy, base_gradient = quartic_value_gradient(baseline_tensors, q)
            normal_mode_observations.extend((
                (qm_energy - base_energy) / acquisition_step,
                *(qm_gradient - base_gradient),
            ))
            columns = [
                native_monomial_value_gradient(x, reference, transform, powers)
                for powers in candidate_powers
            ]
            normal_mode_design.extend(np.asarray([
                (value / acquisition_step, *gradient)
                for value, gradient in columns
            ]).T)
    normal_mode_design = np.asarray(normal_mode_design)
    support = np.asarray(eg_support)
    augmented_design = np.vstack((
        eg_columns[:, support],
        normal_mode_design[:, support] / eg_scales[support],
    ))
    augmented_observations = np.concatenate((
        eg_observations, np.asarray(normal_mode_observations),
    ))
    augmented_scaled, *_ = np.linalg.lstsq(
        augmented_design, augmented_observations, rcond=1.0e-10
    )
    augmented_terms = {
        candidate_powers[index]: float(coefficient / eg_scales[index])
        for index, coefficient in zip(support, augmented_scaled, strict=True)
    }
    augmented_tensors = q_polynomial_tensors(
        reference, transform, depths, alpha, curvature, slopes,
        mixed_quadratic, augmented_terms, nb_tensors,
    )
    _harmonic, augmented_fundamentals = solve(augmented_tensors)
    augmented_heldout_high = np.asarray([
        polynomial_value(augmented_terms, u, minimum_degree=3)
        for u in holdout_native
    ])
    augmented_heldout_error = (
        holdout_values[:, 2] + augmented_heldout_high - holdout_values[:, 0]
    ) * HARTREE_TO_WAVENUMBER
    point_acquisition["energy_gradient_acquisition"]["normal_mode_2delta_refinement"] = {
        "selection": "three largest preliminary absolute anharmonic shifts",
        "selected_zero_based_mode_indices": anharmonic_mode_indices.tolist(),
        "signed_point_count": 2 * len(anharmonic_mode_indices),
        "dimensionless_displacement": normal_mode_step,
        "higher_term_count": len(support),
        "fundamentals_cm": augmented_fundamentals,
        "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
            np.asarray(augmented_fundamentals) - fundamental_qm
        ))),
        "maximum_holdout_energy_error_cm": float(np.max(np.abs(
            augmented_heldout_error
        ))),
    }
    eg_ranking = np.argsort(-np.abs(eg_full_scaled), kind="stable")
    eg_ranked_candidates = []
    for count in (70, 85, 100, 120, 140):
        support = eg_ranking[:count]
        coefficients, *_ = np.linalg.lstsq(
            eg_columns[:, support], eg_observations, rcond=1.0e-10
        )
        terms = {
            candidate_powers[index]: float(coefficient / eg_scales[index])
            for index, coefficient in zip(support, coefficients, strict=True)
        }
        tensors = q_polynomial_tensors(
            reference, transform, depths, alpha, curvature, slopes,
            mixed_quadratic, terms, nb_tensors,
        )
        _harmonic, fundamentals = solve(tensors)
        eg_ranked_candidates.append({
            "higher_term_count": count,
            "maximum_fundamental_difference_from_qm_cm": float(np.max(np.abs(
                np.asarray(fundamentals) - fundamental_qm
            ))),
            "fundamentals_cm": fundamentals,
            "training_energy_gradient_rmse": float(np.sqrt(np.mean(
                (eg_columns[:, support] @ coefficients - eg_observations)**2
            ))),
            "retained_native_powers": [list(powers) for powers in terms],
        })
    point_acquisition["energy_gradient_acquisition"]["ranked_candidates"] = (
        eg_ranked_candidates
    )
    report = {
        "schema": "matrix.architect.zaff_h2o2_residual_hierarchy.v2",
        "molecule": "H2O2",
        "reference": "B3LYP/6-31G* complete ESALC-I cubic/quartic field",
        "source_field": "benchmarks/trinity_esalci_h2o2_b3lyp/full_analytic_dipole_field.npz",
        "scope": "QM field minus frozen Gaussian electrostatics and damped UFF Exp-PE; local native-variable tensor fit, with exact nonbonded energy restored at each point",
        "nonbonded": nb_audit,
        "reference_internals_bohr_rad": reference.tolist(),
        "library_morse_depths_hartree": depths.tolist(),
        "morse_alpha_per_bohr": alpha.tolist(),
        "sample_count": len(points),
        "maximum_displacement_dimensionless": 0.16,
        "levels": {
            name: {
                "harmonic_hessian_max_error_hartree_per_q2": (
                    float(np.max(np.abs(
                        transform.T @ np.diag(curvature) @ transform - tensors_q[0]
                    ))) if name == "ZAFF1" else 0.0
                ),
                "energy_rmse_cm": float(np.sqrt(np.mean(errors[:, index]**2))),
                "energy_max_abs_error_cm": float(np.max(np.abs(errors[:, index]))),
                "holdout_energy_rmse_cm": float(np.sqrt(np.mean(holdout_errors[:, index]**2))),
                "holdout_energy_max_abs_error_cm": float(np.max(np.abs(holdout_errors[:, index]))),
            }
            for index, name in enumerate(("ZAFF1", "ZAFF2", "ZAFF3"))
        },
        "native_mixed_quadratic_count": len(mixed_quadratic),
        "native_fitted_cubic_quartic_count": len(residual_high),
        "selected_cubic_quartic_count_for_0p1_cm_training_max": len(selected_indices),
        "selected_energy_rmse_cm": float(np.sqrt(np.mean(selected_error**2))),
        "selected_energy_max_abs_error_cm": float(np.max(np.abs(selected_error))),
        "holdout_count": len(holdout),
        "holdout_maximum_displacement_dimensionless": 0.24,
        "selected_holdout_energy_rmse_cm": float(np.sqrt(np.mean(selected_holdout_error**2))),
        "selected_holdout_energy_max_abs_error_cm": float(np.max(np.abs(selected_holdout_error))),
        "selected_holdout_energy_tolerance_cm": 0.35,
        "selected_holdout_energy_gate_passed": bool(
            np.max(np.abs(selected_holdout_error)) <= 0.35
        ),
        "anharmonic_frequency_comparison": {
            "method": "TRINITY GVPT2, identical ESALC-I G/Gprime/Gsecond and pseudopotential",
            "resonance_policy": "none",
            "spectra": spectra,
            "single_internal_point_acquisition": point_acquisition,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
