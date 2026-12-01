"""Six-coordinate Galerkin control for the fixed ESALC-I H2O2 field.

Five small-amplitude internal coordinates use one fixed harmonic basis.  The
torsion uses both sheets of cos(phi) on a periodic grid.  The potential is the
single minimum quartic plus a pure torsional higher-order correction; no
transverse coefficient is fitted as a function of phi.  The kinetic metric is
geometric along the torsion and retains the archived G' and G'' bath terms.
"""

import bootstrap  # noqa: F401

from collections import defaultdict
from itertools import product
import json

import numpy as np
from scipy.sparse import block_diag, csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import sonic_rovibrational_metric
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS

from benchmarks.trinity_esalci_h2o2_b3lyp.compare import MASSES, h2o2_chart
from h2o2_fixed_internal_quartic import (
    FIELD, FIELD_REPORT, ROOT, _raw_internal_force_tensors, build_model,
    scanned_torsion_profile_cm,
)


def _bath_basis(cap: int):
    states = np.array([state for state in product(range(cap + 1), repeat=5)
                       if sum(state) <= cap], dtype=int)
    size = cap + 7  # prevent boundary errors in quartic and p q^2 p integrals
    lowering = np.zeros((size, size))
    for level in range(1, size):
        lowering[level - 1, level] = np.sqrt(level)
    q = (lowering + lowering.T) / np.sqrt(2)
    p = 1j * (lowering.T - lowering) / np.sqrt(2)
    qpowers = [np.eye(size)]
    for _ in range(4):
        qpowers.append(qpowers[-1] @ q)

    def matrix(exponents, left=None, right=None):
        result = np.ones((len(states), len(states)), dtype=complex)
        for axis, exponent in enumerate(exponents):
            local = qpowers[exponent]
            if left == axis:
                local = p @ local
            if right == axis:
                local = local @ p
            levels = states[:, axis]
            result *= local[levels[:, None], levels[None, :]]
        return csr_matrix(result)

    return states, matrix


def _bath_transform():
    reference = json.loads((ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp/"
                            "comparison_single_mode.json").read_text())
    geometry, _, _ = h2o2_chart(np.asarray(reference["optimized_geometry_angstrom"]))
    g0 = sonic_rovibrational_metric(geometry, np.zeros(6), MASSES)[:6, :6]
    f2 = _raw_internal_force_tensors()[0]
    values, vectors = np.linalg.eigh(g0[:5, :5])
    half = (vectors * np.sqrt(values)) @ vectors.T
    eigenvalues, eigenvectors = np.linalg.eigh(half @ f2[:5, :5] @ half)
    if np.min(eigenvalues) <= 0:
        raise ValueError("the five-mode harmonic bath is unstable")
    frequencies = np.sqrt(eigenvalues) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    displacement = half @ eigenvectors / gamma
    jacobian = np.eye(6)
    jacobian[:5, :5] = displacement
    return geometry, frequencies, jacobian, g0


def _potential_by_z(model, displacement, *, include_high_torsion=True):
    """Transform bath monomials once; retain the original fixed internal field."""
    rotated = defaultdict(float)
    for exponents, coefficient in model.coefficients_hartree.items():
        terms = {(0, 0, 0, 0, 0): coefficient * CM_PER_HARTREE}
        for internal, power in enumerate(exponents[:5]):
            for _ in range(power):
                next_terms = defaultdict(float)
                for occupations, value in terms.items():
                    for bath in range(5):
                        new = list(occupations)
                        new[bath] += 1
                        next_terms[tuple(new)] += value * displacement[internal, bath]
                terms = next_terms
        for occupations, value in terms.items():
            rotated[(exponents[5], occupations)] += value
    zero = (0, 0, 0, 0, 0)
    if include_high_torsion:
        for degree, coefficient in enumerate(model.high_torsion_cm, start=5):
            rotated[(degree, zero)] += coefficient
    return rotated


def _metric_derivatives_in_basis(jacobian):
    with np.load(FIELD) as saved:
        g1 = np.asarray(saved["esalci_metric_first_sonic"])
        g2 = np.asarray(saved["esalci_metric_second_sonic"])
        f2 = np.asarray(saved["esalci_harmonic_sonic"])
    acquisition = json.loads(FIELD_REPORT.read_text())["esalci_acquisition"]
    displacement = np.asarray(acquisition["sonic_displacements_per_dimensionless_mode"])
    frequencies = np.sqrt(np.diag(f2)) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    normal_to_internal = displacement @ np.diag(gamma)
    normal_from_basis = np.linalg.inv(normal_to_internal) @ jacobian
    basis_from_normal = np.linalg.inv(normal_from_basis)
    first = np.einsum("ia,jb,abc,ck->ijk", basis_from_normal,
                      basis_from_normal, g1, normal_from_basis, optimize=True)
    second = np.einsum("ia,jb,abcd,ck,dl->ijkl", basis_from_normal,
                       basis_from_normal, g2, normal_from_basis,
                       normal_from_basis, optimize=True)
    return first, second


def _geometric_metric_jets(geometry, jacobian, torsion, phi0, order,
                           step=0.035, project_symmetry=True):
    """Geometric bath jets at each torsion point; no electronic calculations."""
    inverse = np.linalg.inv(jacobian)
    g0 = np.empty((len(torsion), 6, 6))
    g1 = np.zeros((len(torsion), 6, 6, 5))
    g2 = np.zeros((len(torsion), 6, 6, 5, 5))
    unit = np.eye(5)
    for point, phi in enumerate(torsion):
        origin = np.zeros(6)
        origin[5] = phi - phi0

        def evaluate(bath):
            displacement = origin + jacobian[:, :5] @ bath
            raw = sonic_rovibrational_metric(geometry, displacement, MASSES)[:6, :6]
            return inverse @ raw @ inverse.T

        center = evaluate(np.zeros(5))
        g0[point] = center
        if order:
            plus, minus = [], []
            for k in range(5):
                plus.append(evaluate(step * unit[k]))
                minus.append(evaluate(-step * unit[k]))
                g1[point, :, :, k] = (plus[k] - minus[k]) / (2 * step)
                if order == 2:
                    g2[point, :, :, k, k] = (plus[k] + minus[k] - 2 * center) / step**2
            if order == 2:
                for k in range(5):
                    for l in range(k + 1, 5):
                        mixed = (evaluate(step * (unit[k] + unit[l]))
                                 - evaluate(step * (unit[k] - unit[l]))
                                 - evaluate(step * (-unit[k] + unit[l]))
                                 + evaluate(-step * (unit[k] + unit[l]))) / (4 * step**2)
                        g2[point, :, :, k, l] = mixed
                        g2[point, :, :, l, k] = mixed
    # Mirror-related displaced geometries must obey the same transformation.
    # This removes finite-difference/Eckart noise before operator contraction.
    if project_symmetry:
        partner = (-np.arange(len(torsion))) % len(torsion)
        signs = np.array((1, 1, 1, 1, 1, -1))
        for array in (g0, g1, g2):
            reflected = array[partner] * signs.reshape((1, 6, 1) + (1,) * (array.ndim - 3))
            reflected = reflected * signs.reshape((1, 1, 6) + (1,) * (array.ndim - 3))
            array[:] = 0.5 * (array + reflected)
    return g0, g1, g2


def build_hamiltonian(*, bath_cap=3, torsion_points=24, metric_order=2,
                      correction_terms=6, torsion_surface="scan_dvr"):
    if bath_cap < 1 or torsion_points < 16 or torsion_points % 2:
        raise ValueError("invalid finite six-coordinate basis")
    if metric_order not in (0, 1, 2):
        raise ValueError("metric order must be 0, 1, or 2")
    if torsion_surface not in ("scan_dvr", "polynomial"):
        raise ValueError("torsion surface must be scan_dvr or polynomial")
    model = build_model(correction_terms=correction_terms)
    geometry, frequencies, jacobian, g0 = _bath_transform()
    states, bath_matrix = _bath_basis(bath_cap)
    bath_count = len(states)
    torsion = 2 * np.pi * np.arange(torsion_points) / torsion_points
    z = np.cos(torsion) - np.cos(model.phi0)
    wave_numbers = np.fft.fftfreq(torsion_points, d=1 / torsion_points)
    wave_numbers[torsion_points // 2] = 0  # even-grid Nyquist has no parity partner
    derivative = np.fft.ifft(1j * wave_numbers[:, None]
                            * np.fft.fft(np.eye(torsion_points), axis=0), axis=0)
    momentum = csr_matrix(-1j * derivative)
    identity_b = eye(bath_count, format="csr")
    zero = (0, 0, 0, 0, 0)
    potential_terms = _potential_by_z(
        model, jacobian[:5, :5],
        include_high_torsion=torsion_surface == "polynomial")
    grouped = defaultdict(lambda: csr_matrix((bath_count, bath_count), dtype=complex))
    for (degree, exponents), coefficient in potential_terms.items():
        if abs(coefficient) > 1e-12:
            grouped[degree] += coefficient * bath_matrix(exponents)
    hamiltonian = csr_matrix((torsion_points * bath_count,) * 2, dtype=complex)
    for degree, bath in grouped.items():
        hamiltonian += kron(diags(z**degree, format="csr"), bath, format="csr")
    if torsion_surface == "scan_dvr":
        quartic_torsion = sum(
            coefficient * CM_PER_HARTREE * z**exponents[5]
            for exponents, coefficient in model.coefficients_hartree.items()
            if not any(exponents[:5]))
        correction = scanned_torsion_profile_cm(model, torsion) - quartic_torsion
        hamiltonian += kron(diags(correction, format="csr"), identity_b, format="csr")

    # G is intrinsic to the same fixed internal chart.  Its bath expansion is
    # at most second order, but its periodic torsional dependence is geometric.
    metric_path, g1, g2 = _geometric_metric_jets(
        geometry, jacobian, torsion, model.phi0, metric_order)
    if np.min(np.linalg.eigvalsh(metric_path)) <= 0:
        raise ValueError("the fixed-chart path metric is not positive")
    kinetic_scale = CM_PER_HARTREE / AMU_TO_ELECTRON_MASS / 2
    full_momentum = kron(momentum, identity_b, format="csr")
    reference_g1, reference_g2 = _metric_derivatives_in_basis(jacobian)
    _, g1_reference, g2_reference = _geometric_metric_jets(
        geometry, jacobian, np.array([model.phi0]), model.phi0, metric_order,
        project_symmetry=False)
    reference_metric_residual = (
        float(np.max(abs(g1_reference[0] - reference_g1[:, :, :5])))
        if metric_order else 0.0)
    reference_metric_second_residual = (
        float(np.max(abs(g2_reference[0] - reference_g2[:, :, :5, :5])))
        if metric_order == 2 else 0.0)
    for left in range(6):
        for right in range(6):
            bath_left = left if left < 5 else None
            bath_right = right if right < 5 else None
            operators = [(zero, bath_matrix(zero, bath_left, bath_right),
                          metric_path[:, left, right])]
            if metric_order:
                for k in range(5):
                    exponents = tuple(int(i == k) for i in range(5))
                    operators.append((exponents, bath_matrix(exponents, bath_left, bath_right),
                                      g1[:, left, right, k]))
            if metric_order == 2:
                for k in range(5):
                    for l in range(k, 5):
                        exponents = tuple(int(i == k) + int(i == l)
                                          for i in range(5))
                        coefficient = 0.5 if k == l else 1.0
                        operators.append((exponents, bath_matrix(exponents, bath_left, bath_right),
                                          coefficient * g2[:, left, right, k, l]))
            blocks = []
            for point in range(torsion_points):
                block = csr_matrix((bath_count, bath_count), dtype=complex)
                for _, operator, profile in operators:
                    if abs(profile[point]) > 1e-9:
                        block += profile[point] * operator
                blocks.append(block)
            core = block_diag(blocks, format="csr")
            if left == 5:
                core = full_momentum @ core
            if right == 5:
                core = core @ full_momentum
            hamiltonian += kinetic_scale * core

    hamiltonian = (hamiltonian + hamiltonian.getH()) / 2
    return hamiltonian, dict(
        bath_cap=bath_cap, bath_states=bath_count, torsion_points=torsion_points,
        frequencies_cm=frequencies.tolist(), metric_order=metric_order,
        correction_terms=correction_terms,
        torsion_surface=torsion_surface,
        minimum_path_metric_eigenvalue=float(np.min(np.linalg.eigvalsh(metric_path))),
        reference_metric_first_residual=reference_metric_residual,
        reference_metric_second_residual=reference_metric_second_residual,
        scan_max_residual_cm=(0.0 if torsion_surface == "scan_dvr"
                              else model.scan_max_residual_cm),
        polynomial_fit_max_residual_cm=model.scan_max_residual_cm)


def run(*, bath_cap=3, torsion_points=24, metric_order=2,
        correction_terms=6, roots=8, torsion_surface="scan_dvr"):
    matrix, info = build_hamiltonian(bath_cap=bath_cap,
                                     torsion_points=torsion_points,
                                     metric_order=metric_order,
                                     correction_terms=correction_terms,
                                     torsion_surface=torsion_surface)
    values, vectors = eigsh(matrix, k=roots, which="SA", tol=1e-10, maxiter=50000)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    bath = info["bath_states"]
    grid = torsion_points
    reflected = np.array([((-i) % grid) * bath + j
                          for i in range(grid) for j in range(bath)])
    parity = np.einsum("ij,ij->j", vectors.conj(), vectors[reflected]).real
    residual = matrix - matrix[reflected, :][:, reflected]
    return dict(schema="matrix.pdvci.h2o2_fixed_internal_6d.v1", **info,
                matrix_dimension=matrix.shape[0], matrix_nnz=matrix.nnz,
                parity_residual_cm=float(abs(residual).max()),
                parity_expectation=parity.tolist(),
                gaps_cm=(values - values[0]).tolist())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
