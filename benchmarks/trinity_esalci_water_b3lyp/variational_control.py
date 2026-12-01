"""Persist one H2O ESALC-I field and compare it with a finite-HO solution."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.curvilinear_vpt2 import (
    acquire_sonic_vpt2_from_cartesian_evaluator, sonic_rovibrational_metric,
)

from benchmarks.trinity_esalci_water_b3lyp.compare import (
    B3LYPWater, MASSES, _water_chart,
)


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / "tests/fixtures/trinity_water_esalci_field_h016.npz"
REPORT = ROOT / "variational_control.json"
STEP = 0.16


def acquire() -> SonicVPT2Input:
    reference = json.loads((ROOT / "comparison_step_016.json").read_text())
    geometry_angstrom = np.asarray(reference["optimized_geometry_angstrom"], dtype=float)
    geometry, _ = _water_chart(geometry_angstrom)
    backend = B3LYPWater()
    backend.reference_xyz = geometry(np.zeros(3)) * BOHR_TO_ANGSTROM
    origin = backend.point(backend.reference_xyz, hessian=True)
    if abs(float(origin["energy"]) - reference["optimized_energy_hartree"]) > 1e-8:
        raise ValueError("water reference SCF energy no longer matches the saved calculation")
    backend.reference_gradient = np.asarray(origin["gradient"]).copy()
    acquired = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry,
        masses_amu=MASSES,
        evaluator=backend.evaluate,
        coordinate_count=3,
        step_dimensionless=STEP,
        geometry_derivative_step_s=1e-4,
        complete_quartic=True,
        return_field=True,
    )
    field = acquired.field
    np.savez_compressed(
        ARCHIVE,
        geometry_angstrom=geometry_angstrom,
        optimized_energy_hartree=float(origin["energy"]),
        residual_gradient_hartree_per_bohr=backend.reference_gradient,
        step_dimensionless=STEP,
        harmonic_sonic=field.harmonic_sonic,
        cubic_sonic=field.cubic_sonic,
        quartic_sonic=field.quartic_sonic,
        metric_sonic=field.metric_sonic,
        metric_first_sonic=field.metric_first_sonic,
        metric_second_sonic=field.metric_second_sonic,
        pseudopotential_cm=field.pseudopotential_cm,
        displacement_per_q=np.asarray(
            acquired.acquisition["sonic_displacements_per_dimensionless_mode"]
        ),
        hessian_evaluations=acquired.acquisition["hessian_evaluations"],
        scf_evaluations=backend.scf_count,
    )
    return field


def load_field():
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Run with --acquire once to create {ARCHIVE}")
    data = np.load(ARCHIVE)
    field = SonicVPT2Input(**{
        name: data[name] for name in (
            "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
            "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
        )
    })
    return data, field


def modal_tensors(field: SonicVPT2Input):
    # Only public stored arrays are used; this conversion is intentionally
    # separate from TRINITY's modal contraction routine.
    harmonic = np.diag(field.harmonic_sonic)
    omega = np.sqrt(harmonic) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    f3 = field.cubic_sonic * CM_PER_HARTREE / np.einsum("i,j,k->ijk", gamma, gamma, gamma)
    f4 = field.quartic_sonic * CM_PER_HARTREE / np.einsum(
        "i,j,k,l->ijkl", gamma, gamma, gamma, gamma
    )
    g1 = field.metric_first_sonic * metric_scale * np.einsum(
        "i,j,k->ijk", gamma, gamma, 1 / gamma
    )
    g2 = field.metric_second_sonic * metric_scale * np.einsum(
        "i,j,k,l->ijkl", gamma, gamma, 1 / gamma, 1 / gamma
    )
    return omega, f3, f4, g1, g2


def sparse_operators(omega: np.ndarray, levels: int):
    modes = len(omega)
    lowering = diags(np.sqrt(np.arange(1, levels)), 1, shape=(levels, levels), format="csr")
    q1 = (lowering + lowering.T) / np.sqrt(2)
    p1 = 1j * (lowering.T - lowering) / np.sqrt(2)
    identity = eye(levels, format="csr")

    def lift(operator: csr_matrix, mode: int):
        out = csr_matrix([[1]])
        for index in range(modes):
            out = kron(out, operator if index == mode else identity, format="csr")
        return out

    q = [lift(q1, i) for i in range(modes)]
    p = [lift(p1, i) for i in range(modes)]
    h0 = diags([
        sum(omega[i] * (v + 0.5) for i, v in enumerate(state))
        for state in product(range(levels), repeat=modes)
    ], format="csr")
    return h0, q, p


def hamiltonian_parts(field: SonicVPT2Input, levels: int):
    omega, f3, f4, g1, g2 = modal_tensors(field)
    modes = len(omega)
    h0, q, p = sparse_operators(omega, levels)
    h1 = csr_matrix(h0.shape, dtype=complex)
    h2 = csr_matrix(h0.shape, dtype=complex)
    for i, j, k in product(range(modes), repeat=3):
        h1 += f3[i, j, k] * (q[i] @ q[j] @ q[k]) / 6
        h1 += g1[i, j, k] * (p[i] @ q[k] @ p[j]) / 2
        for l in range(modes):
            h2 += f4[i, j, k, l] * (q[i] @ q[j] @ q[k] @ q[l]) / 24
            h2 += g2[i, j, k, l] * (p[i] @ q[k] @ q[l] @ p[j]) / 4
    return h0, (h1 + h1.getH()) / 2, (h2 + h2.getH()) / 2


def exact(field: SonicVPT2Input, levels: int, scale: float = 1.0):
    modes = len(field.harmonic_sonic)
    h0, h1, h2 = hamiltonian_parts(field, levels)
    h = h0 + scale * h1 + scale**2 * h2
    values, vectors = eigsh(h, k=14, which="SA", tol=1e-11)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]

    def root(state):
        flat = np.ravel_multi_index(state, (levels,) * modes)
        overlaps = abs(vectors[flat, :]) ** 2
        index = int(np.argmax(overlaps))
        return float(values[index]), float(overlaps[index])

    ground, overlap0 = root((0,) * modes)
    fundamentals = []
    for mode in range(modes):
        state = tuple(int(i == mode) for i in range(modes))
        energy, overlap = root(state)
        fundamentals.append({
            "state": list(state), "frequency_cm": energy - ground,
            "harmonic_overlap": overlap,
        })
    return fundamentals, overlap0


def direct_second_order(field: SonicVPT2Input, levels: int):
    h0, h1, h2 = hamiltonian_parts(field, levels)
    energies = h0.diagonal()

    def correction(state):
        basis = np.ravel_multi_index(state, (levels,) * 3)
        coupling = h1.getcol(basis).toarray().ravel()
        gaps = energies[basis] - energies
        gaps[basis] = np.inf
        return float(np.real(h2[basis, basis] + np.sum(abs(coupling) ** 2 / gaps)))

    ground = correction((0, 0, 0))
    return np.array([
        OMEGA + correction(tuple(int(i == mode) for i in range(3))) - ground
        for mode, OMEGA in enumerate(np.sqrt(np.diag(field.harmonic_sonic))
                                     * HESSIAN_EIGENVALUE_TO_CM)
    ])


def wilson_metric(geometry_bohr: np.ndarray):
    xyz = np.asarray(geometry_bohr)
    vectors = xyz[1:] - xyz[0]
    lengths = np.linalg.norm(vectors, axis=1)
    u, v = vectors / lengths[:, None]
    cosine = float(np.dot(u, v))
    sine = np.sqrt(1 - cosine**2)
    b1 = np.zeros((3, 3))
    b2 = np.zeros((3, 3))
    bt = np.zeros((3, 3))
    b1[0], b1[1] = -u, u
    b2[0], b2[2] = -v, v
    bt[1] = -(v - cosine * u) / (lengths[0] * sine)
    bt[2] = -(u - cosine * v) / (lengths[1] * sine)
    bt[0] = -bt[1] - bt[2]
    b = np.stack(((b1 + b2) / np.sqrt(2), (b1 - b2) / np.sqrt(2), bt))
    bflat = b.reshape(3, 9)
    return (bflat / np.repeat(MASSES, 3)) @ bflat.T


def metric_control(data, field):
    geometry, _ = _water_chart(np.asarray(data["geometry_angstrom"]))
    transform = np.asarray(data["displacement_per_q"])
    momentum = np.linalg.inv(transform)
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    step = float(data["step_dimensionless"])

    def independent(q):
        return metric_scale * momentum @ wilson_metric(geometry(transform @ q)) @ momentum.T

    def independent_logdet(q):
        xyz = geometry(transform @ q)
        centered = xyz - np.average(xyz, axis=0, weights=MASSES)
        inertia = sum(
            mass * (np.dot(position, position) * np.eye(3)
                    - np.outer(position, position))
            for mass, position in zip(MASSES, centered, strict=True)
        )
        return float(
            np.linalg.slogdet(wilson_metric(xyz))[1]
            - np.linalg.slogdet(inertia)[1]
        )

    def from_t_vectors(q):
        full = sonic_rovibrational_metric(
            geometry, transform @ q, MASSES, derivative_step_s=1e-4,
        )
        return metric_scale * momentum @ full[:3, :3] @ momentum.T

    samples = [np.zeros(3)]
    samples += [step * np.eye(3)[i] * sign for i in range(3) for sign in (-1, 1)]
    samples += [step * np.array((1.0, -1.0, 0.0))]
    agreement = max(np.max(abs(independent(q) - from_t_vectors(q))) for q in samples)
    logdet_agreement = max(abs(
        independent_logdet(q) - np.linalg.slogdet(sonic_rovibrational_metric(
            geometry, transform @ q, MASSES, derivative_step_s=1e-4,
        ))[1]
    ) for q in samples)
    angle = 0.73
    rotation = np.array((
        (np.cos(angle), -np.sin(angle), 0.0),
        (np.sin(angle), np.cos(angle), 0.0),
        (0.0, 0.0, 1.0),
    ))
    translated_rotated = lambda s: geometry(s) @ rotation.T + np.array((1.2, -0.4, 0.8))
    rigid_residual = max(np.max(abs(
        from_t_vectors(q) - metric_scale * momentum @ sonic_rovibrational_metric(
            translated_rotated, transform @ q, MASSES, derivative_step_s=1e-4,
        )[:3, :3] @ momentum.T
    )) for q in samples)
    minimum_metric_eigenvalue = min(
        float(np.linalg.eigvalsh(independent(q)).min()) for q in samples
    )
    harmonic = np.sqrt(np.diag(field.harmonic_sonic)) * HESSIAN_EIGENVALUE_TO_CM
    equilibrium = np.max(abs(independent(np.zeros(3)) - np.diag(harmonic)))

    def derivatives(h):
        origin = independent(np.zeros(3))
        first = np.zeros((3,) * 3)
        second = np.zeros((3,) * 4)
        for k in range(3):
            delta = h * np.eye(3)[k]
            plus, minus = independent(delta), independent(-delta)
            first[:, :, k] = (plus - minus) / (2 * h)
            second[:, :, k, k] = (plus - 2 * origin + minus) / h**2
            for l in range(k):
                other = h * np.eye(3)[l]
                mixed = (
                    independent(delta + other) - independent(delta - other)
                    - independent(-delta + other) + independent(-delta - other)
                ) / (4 * h**2)
                second[:, :, k, l] = second[:, :, l, k] = mixed
        return first, second

    g1, g2 = derivatives(step)
    _, _, _, f1, f2 = modal_tensors(field)
    g1_half, g2_half = derivatives(step / 2)
    logdet0 = independent_logdet(np.zeros(3))
    logdet_first = np.zeros(3)
    determinant_second = np.zeros(3)
    for k in range(3):
        delta = step * np.eye(3)[k]
        plus = independent_logdet(delta)
        minus = independent_logdet(-delta)
        logdet_first[k] = (plus - minus) / (2 * step)
        determinant_second[k] = (
            (plus - 2 * logdet0 + minus) / step**2 + logdet_first[k] ** 2
        )
    pseudopotential_independent = float(np.sum(
        5 * harmonic * logdet_first**2
        - 4 * harmonic * determinant_second
        - 4 * np.einsum("iji,j->i", g1, logdet_first)
    ) / 32)
    return {
        "wilson_vs_t_vector_max_cm": float(agreement),
        "full_logdet_wilson_inertia_vs_t_vectors_max": float(logdet_agreement),
        "rigid_motion_invariance_max_cm": float(rigid_residual),
        "minimum_modal_metric_eigenvalue_cm": minimum_metric_eigenvalue,
        "equilibrium_metric_vs_harmonic_max_cm": float(equilibrium),
        "first_derivative_vs_acquired_max_cm": float(np.max(abs(g1 - f1))),
        "second_derivative_vs_acquired_max_cm": float(np.max(abs(g2 - f2))),
        "first_derivative_step_halving_max_cm": float(np.max(abs(g1 - g1_half))),
        "second_derivative_step_halving_max_cm": float(np.max(abs(g2 - g2_half))),
        "geometric_scalar_independent_cm": pseudopotential_independent,
        "geometric_scalar_acquired_cm": float(field.pseudopotential_cm),
        "geometric_scalar_difference_cm": float(
            pseudopotential_independent - field.pseudopotential_cm
        ),
    }


def run() -> dict:
    data, field = load_field()
    perturbative = solve_sonic_gvpt2(
        field, max_quanta=3, max_states=30, resonance_policy="none",
    )
    basis_results = {str(levels): exact(field, levels) for levels in (10, 11)}
    reference = basis_results["11"][0]
    rs = direct_second_order(field, 7)
    rows = []
    for mode, row in enumerate(reference):
        rows.append({
            "mode": mode + 1,
            "harmonic_cm": float(perturbative.frequencies_cm[mode]),
            "vpt2_cm": float(perturbative.fundamentals_cm[mode]),
            "finite_ho_cm": row["frequency_cm"],
            "vpt2_minus_finite_ho_cm": float(
                perturbative.fundamentals_cm[mode] - row["frequency_cm"]
            ),
            "harmonic_basis_overlap": row["harmonic_overlap"],
            "basis_10_to_11_change_cm": float(
                row["frequency_cm"] - basis_results["10"][0][mode]["frequency_cm"]
            ),
            "direct_rs_second_order_cm": float(rs[mode]),
            "trinity_minus_direct_rs_cm": float(perturbative.fundamentals_cm[mode] - rs[mode]),
        })
    scaled_errors = {}
    for scale in (1.0, 0.5, 0.25):
        scaled_field = replace(
            field,
            cubic_sonic=scale * field.cubic_sonic,
            metric_first_sonic=scale * field.metric_first_sonic,
            quartic_sonic=scale**2 * field.quartic_sonic,
            metric_second_sonic=scale**2 * field.metric_second_sonic,
            pseudopotential_cm=scale**2 * field.pseudopotential_cm,
        )
        vpt2 = solve_sonic_gvpt2(
            scaled_field, max_quanta=3, max_states=30, resonance_policy="none",
        )
        finite = exact(field, 11, scale)[0]
        scaled_errors[str(scale)] = (
            vpt2.fundamentals_cm - np.array([row["frequency_cm"] for row in finite])
        ).tolist()
    metrics = metric_control(data, field)
    if max(abs(row["trinity_minus_direct_rs_cm"]) for row in rows) > 1e-7:
        raise AssertionError("TRINITY second-order energies disagree with independent RS")
    if max(abs(row["basis_10_to_11_change_cm"]) for row in rows) > 0.01:
        raise AssertionError("finite-HO water fundamentals are not basis converged")
    if (metrics["wilson_vs_t_vector_max_cm"] > 1e-4
            or metrics["first_derivative_vs_acquired_max_cm"] > 1e-4
            or metrics["second_derivative_vs_acquired_max_cm"] > 1e-4
            or metrics["rigid_motion_invariance_max_cm"] > 1e-5
            or metrics["full_logdet_wilson_inertia_vs_t_vectors_max"] > 1e-5
            or abs(metrics["geometric_scalar_difference_cm"]) > 1e-4):
        raise AssertionError("water molecular metric consistency check failed")
    result = {
        "schema": "matrix.trinity.water_esalci_variational_control.v1",
        "method": "B3LYP/6-31G* PySCF, archived ESALC-I field at h=0.16",
        "field_archive": str(ARCHIVE),
        "field_archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "hessian_evaluations": int(data["hessian_evaluations"]),
        "scf_evaluations": int(data["scf_evaluations"]),
        "metric": metrics,
        "fundamentals": rows,
        "scaled_vpt2_minus_finite_ho_cm": scaled_errors,
    }
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    if args.acquire:
        acquire()
    print(json.dumps(run(), indent=2))
