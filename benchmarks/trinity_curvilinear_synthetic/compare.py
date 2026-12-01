"""Independent finite-HO validation of curvilinear VPT2 energies and IR moments."""

from __future__ import annotations

import json
from itertools import permutations, product
from pathlib import Path

import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    SonicPropertyDerivatives, SonicVPT2Input, solve_sonic_gvpt2,
    sonic_gvpt2_spectrum, sonic_vpt2_x_matrix,
)


ROOT = Path(__file__).resolve().parent
OMEGA = np.array([970.0, 1430.0])
SEED = 7102
LAMBDA_VALUES = (1.0, 0.5, 0.25, 0.125)


def tensors() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(SEED)
    f3 = rng.normal(0.0, 45.0, (2,) * 3)
    f4 = rng.normal(0.0, 25.0, (2,) * 4)
    g1 = rng.normal(0.0, 8.0, (2,) * 3)
    g2 = rng.normal(0.0, 4.0, (2,) * 4)
    d1 = np.array([0.64, -0.41])
    d2 = rng.normal(0.0, 0.12, (2,) * 2)
    d3 = rng.normal(0.0, 0.05, (2,) * 3)
    f3 = sum(f3.transpose(p) for p in permutations(range(3))) / 6
    f4 = sum(f4.transpose(p) for p in permutations(range(4))) / 24
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(2, 3)) / 2
    d2 = (d2 + d2.T) / 2
    d3 = sum(d3.transpose(p) for p in permutations(range(3))) / 6
    return f3, f4, g1, g2, d1, d2, d3


def field_and_dipole(scale: float, values: tuple[np.ndarray, ...]):
    f3, f4, g1, g2, d1, d2, d3 = values
    gamma = np.sqrt(OMEGA * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((OMEGA / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=scale * np.einsum("ijk,i,j,k->ijk", f3, *([gamma] * 3)) / CM_PER_HARTREE,
        quartic_sonic=scale**2 * np.einsum(
            "ijkl,i,j,k,l->ijkl", f4, *([gamma] * 4),
        ) / CM_PER_HARTREE,
        metric_sonic=np.eye(2),
        metric_first_sonic=scale * np.einsum(
            "ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        metric_second_sonic=scale**2 * np.einsum(
            "ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        pseudopotential_cm=0.0,
    )
    dipole = SonicPropertyDerivatives(
        first=np.array([d1, np.zeros(2), np.zeros(2)]),
        second=np.array([scale * d2, np.zeros((2, 2)), np.zeros((2, 2))]),
        third=np.array([scale**2 * d3, np.zeros((2,) * 3), np.zeros((2,) * 3)]),
    )
    return field, dipole


def exact(scale: float, values: tuple[np.ndarray, ...], levels: int):
    f3, f4, g1, g2, d1, d2, d3 = values
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q1 = (lowering + lowering.T) / np.sqrt(2)
    p1 = 1j * (lowering.T - lowering) / np.sqrt(2)
    ident = np.eye(levels)
    q = (np.kron(q1, ident), np.kron(ident, q1))
    p = (np.kron(p1, ident), np.kron(ident, p1))
    size = levels**2
    h1 = np.zeros((size, size), complex)
    h2 = np.zeros_like(h1)
    mu1 = np.zeros_like(h1)
    mu2 = np.zeros_like(h1)
    mu3 = np.zeros_like(h1)
    for i in range(2):
        mu1 += d1[i] * q[i]
        for j in range(2):
            mu2 += d2[i, j] * q[i] @ q[j] / 2
            for k in range(2):
                h1 += f3[i, j, k] * q[i] @ q[j] @ q[k] / 6
                h1 += g1[i, j, k] * p[i] @ q[k] @ p[j] / 2
                mu3 += d3[i, j, k] * q[i] @ q[j] @ q[k] / 6
                for l in range(2):
                    h2 += f4[i, j, k, l] * q[i] @ q[j] @ q[k] @ q[l] / 24
                    h2 += g2[i, j, k, l] * p[i] @ q[k] @ q[l] @ p[j] / 4
    h0 = np.diag([
        OMEGA[0] * (i + 0.5) + OMEGA[1] * (j + 0.5)
        for i, j in product(range(levels), repeat=2)
    ])
    eigval, eigvec = np.linalg.eigh(h0 + scale * h1 + scale**2 * h2)
    mu = mu1 + scale * mu2 + scale**2 * mu3

    def root(state: tuple[int, int]):
        basis = state[0] * levels + state[1]
        root_index = int(np.argmax(abs(eigvec[basis]) ** 2))
        vector = eigvec[:, root_index]
        vector *= np.sign(vector[basis].real)
        return float(eigval[root_index]), vector

    ground_energy, ground = root((0, 0))
    output = {}
    for state in ((1, 0), (0, 1), (2, 0), (1, 1)):
        energy, vector = root(state)
        output[str(state)] = {
            "frequency_cm": energy - ground_energy,
            "moment_au": float(np.real(vector.conj() @ mu @ ground)),
        }
    return output


def run() -> dict:
    values = tensors()
    output = []
    for scale in LAMBDA_VALUES:
        field, dipole = field_and_dipole(scale, values)
        result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
        spectrum = sonic_gvpt2_spectrum(
            result, dipole=dipole, field=field, transition_order="second",
        )
        numerical = exact(scale, values, levels=12)
        rows = {}
        for state in ((1, 0), (0, 1), (2, 0), (1, 1)):
            index = result.states.index(state)
            row = numerical[str(state)]
            rows[str(state)] = {
                "frequency_error_cm": float(result.energies_cm[index] - row["frequency_cm"]),
                "moment_error_au": float(spectrum.dipole_moments_au[index, 0] - row["moment_au"]),
            }
        output.append({"lambda": scale, "states": rows})
    basis_10 = exact(1.0, values, levels=10)
    basis_12 = exact(1.0, values, levels=12)
    basis_error = max(
        abs(basis_10[key]["frequency_cm"] - basis_12[key]["frequency_cm"])
        for key in basis_12
    )
    def exact_x_at(scale: float) -> np.ndarray:
        energies = exact(scale, values, levels=12)
        e10 = energies["(1, 0)"]["frequency_cm"]
        e01 = energies["(0, 1)"]["frequency_cm"]
        e20 = energies["(2, 0)"]["frequency_cm"]
        e11 = energies["(1, 1)"]["frequency_cm"]
        return np.array([
            (e20 - 2 * e10) / (2 * scale**2),
            (e11 - e10 - e01) / scale**2,
        ])

    # Remove the even fourth-order remainder from the exact eigenvalues.
    x_extrapolated = (4 * exact_x_at(0.03125) - exact_x_at(0.0625)) / 3
    x_algebraic = sonic_vpt2_x_matrix(field_and_dipole(1.0, values)[0])
    x_difference = np.array([
        x_algebraic[0, 0] - x_extrapolated[0],
        x_algebraic[0, 1] - x_extrapolated[1],
    ])
    def slope(state: str, property_name: str) -> float:
        errors = np.array([abs(item["states"][state][property_name]) for item in output])
        return float(np.mean(np.log2(errors[:-1] / errors[1:])))

    metric_nondiagonal = bool(abs(values[2][0, 1, 0]) > 1e-10)
    rho_minus_sigma = 2 * (values[2][0, 1, 0] + values[2][1, 0, 0])
    slopes = {
        "fundamental_frequency": slope("(1, 0)", "frequency_error_cm"),
        "fundamental_moment": slope("(1, 0)", "moment_error_au"),
        "overtone_moment": slope("(2, 0)", "moment_error_au"),
    }
    if basis_error >= 1e-5 or not 3.75 < slopes["fundamental_frequency"] < 4.25:
        raise AssertionError("synthetic HO frequency validation did not converge")
    if not 3.5 < slopes["fundamental_moment"] < 4.5:
        raise AssertionError("synthetic HO fundamental moment did not converge")
    if not 2.75 < slopes["overtone_moment"] < 3.25:
        raise AssertionError("synthetic HO overtone moment did not converge")
    if not metric_nondiagonal or abs(rho_minus_sigma) <= 1e-10:
        raise AssertionError("synthetic example does not exercise the mixed metric")
    if np.max(abs(x_difference)) >= 1e-4:
        raise AssertionError("algebraic x disagrees with exact-HO extrapolation")
    payload = {
        "schema": "matrix.trinity.curvilinear_synthetic.v1",
        "seed": SEED,
        "frequencies_cm": OMEGA.tolist(),
        "lambda_rows": output,
        "basis_10_to_12_max_frequency_change_cm": basis_error,
        "metric_offdiagonal_nonzero": metric_nondiagonal,
        "rho_minus_sigma_001_cm": float(rho_minus_sigma),
        "algebraic_x_00_x_01_cm": x_algebraic[0, :].tolist(),
        "exact_extrapolated_x_00_x_01_cm": x_extrapolated.tolist(),
        "maximum_x_difference_cm": float(np.max(abs(x_difference))),
        "observed_halving_orders": slopes,
    }
    ROOT.joinpath("comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    data = run()
    print(json.dumps(data, indent=2))
