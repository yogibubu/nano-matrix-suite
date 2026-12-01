#!/usr/bin/env python3
"""Remote qualification of independent SPARKS continuum physics.

No electronic calculations. Charged Coulomb waves here use mpmath only as a
slow independent test oracle, not as the production charged-boundary backend.
"""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from matrix_sparks.continuum import (
    BoundaryWaves,
    SpectralRMatrixBackend,
    assemble_radial,
    free_boundary,
)
from scipy.linalg import solve
from scipy.special import roots_legendre


def charged_reference(energy, radius, l=1, charge=1):
    import mpmath as mp

    with mp.workdps(35):
        k = mp.sqrt(2 * energy)
        eta, rho = -charge / k, k * radius
        f, g = mp.coulombf(l, eta, rho), mp.coulombg(l, eta, rho)
        factor = mp.sqrt(1 + (eta / (l + 1)) ** 2)
        slope = (l + 1) / rho + eta / (l + 1)
        fp = slope * f - factor * mp.coulombf(l + 1, eta, rho)
        gp = slope * g - factor * mp.coulombg(l + 1, eta, rho)
        norm = mp.sqrt(2 / (mp.pi * k))
        return BoundaryWaves(*[np.array([float(norm * v)]) for v in (f, g, k * fp, k * gp)])


def direct(operators, energy, waves):
    """Independent full-basis outgoing-boundary solve, repeated per energy."""
    f, g = waves.regular, waves.irregular
    outgoing = g + 1j * f
    q = (waves.irregular_derivative + 1j * waves.regular_derivative) / outgoing
    driving = waves.regular_derivative - q * f
    b = operators.boundary
    matrix = operators.hamiltonian - energy * operators.overlap - 0.5 * (b * q) @ b.T
    coefficients = solve(matrix, 0.5 * b * driving)
    values = b.T @ coefficients
    scattering = np.eye(len(f)) + 2j * (values - np.diag(f)) / outgoing[:, None]
    return operators.sources.T @ coefficients, scattering


def run():
    report = {"host": socket.getfqdn(), "checks": {}}
    host = report["host"].lower()
    if "oracle" not in host and "mac.homenet" not in host and "mac-studio" not in host:
        raise RuntimeError("Qualification must run on Oracle or MAC-STUDIO")
    check = report["checks"]
    angular = [0, 1, 2]
    zeros = lambda r: np.zeros((len(r), 3, 3))
    ops = assemble_radial(np.linspace(0, 20, 61), angular, zeros)
    backend = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
    free_error = 0.0
    for e in [0.015, 0.1, 0.4, 1.0]:
        result = backend.evaluate(e, free_boundary(e, ops.radius, angular))
        free_error = max(free_error, float(np.max(np.abs(result.scattering - np.eye(3)))))
    check["free_scattering_identity_max_abs"] = free_error
    assert free_error < 2e-8, check

    def coupled(r):
        coupling = np.array([[-0.8, 0.12, -0.03], [0.12, -0.5, 0.08], [-0.03, 0.08, -0.3]])
        return np.exp(-(r[:, None, None] ** 2) / 4) * coupling

    def source(r):
        return (
            np.exp(-r[:, None, None])
            * r[:, None, None] ** 2
            * np.array([[[1, 0.2], [0.3, 1], [-0.2, 0.5]]])
        )

    ops = assemble_radial(np.linspace(0, 16, 41), angular, coupled, source=source)
    start = perf_counter()
    backend = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
    report["spectral_preparation_seconds"] = perf_counter() - start
    # Include an exact inner-region pole to exercise the unshifted fallback.
    pole = backend.eigenvalues[backend.eigenvalues > 0][2]
    energies = [0.03, 0.2, 0.7, float(pole)]
    amplitude_error = scattering_error = unitary_error = reciprocal_error = 0.0
    for e in energies:
        waves = free_boundary(e, ops.radius, angular)
        result = backend.evaluate(e, waves)
        amp, scat = direct(ops, e, waves)
        amplitude_error = max(amplitude_error, float(np.max(np.abs(amp - result.amplitudes))))
        scattering_error = max(scattering_error, float(np.max(np.abs(scat - result.scattering))))
        unitary_error = max(
            unitary_error,
            float(np.max(np.abs(result.scattering.conj().T @ result.scattering - np.eye(3)))),
        )
        reciprocal_error = max(
            reciprocal_error, float(np.max(np.abs(result.scattering.T - result.scattering)))
        )
        if e == pole:
            assert result.used_pole_fallback
    check.update(
        amplitude_direct_max_abs=amplitude_error,
        scattering_direct_max_abs=scattering_error,
        unitarity_max_abs=unitary_error,
        reciprocity_max_abs=reciprocal_error,
    )
    assert max(amplitude_error, scattering_error) < 2e-8, check
    assert max(unitary_error, reciprocal_error) < 2e-10, check
    energy_grid = np.linspace(0.03, 1, 120)
    boundaries = [free_boundary(e, ops.radius, angular) for e in energy_grid]
    start = perf_counter()
    for e, waves in zip(energy_grid, boundaries):
        backend.evaluate(e, waves)
    report["spectral_120_energies_seconds"] = perf_counter() - start
    start = perf_counter()
    for e, waves in zip(energy_grid, boundaries):
        direct(ops, e, waves)
    report["direct_120_energies_seconds"] = perf_counter() - start

    # Hydrogen 1s -> p: radial source 2*r^2*exp(-r); angular/polarization
    # sum equals the squared radial integral. No fitted electronic parameters.
    ops = assemble_radial(
        np.linspace(0, 30, 101),
        [1],
        lambda r: (-1 / r)[:, None, None],
        source=lambda r: (2 * r**2 * np.exp(-r))[:, None, None],
        quadrature=14,
    )
    backend = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
    # Ratio eliminates alpha and a0 conversion; tests continuum normalization.
    hydrogen = []
    for e in [0.03, 0.2, 0.7]:
        result = backend.evaluate(e, charged_reference(e, ops.radius))
        k = np.sqrt(2 * e)
        computed_over_alpha = 4 * np.pi**2 / 3 * (e + 0.5) * abs(result.amplitudes[0, 0]) ** 2
        exact_over_alpha = (
            512
            * np.pi**2
            / 3
            * np.exp(-4 * np.arctan(k) / k)
            / ((1 + k**2) ** 4 * (-np.expm1(-2 * np.pi / k)))
        )
        hydrogen.append(
            {"energy_hartree": e, "ratio_to_exact": float(computed_over_alpha / exact_over_alpha)}
        )
    check["hydrogen_cross_sections"] = hydrogen
    assert max(abs(row["ratio_to_exact"] - 1) for row in hydrogen) < 2e-7, check
    # Validate the quadrature convention independently of the Galerkin source.
    nodes, weights = roots_legendre(100)
    check["quadrature_weight_sum"] = float(np.sum(weights))
    report["status"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
