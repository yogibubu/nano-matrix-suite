#!/usr/bin/env python3
"""Qualify the independent continuum solver against unchanged TIRESIA exports.

Run numerical work only on a verified compute host. This checks solver and
normalization equivalence with shared operators, not independent assembly.
"""

import argparse
import json
from functools import lru_cache
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh

from matrix_sparks.continuum.coulomb import coulomb_boundary
from matrix_sparks.continuum.spectral import SpectralRMatrixBackend
from matrix_sparks.reference.tiresia.continuum_data import read_continuum
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector


def qualify(directory, assembled_prefix=None):
    reference = read_continuum(directory / "fort.20")
    report = dict(
        host=socket.gethostname(),
        scope="shared-operator solver equivalence",
        energies=len(reference.frames),
        residual_charge=reference.residual_charge,
        matching_radii=[24.5, 24.75],
        symmetries=[],
    )
    full_l = np.arange(1 + max(int(np.max(s.angular_momenta)) for s in reference.symmetries))

    @lru_cache(maxsize=None)
    def full_boundary(energy, radius, charge):
        return coulomb_boundary(energy, radius, full_l, charge)

    def matching_boundary(energy, radius, angular, charge):
        from matrix_sparks.continuum.spectral import BoundaryWaves

        w = full_boundary(energy, radius, charge)
        return BoundaryWaves(
            *(
                value[angular]
                for value in (w.regular, w.irregular, w.regular_derivative, w.irregular_derivative)
            )
        )

    all_strength = np.zeros(len(reference.frames))
    reference_strength = all_strength.copy()
    start = 1
    for active, symmetry in enumerate(reference.symmetries, 1):
        operators = read_operators(directory, active)
        first = read_vector(directory / f"eq-vector-{start:05d}.bin")
        if first.matching_mode != 1 or first.matching_type != 0:
            raise ValueError("This qualification requires two-inner-knot Coulomb matching")
        boundary, derivative = first.boundary_operators()
        h = operators.strong_hamiltonian + 0.5 * boundary @ derivative.T
        sources = operators.sources.reshape(len(h), -1)
        source_comparison = None
        if assembled_prefix is not None:
            data = np.load(assembled_prefix.with_suffix(f".m{active - 1}.npz"))
            h, overlap, boundary = data["h"], data["s"], data["boundary"]
            independent_sources = data["sources"]
            # A bound eigenvector has one arbitrary global real phase.
            expected = operators.sources[:, 0, :, 0]
            phase = 1 if np.sum(independent_sources * expected) >= 0 else -1
            source_comparison = float(
                np.linalg.norm(phase * independent_sources - expected) / np.linalg.norm(expected)
            )
            sources = phase * independent_sources
        else:
            overlap = operators.overlap
        backend = SpectralRMatrixBackend(h, overlap, boundary, sources)
        # Recover full coefficients only for diagnostic sample matching. The
        # production evaluator retains its smaller boundary/source projections.
        eigenvalues, u = eigh(h, overlap)
        projected_boundary = u.T @ boundary
        nc = len(first.angular_momenta)
        nr = int(first.radial_counts[0])
        radial = BSpline(first.knots, np.eye(nr + 1), first.degree)
        nodes = np.unique(first.knots)[-3:-1]
        report["matching_radii"] = nodes.tolist()
        rows = []
        for index, frame in enumerate(reference.frames):
            v = read_vector(directory / f"eq-vector-{start + index:05d}.bin")
            target_full = frame.amplitudes[active - 1].transpose(0, 1, 3, 2).reshape(-1, nc)
            target = target_full[:3] if assembled_prefix is not None else target_full
            k = frame.k_eigenvalues[active - 1]
            rotation = frame.k_eigenvectors[active - 1]
            normalizer = (rotation / (1 - 1j * k)) @ rotation.T
            raw = (
                operators.sources.reshape(len(h), -1).T
                @ v.vectors
                @ v.regular_inverse
                * np.sqrt(2 / (np.pi * np.sqrt(2 * v.energy)))
            ) @ normalizer
            waves = matching_boundary(
                v.energy, first.knots[-1] + v.asymptotic_shift, first.angular_momenta, v.charge
            )
            result = backend.evaluate(v.energy, waves)
            q = (waves.irregular_derivative + 1j * waves.regular_derivative) / (
                waves.irregular + 1j * waves.regular
            )
            drive = waves.regular_derivative - q * waves.regular
            gap = eigenvalues - v.energy
            if result.used_pole_fallback:
                # The production solver handles the pole directly. Recover its
                # coefficients with the same full outgoing linear system.
                from scipy.linalg import solve

                coefficients = solve(
                    h - v.energy * overlap - 0.5 * (boundary * q) @ boundary.T,
                    0.5 * boundary * drive,
                )
            else:
                coefficients = u @ (
                    0.5
                    / gap[:, None]
                    * (projected_boundary @ (np.diag(drive) + q[:, None] * result.boundary_values))
                )
            sample = np.array(
                [radial(x)[1:] @ coefficients[: nc * nr].reshape(nc, nr, nc) for x in nodes]
            )
            asymptotic = [
                matching_boundary(v.energy, x + v.asymptotic_shift, first.angular_momenta, v.charge)
                for x in nodes
            ]
            f = np.array([w.regular for w in asymptotic])
            g = np.array([w.irregular for w in asymptotic])
            determinant = f[0] * g[1] - f[1] * g[0]
            regular = (sample[0] * g[1, :, None] - sample[1] * g[0, :, None]) / determinant[:, None]
            irregular = (sample[1] * f[0, :, None] - sample[0] * f[1, :, None]) / determinant[
                :, None
            ]
            amplitude = sources.T @ coefficients @ np.linalg.inv(regular - 1j * irregular)
            # ASYFIT explicitly averages K with its transpose before EIGMATK.
            # Retain the unsymmetrized result separately for numerical audit.
            inverse_regular = np.linalg.inv(regular)
            fitted_k = irregular @ inverse_regular
            real_k = fitted_k.real
            upper_k = 0.5 * (real_k + real_k.T)
            kval, kvec = eigh(upper_k)
            reference_convention = (
                sources.T @ coefficients @ inverse_regular @ ((kvec / (1 - 1j * kval)) @ kvec.T)
            )
            strength = float(np.sum(abs(reference_convention) ** 2))
            target_strength = float(np.sum(abs(target) ** 2))
            multiplicity = symmetry.degeneracy if assembled_prefix is not None else 1
            all_strength[index] += multiplicity * strength
            reference_strength[index] += multiplicity * target_strength
            rows.append(
                dict(
                    energy=v.energy,
                    raw_source_relative_error=float(
                        np.linalg.norm(raw - target_full) / np.linalg.norm(target_full)
                    ),
                    matched_amplitude_relative_error=float(
                        np.linalg.norm(reference_convention - target) / np.linalg.norm(target)
                    ),
                    unsymmetrized_amplitude_relative_error=float(
                        np.linalg.norm(amplitude - target) / np.linalg.norm(target)
                    ),
                    fitted_k_antisymmetry_max_abs=float(np.max(abs(fitted_k - fitted_k.T))),
                    fitted_k_imaginary_max_abs=float(np.max(abs(fitted_k.imag))),
                    matched_strength_relative_error=strength / target_strength - 1,
                    boundary25_strength_relative_error=float(np.sum(abs(result.amplitudes) ** 2))
                    / target_strength
                    - 1,
                )
            )
        report["symmetries"].append(
            dict(
                name=symmetry.name,
                dimension=len(h),
                independent_source_relative_error=source_comparison,
                asymptotic_shift=first.asymptotic_shift,
                bloch_symmetry_max_abs=float(np.max(abs(h - h.T))),
                raw_source_relative_error_max=max(row["raw_source_relative_error"] for row in rows),
                matched_amplitude_relative_error_max=max(
                    row["matched_amplitude_relative_error"] for row in rows
                ),
                rows=rows,
            )
        )
        start += len(reference.frames)
    if assembled_prefix is not None:
        report["scope"] = "independently assembled H2+ operators and dipole sources"
    report["total_strength_relative_error_max"] = float(
        np.max(abs(all_strength / reference_strength - 1))
    )
    report["passed_shared_operator_amplitudes_1e5"] = all(
        item["matched_amplitude_relative_error_max"] < 1e-5 for item in report["symmetries"]
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assembled-prefix", type=Path)
    args = parser.parse_args()
    host = socket.gethostname().lower()
    if "oracle" not in host and host != "mac.homenet.telecomitalia.it":
        raise SystemExit(f"Unverified compute host: {host}")
    start_time = perf_counter()
    result = qualify(args.directory, args.assembled_prefix)
    result["wall_seconds"] = perf_counter() - start_time
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "symmetries"}))
    print(
        json.dumps(
            [
                {key: value for key, value in item.items() if key != "rows"}
                for item in result["symmetries"]
            ]
        )
    )
