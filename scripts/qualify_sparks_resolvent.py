#!/usr/bin/env python3
"""Qualify sparse outgoing solves against the existing full spectral backend."""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source
add_sparks_source()

import numpy as np
from scipy.sparse import csc_matrix
from matrix_sparks.continuum import (
    BoundaryWaves, SparseResolventBackend, SpectralRMatrixBackend,
    coulomb_boundary,
)
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector


def compare(h, s, boundary, sources, radius, angular, charge, energies, coupled=False):
    tick = perf_counter()
    spectral = SpectralRMatrixBackend(h, s, boundary, sources)
    spectral_preparation = perf_counter() - tick
    tick = perf_counter()
    sparse = SparseResolventBackend(csc_matrix(h), csc_matrix(s), csc_matrix(boundary), sources)
    sparse_preparation = perf_counter() - tick
    positive = spectral.eigenvalues[spectral.eigenvalues > .01]
    energies = list(energies) + ([float(positive[0])] if len(positive) else [])
    amplitudes = scattering = backward_error = 0.0
    spectral_seconds = sparse_seconds = 0.0
    pole_checks = 0
    rotation = np.linalg.qr(np.random.default_rng(261026).normal(size=(len(angular), len(angular))))[0]
    diagnostics = []
    for energy in energies:
        waves = coulomb_boundary(energy, radius, angular, charge)
        if coupled:
            waves = BoundaryWaves(*[
                rotation @ np.diag(value) for value in (
                    waves.regular, waves.irregular,
                    waves.regular_derivative, waves.irregular_derivative,
                )
            ])
        tick = perf_counter()
        reference = spectral.evaluate(energy, waves)
        spectral_seconds += perf_counter() - tick
        tick = perf_counter()
        candidate = sparse.evaluate(energy, waves)
        sparse_seconds += perf_counter() - tick
        amplitudes = max(amplitudes, float(
            np.linalg.norm(candidate.amplitudes - reference.amplitudes)
            / max(np.linalg.norm(reference.amplitudes), 1e-30)
        ))
        scattering = max(scattering, float(abs(candidate.scattering - reference.scattering).max()))
        backward_error = max(backward_error, sparse.last_diagnostics['backward_error'])
        pole_checks += int(reference.used_pole_fallback)
        diagnostics.append(sparse.last_diagnostics)
    report = dict(
        dimension=len(h), channels=len(angular), energies=len(energies), coupled=coupled,
        spectral_preparation_seconds=spectral_preparation,
        sparse_preparation_seconds=sparse_preparation,
        spectral_evaluation_seconds=spectral_seconds, sparse_evaluation_seconds=sparse_seconds,
        spectral_poles_checked=pole_checks, amplitudes_relative_norm_max=amplitudes,
        scattering_max_abs=scattering, backward_error_max=backward_error,
        operator_nonzeros=max(d['operator_nonzeros'] for d in diagnostics),
        factor_nonzeros_max=max(d['factor_nonzeros'] for d in diagnostics),
    )
    if amplitudes > 2e-7 or scattering > 2e-7 or backward_error > 1e-12:
        raise ArithmeticError(f'Sparse/spectral equivalence failed: {report}')
    return report


def run(directory):
    rows = []
    for active, first in [(1, 1), (2, 151), (3, 301)]:
        operators = read_operators(directory, active)
        vector = read_vector(directory / f'eq-vector-{first:05d}.bin')
        boundary, derivative = vector.boundary_operators()
        h = operators.strong_hamiltonian + .5 * boundary @ derivative.T
        sources = operators.sources.reshape(len(h), -1)
        for coupled in [False, True]:
            result = compare(h, operators.overlap, boundary, sources,
                             vector.knots[-1] + vector.asymptotic_shift,
                             vector.angular_momenta, vector.charge,
                             [.01, .1, .5, 1.5], coupled=coupled)
            result['reference_symmetry_index'] = active
            rows.append(result)
    # Public input contract: reject complex/nonfinite/asymmetric operators.
    rejected = 0
    for invalid in [np.array([[1., 1.], [0., 1.]]), np.eye(2) * np.nan, np.eye(2) * (1 + 1j)]:
        try:
            SparseResolventBackend(invalid, np.eye(2), np.ones((2, 1)), np.ones((2, 1)))
        except ValueError:
            rejected += 1
    if rejected != 3:
        raise AssertionError('Invalid sparse operator accepted')
    return dict(host=socket.getfqdn(), checks=rows, invalid_operators_rejected=rejected,
                checks_passed=True, source='unchanged CO operators; no new electronic jobs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not any(host in socket.getfqdn().lower() for host in ['oracle', 'mac.homenet']):
        raise SystemExit('Run qualification on Oracle or MAC-STUDIO')
    report = run(args.directory)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
