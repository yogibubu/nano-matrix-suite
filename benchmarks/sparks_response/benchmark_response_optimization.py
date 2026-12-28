"""Interleaved matched-workload response timings against a frozen source revision."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from matrix_sparks.execution import require_compute_host
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector
from matrix_sparks.continuum.response import (
    GalerkinSternheimerResponse, SpectralSternheimerResponse, screen_response,
)
from matrix_sparks.continuum.response_boundary import CoulombResponseBoundary


def load(path, name):
    spec = importlib.util.spec_from_file_location('matrix_sparks.continuum.' + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare(functions, arguments, repeats):
    times = [[], []]
    error = 0.
    # Warm both implementations; alternate order to reduce scheduling bias.
    for f in functions:
        for arg in arguments:
            f(arg)
    for repeat in range(repeats):
        outputs = [None, None]
        for i in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            start = perf_counter()
            outputs[i] = [functions[i](arg) for arg in arguments]
            times[i].append(perf_counter() - start)
        for before, after in zip(*outputs):
            diff = np.linalg.norm(before - after) / max(np.linalg.norm(before), 1e-100)
            error = max(error, float(diff))
    if error > 5e-8:
        raise AssertionError(('Changed response', error))
    medians = [float(np.median(x)) for x in times]
    return dict(before_seconds=times[0], after_seconds=times[1],
                before_median_seconds=medians[0], after_median_seconds=medians[1],
                speedup=medians[0] / medians[1], maximum_relative_difference=error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operators', type=Path, required=True)
    p.add_argument('--baseline-response', type=Path, required=True)
    p.add_argument('--baseline-boundary', type=Path, required=True)
    p.add_argument('--repetitions', type=int, default=5)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.repetitions < 3:
        raise ValueError('At least three interleaved repetitions are required')
    host = require_compute_host()
    old = load(a.baseline_response, '_optimization_baseline_response')
    old_boundary = load(a.baseline_boundary, '_optimization_baseline_boundary')
    op = read_operators(a.operators, 1)
    vec = read_vector(a.operators / 'eq-vector-00001.bin')
    b, db = vec.boundary_operators()
    h = op.strong_hamiltonian + .5 * b @ db.T
    e, c = eigh(h, op.overlap, subset_by_index=(0, 4), check_finite=False)
    sources = op.sources[:, 0, :, :5].transpose(2, 0, 1).copy()
    boundaries = [owner(b, vec.knots[-1], vec.angular_momenta, vec.charge)
                  for owner in (old_boundary.CoulombResponseBoundary, CoulombResponseBoundary)]
    record = dict(host=str(host), repetitions=a.repetitions, basis_dimension=len(h),
                  occupied_orbitals=5, external_potentials=3,
                  baseline_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (a.baseline_response, a.baseline_boundary)})
    import matrix_sparks.continuum.response as response_owner
    import matrix_sparks.continuum.response_boundary as boundary_owner
    record['optimized_sha256'] = {
        Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (response_owner, boundary_owner)
    }
    spectral = [owner(h, op.overlap, c, e, np.full(5, 2.), sources, boundary=boundary)
                for owner, boundary in zip((old.SpectralSternheimerResponse,
                                            SpectralSternheimerResponse), boundaries)]
    photons = np.linspace(1.5, 2.5, 15)
    record['photon_energies_hartree'] = photons.tolist()
    record['spectral_scan'] = compare([x.evaluate for x in spectral], photons, a.repetitions)
    record['spectral_preparation_seconds'] = [x.preparation_seconds for x in spectral]
    sparse = [owner(h, op.overlap, c, e, np.full(5, 2.), sources, boundary_self_energy=boundary)
              for owner, boundary in zip((old.GalerkinSternheimerResponse,
                                          GalerkinSternheimerResponse), boundaries)]
    record['sparse_three_energies'] = compare([x.evaluate for x in sparse], photons[[0, 7, 14]],
                                             a.repetitions)
    record['optimized_solvers_full_scan'] = compare(
        [sparse[1].evaluate, spectral[1].evaluate], photons, 3)
    record['optimized_solvers_full_scan']['methods'] = ['projected sparse', 'complete spectrum']
    record['optimized_solvers_full_scan']['repetitions'] = 3
    rng = np.random.default_rng(551)
    record['screening'] = []
    for n in (128, 512, 1484):
        chi = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / n
        k = rng.normal(size=(n, n)) / n
        ext = rng.normal(size=(n, 3))
        result = compare([lambda _, f=f: f(chi, k, ext).effective_potential
                          for f in (old.screen_response, screen_response)], [None], a.repetitions)
        record['screening'].append(dict(dimension=n, **result))
    record['scope'] = 'Same CO operators and sources; response implementation timings, not complete molecular TDDFT'
    a.output.write_text(json.dumps(record, indent=2) + '\n')
    print(a.output.read_text())


if __name__ == '__main__':
    main()
