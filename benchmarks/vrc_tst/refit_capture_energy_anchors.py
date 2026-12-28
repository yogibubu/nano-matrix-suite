"""Refit a completed capture field with frozen high-level interaction energies."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq

from guide_h2s_scans_by_flux import context, load
from matrix_core import atomic_json_write, sha256_file
from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
from two_molecular_reactions import host_identity


def add_energy_observations(prior, points, delta, radial_rows, ridge):
    """Update the native covariance fit with measured energies and fixed scan jets."""
    n = len(prior.coefficients)
    width = prior.directions.shape[1] + 1
    empty_directions = np.empty((len(points), 0, points.shape[1]))
    probes = replace(prior, points=points, directions=empty_directions,
                     coefficients=np.zeros(len(points)))
    coupling = prior.covariance(points, empty_directions)
    matrix = np.empty((n + len(points), n + len(points)))
    for first in range(0, len(prior.points), 64):
        block = slice(first, first + 64)
        rows = slice(first * width, min(first + 64, len(prior.points)) * width)
        matrix[rows, :n] = prior.covariance(prior.points[block], prior.directions[block])
    matrix[:n, n:] = coupling.T
    matrix[n:, :n] = coupling
    matrix[n:, n:] = probes.covariance(points, empty_directions)

    anchors = matrix[radial_rows].copy()
    matrix.flat[:: len(matrix) + 1] += ridge
    factor = cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False)
    increment = cho_solve(factor, np.r_[np.zeros(n), delta], check_finite=False)
    response = cho_solve(factor, anchors.T, check_finite=False)
    multipliers = lstsq(anchors @ response, anchors @ increment, cond=1.e-12,
                        check_finite=False)[0]
    increment -= response @ multipliers
    if np.max(np.abs(anchors @ increment)) > 1.e-9:
        raise ValueError('Refit changes an acquired radial energy or slope')

    # The five derivative coefficient slots at each energy-only center stay
    # zero in the serialized dense layout. They never enter the solve.
    padded = np.zeros((len(points), width))
    padded[:, 0] = increment[n:]
    return replace(prior, points=np.vstack((prior.points, points)),
                   directions=np.concatenate((prior.directions,
                       np.zeros((len(points), width - 1, points.shape[1])))),
                   coefficients=np.r_[increment[:n], padded.ravel()])


def run(case, parent, electronic, output):
    host = host_identity()
    _, field, model_path, _, _ = context(parent, case)
    records = load(electronic / 'request.json')
    comparison = load(electronic / 'comparison.json')
    jobs = {job['id']: job for job in records['jobs']}
    rows = comparison['rows']
    if (len(rows) != len(jobs) or {row['id'] for row in rows} != jobs.keys()
            or len(jobs) == 0):
        raise ValueError('Every new electronic geometry needs one measured energy')
    zero = sum(load(electronic / 'results' / fragment['id'] / 'result.json')
               ['result']['energy_hartree'] for fragment in records['fragments'])
    new_energy = []
    for row in rows:
        result = load(electronic / 'results' / row['id'] / 'result.json')
        if result['input'] != jobs[row['id']] or not result['result']['coupled_cluster_converged']:
            raise ValueError(f'Unqualified energy for {row["id"]}')
        new_energy.append(result['result']['energy_hartree'] - zero)
    np.testing.assert_allclose(new_energy, [row['reference_interaction_hartree'] for row in rows],
                               atol=1.e-12, rtol=0.)
    xyz = np.asarray([jobs[row['id']]['coordinates_angstrom'] for row in rows])
    old_energy = field(xyz)
    np.testing.assert_allclose(old_energy, [row['model_interaction_hartree'] for row in rows],
                               atol=2.e-9, rtol=0.)

    observations = parent / 'original_validation_view/independent_capture/qm_observations.npz'
    with np.load(observations, allow_pickle=False) as data:
        old_xyz, frames, target, held = (data[key] for key in
                                        ('xyz_angstrom', 'frames', 'observations', 'held'))
    train = np.setdiff1d(np.arange(len(old_xyz)), held)
    prior = field.parent.residual
    features, jac = field.parent.chart.jets(old_xyz[train])
    np.testing.assert_allclose(features, prior.points, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(np.einsum('nka,nap->nkp', frames[train], jac), prior.directions,
                               atol=1.e-12, rtol=0.)
    knots = np.array(sorted({index for patch in field.patches for index in patch.training_indices}))
    knot_centers = np.searchsorted(train, knots)
    np.testing.assert_array_equal(train[knot_centers], knots)
    width = target.shape[1]
    radial_rows = (width * knot_centers[:, None] + np.arange(width)).ravel()
    selected = load(parent / 'demonstrated_procedure/parent_report.json')['selected']
    ridge = selected['noise'] ** 2 + 1.e-14
    increment = add_energy_observations(prior, field.parent.chart.features(xyz),
                                        np.asarray(new_energy) - old_energy, radial_rows, ridge)
    coefficients = increment.coefficients.copy()
    coefficients[:len(prior.coefficients)] += prior.coefficients
    fitted = replace(field, parent=replace(field.parent,
                                            residual=replace(increment, coefficients=coefficients)))
    restored = ScanCompletedPairInteraction.from_dict(fitted.to_dict())
    previous_jets = field.predict_jets(old_xyz, frames)
    fitted_jets = restored.predict_jets(old_xyz, frames)
    scan_error = float(np.max(np.abs(fitted_jets[knots] - previous_jets[knots])))
    if scan_error > 1.e-9:
        raise ValueError('Serialized refit changes radial values or slopes')
    fitted_energy = restored(xyz)
    high_level_error = float(np.max(np.abs(fitted_energy - new_energy)))
    if high_level_error > 1.e-4:
        raise ValueError('The six energy observations miss the retained fit tolerance')

    def electronic_errors(jets, indices):
        error = jets[indices] - target[indices]
        return dict(max_energy=float(np.max(abs(error[:, 0]))),
                    max_gradient=float(np.max(abs(error[:, 1:]))),
                    rms_energy=float(np.sqrt(np.mean(error[:, 0] ** 2))),
                    rms_gradient=float(np.sqrt(np.mean(error[:, 1:] ** 2))))

    output.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output / 'model.json', fitted.to_dict(), allow_nan=False)
    atomic_json_write(output / 'increment.json', increment.to_dict(), allow_nan=False)
    report = dict(host=host, source_model_sha256=sha256_file(model_path),
                  source_observations_sha256=sha256_file(observations),
                  coupled_cluster_comparison_sha256=sha256_file(electronic / 'comparison.json'),
                  model_sha256=sha256_file(output / 'model.json'),
                  previous_training_points=len(train), new_energy_points=len(xyz),
                  new_gradient_points=0, new_electronic_jobs=0,
                  radial_knots=len(knots), ridge=ridge, max_radial_jet_change=scan_error,
                  high_level_max_error_hartree=high_level_error,
                  previous_training_errors=electronic_errors(previous_jets, train),
                  fitted_training_errors=electronic_errors(fitted_jets, train),
                  previous_control_errors=electronic_errors(previous_jets, held),
                  fitted_control_errors=electronic_errors(fitted_jets, held),
                  points=[dict(id=row['id'], previous=float(a), fitted=float(b), reference=float(c))
                          for row, a, b, c in zip(rows, old_energy, fitted_energy, new_energy, strict=True)])
    atomic_json_write(output / 'fit.json', report, allow_nan=False)
    print(f'{len(xyz)} coupled-cluster energies; maximum residual {high_level_error:.3e} Eh', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'parent', 'electronic', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.case, args.parent, args.electronic, args.output)
