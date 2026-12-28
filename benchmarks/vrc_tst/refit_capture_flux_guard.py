"""Refit a conservative Hermite residual under fixed capture-flux bounds."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann
from scipy.linalg import cholesky, qr, solve_triangular, svd
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

from calibrate_archived_vrc_poses import archived_log_flux_jets
from guide_h2s_scans_by_flux import comparison_enclosure, context, load, validate_completed_field
from two_molecular_reactions import host_identity


def repair_acquired_knots(case, current, setup, output):
    """Include the acquired radii in the analytic parent restriction."""
    from complete_demonstrated_scan_fit import complete
    from matrix_core import sha256_file

    _, previous, original, _, _ = context(current, case)
    bindings = load(setup/'demonstrated_scan_complete/request.json')
    rebuilt = complete(
        setup/'fit_root_followed/endpoints.npz', setup/'demonstrated_procedure/parent_field.json',
        output/'knot_completion', tuple(bindings['frame_atoms']), bindings['fragment_atoms'],
        bindings['operations'], include_acquired_knots=True,
    )
    patches = []
    for patch, old in zip(rebuilt.patches, previous.patches, strict=True):
        if (patch.electronic.record != old.electronic.record
                or patch.training_indices != old.training_indices or patch.support != old.support
                or patch.transition_width != old.transition_width
                or not all(np.any(np.isclose(r, patch.parent.record['radii'], rtol=0., atol=1.e-12))
                           for r in patch.electronic.record['radii'])):
            raise ValueError('The corrected parent restriction must preserve the acquired curves and supports')
        patches.append(replace(patch, radial_continuation=old.radial_continuation))
    field = replace(previous, patches=tuple(patches))
    evidence = dict(source_sha256=sha256_file(original), acquired_knots_included=True)
    validate_completed_field(current, output/'knot_corrected', field, evidence)


def energy_basis(residual, chart, xyz, path):
    """Cache the unchanged scalar Hermite basis for an immutable pose archive."""
    if not path.exists():
        pending = path.with_suffix('.partial.npy')
        matrix = np.lib.format.open_memmap(
            pending, mode='w+', dtype=float, shape=(len(xyz), residual.coefficients.size)
        )
        for first in range(0, len(xyz), 256):
            last = min(first + 256, len(xyz))
            features = chart.features(xyz[first:last])
            matrix[first:last] = residual.covariance(
                features, np.empty((len(features), 0, features.shape[1]))
            )
        matrix.flush()
        del matrix
        pending.replace(path)
    return np.load(path, mmap_mode='r', allow_pickle=False)


def residual_directions(field, xyz, frames, training, thermal, pilot_cells, noise, errors, previous_searches=()):
    """Use flux sensitivity directions in the metric of the native ridge solve."""
    residual = field.parent.residual
    features, jacobian = field.parent.chart.jets(xyz)
    derivatives = np.einsum('nka,nap->nkp', frames, jacobian)
    if not (np.allclose(features, residual.points, rtol=0., atol=1.e-12)
            and np.allclose(derivatives, residual.directions, rtol=0., atol=1.e-12)):
        raise ValueError('Training geometries must match the fitted Hermite basis')
    covariance = residual.covariance(features, derivatives)
    diagonal = np.diag(covariance)
    if np.any(diagonal <= 0):
        raise ValueError('The native ridge metric requires positive jet variances')
    scale = np.sqrt(diagonal)
    metric = covariance / scale[:, None] / scale[None, :]
    metric = (metric + metric.T)/2
    metric.flat[:: len(metric) + 1] += noise**2 + 1.e-12
    factor = cholesky(metric, lower=True)

    def whiten(rows):
        return solve_triangular(factor, (rows / scale).T, lower=True).T

    position = {i: row for row, i in enumerate(training)}
    scan_knots = sorted({position[i] for patch in field.patches for i in patch.training_indices})
    # The correction has zero energy and projected force on the original
    # radial knots. The fitted scan curves and their existing joins stay fixed.
    jet_width = frames.shape[1] + 1
    scan_rows = (jet_width*np.asarray(scan_knots)[:, None] + np.arange(jet_width)).ravel()
    anchor_matrix = whiten(covariance[scan_rows])
    anchors, structure, _ = qr(anchor_matrix.T, mode='economic', pivoting=True)
    rank = np.count_nonzero(abs(np.diag(structure)) > 1.e-10*abs(structure[0, 0]))
    anchors = anchors[:, :rank]

    sensitivities = []
    for basis, weights in pilot_cells:
        relative_weights = weights / weights.sum(axis=0)
        sensitivities.append(-thermal[:, None]*(relative_weights.T @ basis))
    rows = whiten(np.concatenate(sensitivities))
    rows -= (rows @ anchors) @ anchors.T
    row_norm = np.linalg.norm(rows, axis=1)
    if np.any(row_norm == 0):
        raise ValueError('A flux constraint is insensitive to the free Hermite coefficients')
    _, values, axes = svd(rows / row_norm[:, None], full_matrices=False)
    axes = axes[values > values[0]*1.e-10]
    def unwhiten(rows):
        return (solve_triangular(factor.T, rows.T)/scale[:, None])*1.e-4

    directions = unwhiten(axes)
    for prior in previous_searches:
        if prior.shape != (directions.shape[1],):
            raise ValueError('The checkpoint does not match the previous Hermite directions')
        previous = directions @ prior
        active = abs(errors + covariance @ previous) >= .999*1.e-4
        latest = [covariance[active]]
        for basis, weights in pilot_cells:
            log_weights = np.log(weights, where=weights > 0, out=np.full_like(weights, -np.inf))
            log_weights -= (basis @ previous)[:, None]*thermal
            relative = np.exp(log_weights - np.max(log_weights, axis=0))
            relative /= relative.sum(axis=0)
            latest.append(-thermal[:, None]*(relative.T @ basis))
        # Keep the original solution available and add directions that can
        # redistribute its active training constraints in the same metric.
        extra_rows = whiten(np.concatenate(latest))
        original_norm = np.linalg.norm(extra_rows, axis=1)
        used, _ = qr(np.column_stack((anchors, axes.T)), mode='economic')
        extra_rows -= (extra_rows @ used) @ used.T
        norm = np.linalg.norm(extra_rows, axis=1)
        informative = norm > 1.e-9*original_norm
        if not np.any(informative):
            raise ValueError('No additional direction is available in the original residual')
        _, strengths, extra = svd(extra_rows[informative]/norm[informative, None], full_matrices=False)
        extra = extra[strengths > strengths[0]*1.e-9]
        extra -= (extra @ used) @ used.T
        new_axes, _ = qr(extra.T, mode='economic')
        directions = np.column_stack((directions, unwhiten(new_axes.T)))
        axes = np.vstack((axes, new_axes.T))
    training_basis = covariance @ directions
    if np.max(abs(training_basis[scan_rows])) > 1.e-9:
        raise ValueError('Flux directions changed the acquired scan knots')
    return directions, training_basis


def solve_guard(log_flux, training_basis, errors, lower, upper, max_iterations, checkpoint):
    """Minimize the native ridge displacement within exact sampled flux bounds."""
    tolerance = 1.e-4
    n = training_basis.shape[1]
    prior = np.zeros(n)
    if checkpoint.exists():
        state = load(checkpoint)
        prior = np.asarray(state['coordinates'])
        consumed = int(state['iteration'])
    else:
        consumed = 0

    def residual(z):
        return log_flux(tuple(z))[0]

    def jacobian(z):
        return log_flux(tuple(z))[1]

    def write(z):
        nonlocal consumed
        consumed += 1
        from matrix_core import atomic_json_write
        atomic_json_write(checkpoint, dict(iteration=consumed, coordinates=z.tolist()), allow_nan=False)

    direction = np.full(n, 1/np.sqrt(n))
    if not np.allclose((residual(1.e-5*direction)-residual(-1.e-5*direction))/2.e-5,
                       jacobian(np.zeros(n)) @ direction, rtol=2.e-6, atol=1.e-8):
        raise ValueError('Flux constraint Jacobian failed the finite-difference check')
    if consumed >= max_iterations:
        raise ValueError('The agreed iteration budget is exhausted')
    constraints = [
        LinearConstraint(training_basis/tolerance, -1.-errors/tolerance, 1.-errors/tolerance),
        NonlinearConstraint(residual, lower, upper, jac=jacobian),
    ]
    result = minimize(lambda z: (.5*(z @ z), z), prior, jac=True, method='SLSQP',
                      constraints=constraints, callback=write,
                      options=dict(maxiter=max_iterations-consumed, ftol=1.e-12))
    logs = residual(result.x)
    fit_error = np.max(abs(errors + training_basis @ result.x))
    slack = min(np.min(logs-lower), np.min(upper-logs))
    return result.x, dict(success=bool(result.success), message=str(result.message),
                          budget=max_iterations, iterations=consumed,
                          max_training_jet_error=float(fit_error), minimum_log_flux_slack=float(slack),
                          log_flux_ratios=logs.tolist(),
                          accepted=bool(result.success and slack >= -1.e-9 and fit_error <= tolerance*(1.+1.e-8)))


def run(case, field_dir, reference_dir, pilot_dir, reference_pilot, checked_reference,
        enclosure, output, max_iterations, continue_search=False, pilot_band=None,
        expand_margin=0, additional_iterations=0):
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.vrc_tst import HARTREE_J

    host = host_identity()
    candidate, reference, checked = (load(p/'summary.json') for p in (pilot_dir, reference_pilot, checked_reference))
    pilot_id, ref_id, checked_id = (x['identity'] for x in (candidate, reference, checked))
    stable_keys = ('coordinate_id', 'channel_ids', 'temperatures_kelvin', 'radii_angstrom')
    sample_keys = ('seed', 'power', 'replicates')
    if (any(pilot_id[k] != ref_id[k] for k in stable_keys+sample_keys)
            or any(ref_id[k] != checked_id[k] for k in stable_keys)
            or ref_id['model_sha256'] != checked_id['model_sha256']):
        raise ValueError('Both archived pilots must share poses and the verified contact family')
    radii = pilot_id['radii_angstrom']
    binding, field, model_path, source, _ = context(field_dir, case, extra_radii=radii)
    all_data_path = field_dir/'all_observations.json'
    all_data = load(all_data_path) if all_data_path.exists() else None
    _, _, ref_path, _, _ = context(reference_dir, case, extra_radii=radii)
    if sha256_file(model_path) != pilot_id['model_sha256'] or sha256_file(ref_path) != ref_id['model_sha256']:
        raise ValueError('Archived flux poses do not bind to these two interactions')
    enclosed = comparison_enclosure(case, field_dir, enclosure, pilot_id)
    eligible = enclosed['eligible_surfaces']
    selected = np.asarray(checked['bottleneck_indices'])
    if not set(selected.ravel()).issubset(eligible):
        raise ValueError('The checked minima must enclose the entrance adduct')
    n_channels, n_temperatures = selected.shape
    channels, temperatures = np.indices(selected.shape)
    reference_flux = np.asarray(reference['surface_flux'])[selected, channels, temperatures]
    if np.any(reference_flux <= 0):
        raise ValueError('Each guarded channel and temperature needs a positive reference flux')
    labels = ref_id['channel_ids']
    contact_channel = np.asarray([labels.index(label) for label in binding.domain_partition.channel_ids])
    thermal = HARTREE_J/(Boltzmann*np.asarray(pilot_id['temperatures_kelvin']))

    output.mkdir(parents=True, exist_ok=True)
    request_path = output/'request.json'
    request = dict(host=host, candidate=pilot_id, reference=ref_id, checked_reference=checked_id,
                   eligible_surfaces=eligible,
                   reference_minimizers=selected[0].tolist() if n_channels == 1 else selected.tolist(),
                   enclosure_sha256=sha256_file(enclosure), max_iterations=max_iterations,
                   relative_flux_tolerance=.01, training_tolerance=1.e-4)
    if all_data is not None:
        request.update(all_observations_sha256=sha256_file(all_data_path), pilot_band=pilot_band)
    if request_path.exists() and load(request_path) != request:
        raise ValueError('Preserve the exact constrained fitting inputs across retries')
    atomic_json_write(request_path, request, allow_nan=False)
    cells = []
    for i in eligible:
        files = [p/f'surface_{i:02d}.npz' for p in (pilot_dir, reference_pilot)]
        with np.load(files[0], allow_pickle=False) as fresh, np.load(files[1], allow_pickle=False) as old:
            xyz = fresh['xyz']
            if not np.array_equal(xyz, old['xyz']) or not np.array_equal(fresh['owners'], old['owners']):
                raise ValueError('Reference and candidate quadrature use different geometries')
            basis = energy_basis(field.parent.residual, field.parent.chart, xyz, output/f'basis_{i:02d}.npy')
            count = 2**pilot_id['power']*pilot_id['replicates']
            for channel, reference_minimum in enumerate(reference_flux):
                contribution = fresh['contributions']*(contact_channel[fresh['owners']] == channel)[:, None]
                weights = contribution/(count*reference_minimum)
                if np.any(weights.sum(axis=0) == 0):
                    raise ValueError(f'Surface {i} has no sampled flux for {labels[channel]}')
                cells.append((basis, weights))
        print(f'Prepared Hermite energy basis for surface {i}', flush=True)

    observations = field_dir/'original_validation_view/independent_capture/qm_observations.npz'
    with np.load(observations, allow_pickle=False) as data:
        training = np.setdiff1d(np.arange(len(data['ids'])), data['held'])
        if len(training) != source['training_count'] or len(data['held']) != source['excluded_count']:
            raise ValueError('Keep the original construction and control membership')
        if all_data is not None:
            if (not all_data['refit_all_observations']
                    or all_data['source_observations_sha256'] != sha256_file(observations)
                    or all_data['fit_count'] != len(data['ids']) or all_data['independent_control_count']):
                raise ValueError('The all-observation fit must use the exact archived electronic data')
            training = np.arange(len(data['ids']))
        xyz, frames, observed = (data[key][training] for key in ('xyz_angstrom', 'frames', 'observations'))
    with np.load(field_dir/'demonstrated_scan_complete/validation_cartesian.npz', allow_pickle=False) as saved:
        errors = (saved['prediction'][training] - observed).ravel()
    scan_knots = {index for patch in field.patches for index in patch.training_indices}
    fixed_rows = np.isin(training, list(scan_knots))
    if np.any(abs(errors.reshape(-1, frames.shape[1]+1)[fixed_rows]) > 1.e-4):
        raise ValueError('A fixed radial knot already exceeds the unchanged electronic tolerance')
    noise = load(field_dir/'demonstrated_procedure/parent_report.json')['selected']['noise']
    prior_checkpoint = output/'checkpoint.json'
    prior = load(prior_checkpoint) if continue_search else None
    if prior is not None and load(output/'solver.json')['accepted']:
        raise ValueError('The initial constrained fit already passed')
    start = np.asarray(prior['coordinates']) if prior is not None else None
    searches = [start] if start is not None else []
    margin_state = None
    for level in range(expand_margin):
        if all_data is None:
            suffix = '' if level == 0 else '_expanded' if level == 1 else f'_expanded_{level}'
            prefix = f'margin{suffix}'
        else:
            prefix = 'expanded' if level == 0 else f'expanded_{level + 1}'
        margin_report = load(output/f'{prefix}_solver.json')
        if pilot_band is None or margin_report['accepted']:
            raise ValueError('Expansion requires a stalled tighter-band solve')
        margin_state = load(output/f'{prefix}_checkpoint.json')
        searches.append(np.asarray(margin_state['coordinates']))
    directions, training_basis = residual_directions(field, xyz, frames, training, thermal, cells,
                                                      noise, errors, searches)
    groups = [(basis @ directions, np.zeros(len(basis)), weights, thermal) for basis, weights in cells]
    log_flux = archived_log_flux_jets(groups, np.ones(directions.shape[1]))
    if pilot_band is not None and (not (continue_search or all_data is not None) or not 0 < pilot_band < .01):
        raise ValueError('A tighter pilot band requires continuation from a completed constrained fit')
    lower = np.full((len(eligible), n_channels, n_temperatures), np.log(.99))
    upper = np.full_like(lower, np.inf)
    surface_index = {i: row for row, i in enumerate(eligible)}
    band = .01 if pilot_band is None else pilot_band
    for channel, temperature in np.ndindex(selected.shape):
        i = surface_index[selected[channel, temperature]]
        upper[i, channel, temperature] = np.log1p(band)
        lower[i, channel, temperature] = np.log1p(-band)
    checkpoint = prior_checkpoint if prior is None else output/'expanded_checkpoint.json'
    report = output/('solver.json' if prior is None else 'expanded_solver.json')
    verification_request = request_path
    guarded_name = 'guarded'
    if pilot_band is not None and all_data is None:
        if not load(report)['accepted']:
            raise ValueError('The preceding constrained fit needs to satisfy its pilot bounds')
        verification_request = output/'margin_request.json'
        margin_inputs = dict(relative_pilot_band=pilot_band, basis_request_sha256=sha256_file(request_path),
                             prior_checkpoint_sha256=sha256_file(checkpoint), prior_solver_sha256=sha256_file(report))
        if verification_request.exists() and load(verification_request) != margin_inputs:
            raise ValueError('Preserve the exact inputs of the constrained continuation')
        atomic_json_write(verification_request, margin_inputs, allow_nan=False)
        state = load(checkpoint)
        previous_log = load(report)['log_flux_ratios']
        checkpoint, report = output/'margin_checkpoint.json', output/'margin_solver.json'
        if expand_margin:
            previous_log = margin_report['log_flux_ratios']
            padded = np.pad(margin_state['coordinates'], (0, directions.shape[1]-len(margin_state['coordinates'])))
            state = dict(iteration=margin_state['iteration'], coordinates=padded.tolist())
            name = 'margin_expanded' if expand_margin == 1 else f'margin_expanded_{expand_margin}'
            checkpoint, report = output/f'{name}_checkpoint.json', output/f'{name}_solver.json'
        guarded_name = 'guarded_margin'
    elif all_data is not None and expand_margin:
        previous_log = margin_report['log_flux_ratios']
        padded = np.pad(margin_state['coordinates'], (0, directions.shape[1]-len(margin_state['coordinates'])))
        state = dict(iteration=margin_state['iteration'], coordinates=padded.tolist())
        name = f'expanded_{expand_margin + 1}'
        checkpoint, report = output/f'{name}_checkpoint.json', output/f'{name}_solver.json'
    elif prior is not None and not checkpoint.exists():
        state = dict(iteration=prior['iteration'], coordinates=np.pad(start, (0, directions.shape[1]-len(start))).tolist())
        previous_log = load(output/'solver.json')['log_flux_ratios']
    else:
        state = None
    if state is not None and not checkpoint.exists():
        if not np.allclose(log_flux(tuple(state['coordinates']))[0], previous_log, atol=1.e-9, rtol=0.):
            raise ValueError('The expanded solve failed to reproduce its starting checkpoint')
        atomic_json_write(checkpoint, state, allow_nan=False)
    if additional_iterations:
        if not checkpoint.exists() or not report.exists():
            raise ValueError('Additional iterations require an existing solver checkpoint')
        stopped = load(report)
        saved = load(checkpoint)
        if (stopped['accepted'] or stopped['budget'] != max_iterations
                or stopped['iterations'] != saved['iteration']):
            raise ValueError('Additional iterations require the original, unaccepted solve')
        if not np.allclose(log_flux(tuple(saved['coordinates']))[0], stopped['log_flux_ratios'],
                           atol=1.e-9, rtol=0.):
            raise ValueError('The renewed solve failed to reproduce its starting checkpoint')
        renewed = checkpoint.with_name(checkpoint.stem + '_renewed.json')
        if not renewed.exists():
            atomic_json_write(renewed, saved, allow_nan=False)
        checkpoint = renewed
        report = report.with_name(report.stem + '_renewed.json')
        max_iterations = saved['iteration'] + additional_iterations
    coefficients, proof = solve_guard(log_flux, training_basis, errors, lower.ravel(), upper.ravel(),
                                      max_iterations, checkpoint)
    atomic_json_write(report, proof, allow_nan=False)
    print(proof, flush=True)
    if not proof['accepted']:
        raise RuntimeError('No acceptable constrained residual was obtained within the agreed solve')
    residual = replace(field.parent.residual, coefficients=field.parent.residual.coefficients+directions @ coefficients)
    corrected = replace(field, parent=replace(field.parent, residual=residual))
    evidence = dict(request_sha256=sha256_file(verification_request), solver_sha256=sha256_file(report),
                    source_model_sha256=sha256_file(model_path),
                    scientific_change='coefficient-only Hermite refit under paired capture-flux constraints')
    validate_completed_field(field_dir, output/guarded_name, corrected, evidence)
    if all_data is not None:
        completed = output/guarded_name
        err = abs(corrected.predict_jets(xyz, frames)-observed)
        report_all = dict(all_data, source_model_sha256=sha256_file(model_path),
                          max_energy_error=float(err[:, 0].max()), max_gradient_error=float(err[:, 1:].max()),
                          rms_energy_error=float(np.sqrt(np.mean(err[:, 0]**2))),
                          rms_gradient_error=float(np.sqrt(np.mean(err[:, 1:]**2))),
                          flux_constraints_verified_on_pilot=True)
        atomic_json_write(completed/'all_observations.json', report_all, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'field_dir', 'reference_dir', 'pilot_dir', 'reference_pilot',
                 'checked_reference', 'enclosure', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--max-iterations', type=int, default=60, choices=range(1, 61), metavar='1–60')
    parser.add_argument('--continue-search', action='store_true')
    parser.add_argument('--pilot-band', type=float)
    parser.add_argument('--expand-margin', type=int, nargs='?', const=1, default=0)
    parser.add_argument('--additional-iterations', type=int, choices=range(1, 61), default=0,
                        metavar='1–60', help='extend a stopped solve from its persisted coordinates')
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ('case', 'field_dir', 'reference_dir', 'pilot_dir',
          'reference_pilot', 'checked_reference', 'enclosure', 'output')), args.max_iterations,
          args.continue_search, args.pilot_band, args.expand_margin, args.additional_iterations)
