"""Prepare/replay a local orientation blend with native Hermite/partition owners.

No electronic jobs. Controls are read only after the finite training-only
comparison. Each block deletion removes every symmetry image of one QM point.
"""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from two_molecular_reactions import host_identity


def candidate(task):
    root, radial, angular = task
    from scipy.linalg import cho_solve
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pes import HermitePatch, LocalHermiteSurface
    from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual, gram_orientation_points
    root = Path(root); request = json.loads((root/'request.json').read_text())
    path = root/f'r{radial:g}_a{angular:g}.json'
    if path.exists():
        return json.loads(path.read_text())
    cache = np.load(root/'training.npz')
    q, dq, target = cache['q'], cache['dq'], cache['target']
    group = tuple(tuple(p) for p in request['permutations'])
    units = np.ones(q.shape[1]); units[0] = request['radial_span']
    envelope = cache['envelope']; amp = envelope[:, 0, 0]
    e = target[:, 0]/amp
    g = (target[:, 1:] - envelope[:, 1:, 0]*e[:, None])/amp[:, None]
    x = np.concatenate([q[:, p]/units for p in group])
    dx = np.concatenate([dq[:, :, p]/units for p in group])
    y = np.tile(np.column_stack((e, g)), (len(group), 1))
    angular_x, adx = gram_orientation_points(
        x*units, dx*units, units, request['projection_stop'], request['radial_extent'])
    # Farthest-point covering uses geometry alone, with deterministic ties.
    centers = [0]; distance = np.linalg.norm(angular_x-angular_x[0], axis=1)
    while distance.max() > angular/2:
        index = int(np.argmax(distance)); centers.append(index)
        distance = np.minimum(distance, np.linalg.norm(angular_x-angular_x[index], axis=1))
    center_points = angular_x[centers]
    distances = np.linalg.norm(angular_x[:, None]-center_points[None], axis=2)
    # Every active observation belongs to that patch's fit. The small positive
    # margin includes the second nearest geometry if the prescribed support
    # contains only its center. No energy or error enters support construction.
    widths = np.maximum(angular, np.sort(distances, axis=0)[1]*(1+1e-8))
    width_factor = 1.
    if request.get('extend_geometry_coverage', False):
        geometry = np.load(root/'geometry.npz')['q']
        query = np.concatenate([geometry[:, image] for image in group])
        angular_query, _ = gram_orientation_points(query, np.empty((len(query), 0, q.shape[1])),
            units, request['projection_stop'], request['radial_extent'])
        ratios = (np.linalg.norm(angular_query[:, None]-center_points[None], axis=2)/widths[None]).min(1)
        width_factor = max(1., 2*float(ratios.max()))
        widths = widths*width_factor
    surface = LocalHermiteSurface((), center_points, widths, 'compact_c2')
    w, dw = surface.partition(angular_x, adx)
    block = y.shape[1]; n = len(q)
    loo = np.zeros_like(y); training_error = np.zeros_like(y); patches = []
    lengths = np.r_[radial, np.full(q.shape[1]-1, angular)]
    checkpoint_root = root/'patches'/f'r{radial:g}_a{angular:g}'
    if request.get('checkpoint_local_patches', False):checkpoint_root.mkdir(parents=True, exist_ok=True)
    request_hash = sha256_file(root/'request.json')
    for j in range(len(centers)):
        active = np.flatnonzero(w[:, j] > 0)
        checkpoint = checkpoint_root/f'{j:04d}.json'
        if request.get('checkpoint_local_patches', False) and checkpoint.exists():
            cached = json.loads(checkpoint.read_text())
            if cached['request_sha256'] != request_hash or cached['active'] != active.tolist():
                raise ValueError('local patch checkpoint inputs changed')
            patch = HermitePatch.from_dict(cached['patch'])
            err = np.asarray(cached['training_error']); local_error = np.asarray(cached['loo'])
        else:
            patch, err, local_error = fit_local_patch(x, dx, y, active, n, block,
                lengths, request['regularization'])
            if request.get('checkpoint_local_patches', False):
                atomic_json_write(checkpoint, dict(request_sha256=request_hash, active=active.tolist(),
                    patch=patch.to_dict(), training_error=err.tolist(), loo=local_error.tolist()), allow_nan=False)
        patches.append(patch)
        training_error[active] += w[active, j, None]*err
        training_error[active, 1:] += dw[active, j]*err[:, :1]
        loo[active] += w[active, j, None]*local_error
        loo[active, 1:] += dw[active, j]*local_error[:, :1]
    def physical_error(error):
        averaged = error.reshape(len(group), n, block).mean(0)
        return np.einsum('nij,nj->ni', envelope, averaged)
    cv = physical_error(loo); train = physical_error(training_error)
    report = dict(radial=radial, angular=angular, patch_count=len(patches),
                  patch_sizes=[len(p.points) for p in patches],
                  score=float(np.sqrt(np.mean(cv**2))/1e-4),
                  training_energy_max=float(abs(train[:, 0]).max()),
                  training_gradient_max=float(abs(train[:, 1:]).max()),
                  training_passed=bool(abs(train).max() <= 1e-4))
    if request.get('extend_geometry_coverage', False):
        report.update(width_factor=width_factor,
            maximum_normalized_geometry_distance=float((ratios/width_factor).max()),
            control_labels_used=False)
    surface.patches = tuple(patches)
    model = OrientationHermiteResidual(surface, units, group, request['envelope_normalization'],
                                      request['envelope_scale'], request['envelope_power'], -4,
                                      request['projection_stop'], request['radial_extent'])
    atomic_json_write(path.with_suffix('.model.json'), model.to_dict(), allow_nan=False)
    atomic_json_write(path, report, allow_nan=False)
    print(json.dumps(report), flush=True)
    return report


def fit_local_patch(x, dx, y, active, n, block, lengths, regularization):
    """The existing native local fit and whole-configuration deletion."""
    from scipy.linalg import cho_solve
    from matrix_kinetics.capture_pes import HermitePatch
    patch = HermitePatch.fit(x[active], y[active, 0], y[active, 1:], dx[active],
                            lengths=lengths, regularization=regularization)
    prediction = np.column_stack(patch.predict(x[active], dx[active]))
    err = y[active]-prediction
    precision = cho_solve(patch.factor, np.eye(len(active)*block), check_finite=False)
    local_error = np.empty_like(err)
    for source in np.unique(active % n):
        rows = np.flatnonzero(active % n == source)
        indices = (rows[:, None]*block + np.arange(block)).ravel()
        deleted = np.linalg.solve(precision[np.ix_(indices, indices)], patch.coefficients[indices])
        local_error[rows] = deleted.reshape(len(rows), block)
    return patch, err, local_error


def run(previous, output, *, execute=False):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual
    case = previous/'h2s_oh'; source = previous/'data/h2s_oh/with_fixed_radial_scans'
    observation = source/'fit_root_followed/endpoints.npz'
    data = np.load(observation); held = data['held']
    train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    if (len(train), len(held)) != (415, 9):
        raise ValueError('frozen H2S construction roles required')
    template_path = case/'selected/selected_parent_field.json'
    template = PairResidualInteraction.from_dict(json.loads(template_path.read_text()))
    saved = np.load(case/'native/radial_angular/training.npz')
    native = json.loads((case/'native/radial_angular/request.json').read_text())
    if native['training_ids'] != data['ids'][train].tolist():
        raise ValueError('construction cache mismatch')
    if native['observations_sha256'] != sha256_file(observation):
        raise ValueError('frozen observation bytes changed')
    groups = template.chart.fragment_atoms
    reference = data['xyz'][train[0]]
    radial_extent = sum(float(np.mean(np.sum((reference[list(g)]-reference[list(g)].mean(0))**2, axis=1)))
                        for g in groups)
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(schema='matrix.vrc.orientation-local-comparison.v1', host=host,
        observations_sha256=sha256_file(observation), parent_sha256=sha256_file(template_path),
        training_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][held].tolist(),
        permutations=native['feature_permutations'], radial_span=native['radial_training_span'],
        radial_width_fractions=native['radial_width_fractions'], angular_widths=native['angular_widths'],
        regularization=1e-10, kernel='gaussian', partition='compact_c2',
        projection_stop=1+sum(map(len, groups)), radial_extent=radial_extent,
        support_rule='geometric farthest cover at half width; include every active training point',
        deletion_rule='remove all symmetry images of one complete QM configuration',
        physical_mean_frozen=True, controls_used_for_selection=False, new_qm=0,
        envelope_normalization=template.residual.envelope_normalization,
        envelope_scale=template.residual.envelope_scale_angstrom,
        envelope_power=template.residual.envelope_power,
        energy_gate=1e-4, gradient_gate=1e-4,
        driver_sha256=sha256_file(__file__))
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('frozen orientation comparison changed')
    atomic_json_write(manifest, settings, allow_nan=False)
    np.savez_compressed(output/'training.npz', q=saved['q'], dq=saved['dq'],
        target=saved['targets'][:, 0].reshape(len(train), -1),
        envelope=template.residual.envelope_operator(saved['q'], saved['dq']))
    if not execute:
        print(json.dumps(dict(prepared=True, executed=False, request=str(manifest))), flush=True)
        return
    tasks = [(str(output), r, a) for r in settings['radial_width_fractions'] for a in settings['angular_widths']]
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        reports = list(pool.map(candidate, tasks))
    admissible = [row for row in reports if row['training_passed']]
    if not admissible:
        atomic_json_write(output/'status.json', dict(completed=True, passed=False,
            reason='no training-admissible local blend; excluded targets not evaluated'))
        return
    selected = min(admissible, key=lambda row: row['score'])
    record = json.loads((output/f"r{selected['radial']:g}_a{selected['angular']:g}.model.json").read_text())
    field = PairResidualInteraction(template.pair, template.chart, OrientationHermiteResidual.from_dict(record))
    atomic_json_write(output/'selected_parent.json', field.to_dict(), allow_nan=False)
    finish(field, data, output, selected)


def finish(field, data, output, selected):
    """Record missing geometric coverage as a failed gate, never extrapolate."""
    from matrix_core import atomic_json_write
    request = json.loads((output/'request.json').read_text())
    geometry_extension = bool(request.get('controls_used_for_geometry_only', False))
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    prediction = np.full((len(data['xyz']), 1+data['frames'].shape[1]), np.nan)
    uncovered = []
    for i in range(len(data['xyz'])):
        try:
            prediction[i] = field.predict_jets(np.ascontiguousarray(data['xyz'][i:i+1]), data['frames'][i:i+1])[0]
        except ValueError as exc:
            if str(exc) != 'query outside local fit coverage':
                raise
            uncovered.append(str(data['ids'][i]))
    truth = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
    error = prediction-truth
    covered_controls = held[np.isfinite(error[held]).all(axis=1)]
    np.savez_compressed(output/'predictions.npz', prediction=prediction, target=truth,
                        ids=data['ids'], held=held, covered=np.isfinite(error).all(axis=1))
    def maximum(rows, columns):
        values = error[rows, columns]
        return float(abs(values).max()) if np.isfinite(values).all() else None
    report = dict(selected=selected, completed=True,
        passed=bool(not uncovered and abs(error).max()<=1e-4),
        training_energy_max=maximum(train, 0), training_gradient_max=maximum(train, slice(1, None)),
        control_energy_max=maximum(held, 0), control_gradient_max=maximum(held, slice(1, None)),
        covered_control_count=len(covered_controls),
        covered_control_energy_max=maximum(covered_controls, 0) if len(covered_controls) else None,
        covered_control_gradient_max=maximum(covered_controls, slice(1, None)) if len(covered_controls) else None,
        uncovered_ids=uncovered, coverage_passed=not uncovered,
        controls_used_to_reselect_or_extend_supports=geometry_extension,
        control_geometries_used_to_extend_supports=geometry_extension,
        control_targets_used_for_fitting_or_selection=False, model_reselected=False,
        potential_id=field.potential_id, released_for_vrc_or_md=False)
    atomic_json_write(output/'status.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--report-existing', action='store_true',
                        help='report a completed selected model; no fits or request changes')
    args = parser.parse_args()
    if args.report_existing:
        host_identity()
        from matrix_kinetics.capture_pair_field import PairResidualInteraction
        field = PairResidualInteraction.from_dict(json.loads((args.output/'selected_parent.json').read_text()))
        rows = [json.loads(p.read_text()) for p in args.output.glob('r*_a*.json') if '.model.' not in p.name]
        selected = min((row for row in rows if row['training_passed']), key=lambda row: row['score'])
        data = np.load(args.previous/'data/h2s_oh/with_fixed_radial_scans/fit_root_followed/endpoints.npz')
        from matrix_core import sha256_file
        request = json.loads((args.output/'request.json').read_text())
        if request['observations_sha256'] != sha256_file(args.previous/'data/h2s_oh/with_fixed_radial_scans/fit_root_followed/endpoints.npz'):
            raise ValueError('frozen observation bytes changed')
        finish(field, data, args.output, selected)
    else:
        run(args.previous.resolve(), args.output.resolve(), execute=args.execute)
