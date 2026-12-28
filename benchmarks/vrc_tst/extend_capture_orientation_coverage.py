"""User-authorized geometric support extension of the selected local field.

No model reselection and no control labels in fitting. Preserve centers,
local kernels, length scales, regularization, symmetry, baseline and gates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(previous, completed, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import LocalHermiteSurface, HermitePatch
    from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual, gram_orientation_points
    from report_orientation_blend import finish
    observation = previous/'data/h2s_oh/with_fixed_radial_scans/fit_root_followed/endpoints.npz'
    source_request = json.loads((completed/'request.json').read_text())
    if source_request['observations_sha256'] != sha256_file(observation):
        raise ValueError('frozen observations changed')
    data = np.load(observation); held = data['held']
    train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    if data['ids'][train].tolist() != source_request['training_ids']:
        raise ValueError('training membership changed')
    source_field = completed/'selected_parent.json'
    original = PairResidualInteraction.from_dict(json.loads(source_field.read_text()))
    old = original.residual
    xyz = np.ascontiguousarray(data['xyz'])
    q, jac = original.chart.jets(xyz)
    dq = np.einsum('nka,nap->nkp', data['frames'], jac)
    p = old.symmetry_permutations
    query = np.concatenate([q[held][:, image] for image in p])
    angular_controls, _ = gram_orientation_points(query, np.empty((len(query), 0, q.shape[1])),
        old.input_scale, old.projection_stop, old.radial_extent)
    distances = np.linalg.norm(angular_controls[:, None]-old.surface.centers[None], axis=2)
    original_ratios = (distances/old.surface.widths[None]).min(1)
    # Reuse the original half-support covering rule. Every excluded geometry
    # and every symmetry image is in the interior, at radius <= 1/2.
    factor = max(1., 2*float(original_ratios.max()))
    widths = old.surface.widths*factor
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(schema='matrix.vrc.authorized-orientation-coverage-extension.v1', host=host,
        authorization='User explicitly requested support coverage of every excluded geometry',
        observations_sha256=sha256_file(observation), original_field_sha256=sha256_file(source_field),
        original_potential_id=original.potential_id, original_request_sha256=sha256_file(completed/'request.json'),
        training_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][held].tolist(),
        controls_used_for_geometry_only=True, controls_used_as_fit_labels=False,
        centers_changed=False, kernels_changed=False, lengths_changed=False,
        regularization_changed=False, model_reselected=False,
        support_rule='one common width factor; retain the original half-support geometric covering rule',
        width_factor=factor, previous_max_nearest_normalized_control_distance=float(original_ratios.max()),
        new_max_nearest_normalized_control_distance=float((original_ratios/factor).max()),
        energy_gate=1e-4, gradient_gate=1e-4, new_qm=0,
        driver_sha256=sha256_file(__file__),
        reporting_owner_sha256=sha256_file(__import__('report_orientation_blend').__file__),
        local_owner_sha256=sha256_file(__import__('matrix_kinetics.capture_local_orientation', fromlist=['__file__']).__file__))
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('frozen coverage extension changed')
    atomic_json_write(manifest, settings, allow_nan=False)
    if (output/'status.json').exists():
        print((output/'status.json').read_text(), flush=True)
        return
    surface = LocalHermiteSurface((), old.surface.centers.copy(), widths, old.surface.weight_kind)
    x = np.concatenate([q[train][:, image]/old.input_scale for image in p])
    dx = np.concatenate([dq[train][:, :, image]/old.input_scale for image in p])
    angular, adx = gram_orientation_points(x*old.input_scale, dx*old.input_scale,
        old.input_scale, old.projection_stop, old.radial_extent)
    weights, _ = surface.partition(angular, adx)
    target = np.column_stack((data['energies'][train, 0], data['derivatives'][train, 0]))
    target -= original.pair.predict_jets(xyz[train], data['frames'][train])
    envelope = old._envelope.envelope_operator(q[train], dq[train])
    e = target[:, 0]/envelope[:, 0, 0]
    g = (target[:, 1:]-envelope[:, 1:, 0]*e[:, None])/envelope[:, 0, 0, None]
    y = np.tile(np.column_stack((e, g)), (len(p), 1))
    patch_dir = output/'patches'; patch_dir.mkdir(exist_ok=True)
    patches = []; memberships = []
    for j, parent in enumerate(old.surface.patches):
        active = np.flatnonzero(weights[:, j] > 0)
        checkpoint = patch_dir/f'{j:04d}.json'
        memberships.append(active.tolist())
        if checkpoint.exists():
            record = json.loads(checkpoint.read_text())
            if record['active_training_records'] != active.tolist():
                raise ValueError('checkpoint training support changed')
            patch = HermitePatch.from_dict(record['patch'])
        else:
            patch = HermitePatch.fit(x[active], y[active, 0], y[active, 1:], dx[active],
                lengths=parent.lengths.copy(), regularization=parent.regularization,
                kernel_kind=parent.kernel_kind)
            atomic_json_write(checkpoint, dict(active_training_records=active.tolist(), patch=patch.to_dict()), allow_nan=False)
        patches.append(patch)
        if (j+1) % 100 == 0:
            print(json.dumps(dict(completed_patches=j+1, total_patches=len(old.surface.patches))), flush=True)
    surface.patches = tuple(patches)
    residual = OrientationHermiteResidual(surface, old.input_scale.copy(), p,
        old.envelope_normalization, old.envelope_scale_angstrom, old.envelope_power,
        old.envelope_feature_power, old.projection_stop, old.radial_extent)
    field = PairResidualInteraction(original.pair, original.chart, residual)
    atomic_json_write(output/'extended_parent.json', field.to_dict(), allow_nan=False)
    atomic_json_write(output/'memberships.json', dict(training_record_order='symmetry-major; frozen training IDs',
        active_training_records_per_patch=memberships), allow_nan=False)
    selected = json.loads((completed/'status.json').read_text())['selected']
    provenance = dict(original_selection=selected, width_factor=factor,
                      local_patch_count=len(patches), model_reselected=False)
    finish(field, data, output, provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'completed', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.previous.resolve(), args.completed.resolve(), args.output.resolve())
