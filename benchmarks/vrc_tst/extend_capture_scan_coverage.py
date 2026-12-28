"""Extend the faithful radial completion's support; retain all fit gates."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from two_molecular_reactions import host_identity


def extend_parent_restrictions(field, geometries, groups):
    """Evaluate the saved parent on the newly exposed radial restriction.

    Retain every existing restriction knot and its jet. Append 256 analytic
    samples per exposed end, using the same scalar parent and native rigid
    tangent owner; these are not additional electronic observations.
    """
    from dataclasses import replace
    from matrix_kinetics.capture_scan_patch import ScanCurve, ScanCompletedPairInteraction
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames
    patches, reports = [], []
    for patch in field.patches:
        chart = patch.chart
        query = chart.features(geometries)
        old = patch.parent.to_dict()
        knots = np.array(old['radii'])
        extra = []
        if query[:, 0].min() < knots[0]:
            extra.extend(np.linspace(query[:, 0].min(), knots[0], 257)[:-1])
        if query[:, 0].max() > knots[-1]:
            extra.extend(np.linspace(knots[-1], query[:, 0].max(), 257)[1:])
        if not extra:
            patches.append(patch)
            reports.append(dict(added_analytic_samples=0))
            continue
        radii = np.asarray(extra)
        ref = geometries[patch.training_indices[0]]
        o, a, p = chart.frame_atoms
        u = ref[a]-ref[o]; u = u/np.linalg.norm(u)
        v = ref[p]-ref[o]; v = v-u*(v@u); v = v/np.linalg.norm(v)
        basis = np.stack((u, v, np.cross(u, v)))
        signs = np.asarray(chart.reflection)
        partner = list(chart.partner_atoms)
        xyz = np.repeat(ref[None], len(radii), axis=0)
        xyz[:, partner[0]] = ref[o]+((chart.origin+radii[:, None]*chart.position_axes[:, 0])*signs)@basis
        bond = np.linalg.norm(ref[partner[1]]-ref[partner[0]])
        xyz[:, partner[1]] = xyz[:, partner[0]]+bond*(chart.direction*signs)@basis
        q, jac = chart.jets(xyz)
        if (np.max(abs(q[:, 0]-radii)) > 1e-10 or np.max(abs(q[:, 1:])) > 1e-10):
            raise ValueError('extended analytic ray does not match the saved scan chart')
        frames = relative_rigid_fragment_tangent_frames(xyz, groups)
        mean = field.parent.predict_jets(xyz, frames)
        local = np.linalg.solve(np.einsum('nka,nap->nkp', frames, jac), mean[:, 1:, None])[:, :, 0]
        all_r = np.r_[knots, radii]; order = np.argsort(all_r)
        record = dict(old, radii=all_r[order].tolist(),
            energies=np.r_[old['energies'], mean[:, 0]][order].tolist(),
            radial=np.r_[old['radial'], local[:, 0]][order].tolist(),
            angular=np.concatenate((old['angular'], local[:, 1:]))[order].tolist())
        restriction = ScanCurve.from_dict(record)
        old_q = np.c_[knots, np.zeros((len(knots), local.shape[1]-1))]
        old_e, old_g = restriction.jets(old_q)
        expected_g = np.c_[old['radial'], old['angular']]
        if max(abs(old_e-np.array(old['energies'])).max(), abs(old_g-expected_g).max()) > 1e-10:
            raise ValueError('extending the restriction lost an old radial jet')
        patches.append(replace(patch, parent=restriction))
        reports.append(dict(added_analytic_samples=len(radii),
            interval_before=[float(knots[0]), float(knots[-1])],
            interval_after=[float(all_r.min()), float(all_r.max())],
            old_knots_and_jets_preserved=True))
    return ScanCompletedPairInteraction(field.parent, tuple(patches)), reports


def run(previous, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction, extend_scan_patch_supports
    name = previous.name
    datafile = previous/'fit_root_followed/endpoints.npz'
    data = np.load(datafile)
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    frozen_path = previous/'faithful_transfer_request.json'
    frozen = json.loads(frozen_path.read_text())
    if (sha256_file(datafile) != frozen['observations_sha256']
            or data['ids'][train].tolist() != frozen['training_ids']
            or data['ids'][held].tolist() != frozen['control_ids']):
        raise ValueError('frozen observations or roles changed')
    original_model = previous/'qualification/final_scan_complete/model.json'
    original = ScanCompletedPairInteraction.from_dict(json.loads(original_model.read_text()))
    field, coverage = extend_scan_patch_supports(original, data['xyz'])
    construction = json.loads((previous/'construction.json').read_text())
    groups = tuple(tuple(a-1 for a in group) for group in construction['fragment_atoms'])
    field, restrictions = extend_parent_restrictions(field, data['xyz'], groups)
    output.mkdir(parents=True, exist_ok=True)
    request = dict(schema='matrix.vrc.authorized-scan-coverage-extension.v1', host=host,
        authorization='User requested extension of scan supports using existing points with unchanged controls and thresholds',
        observations_sha256=sha256_file(datafile), source_model_sha256=sha256_file(original_model),
        source_request_sha256=sha256_file(frozen_path),
        driver_sha256=sha256_file(__file__),
        owner_sha256=sha256_file(sys.modules[extend_scan_patch_supports.__module__].__file__),
        training_ids=data['ids'][train].tolist(), control_ids=data['ids'][held].tolist(),
        rule='one common angular/radial width factor; half-support geometric coverage',
        control_geometries_used=True, control_targets_used_for_fit_or_selection=False,
        analytic_parent_restriction='retain old knots/jets; append 256 analytic samples per exposed end',
        energy_gate=1e-4, gradient_gate=1e-4, new_electronic_points=0)
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != request:
        raise ValueError('coverage-extension inputs changed')
    atomic_json_write(manifest, request, allow_nan=False)
    atomic_json_write(output/'coverage.json', coverage, allow_nan=False)
    atomic_json_write(output/'analytic_restrictions.json', dict(patches=restrictions,
        new_electronic_points=0, electronic_curves_changed=False), allow_nan=False)
    atomic_json_write(output/'model.json', field.to_dict(), allow_nan=False)
    original_records = original.to_dict(); extended_records = field.to_dict()
    # Restrict the numerical change to the authorized support extension.
    for old, new in zip(original_records['patches'], extended_records['patches']):
        for key in ('support', 'transition_width', 'parent'):
            new[key] = old[key]
    if original_records != extended_records:
        raise ValueError('a field component other than support was modified')
    y = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
    prediction = field.predict_jets(data['xyz'], data['frames'])
    error = prediction-y
    np.savez_compressed(output/'predictions.npz', prediction=prediction, error=error,
                        ids=data['ids'], held=held)
    # Extrapolation is recorded explicitly; support coverage is not validation.
    outside = []
    for patch in field.patches:
        q = patch.chart.features(data['xyz'])
        knots = patch.electronic.record['radii']
        outside.append((q[:, 0] < knots[0]) | (q[:, 0] > knots[-1]))
    report = dict(case=name, width_factor=coverage['width_factor'],
        training_count=len(train), validation_count=len(held),
        covered_count=int(np.count_nonzero(coverage['extended_active_patch_count'])),
        training_E=float(abs(error[train, 0]).max()), training_G=float(abs(error[train, 1:]).max()),
        validation_E=float(abs(error[held, 0]).max()), validation_G=float(abs(error[held, 1:]).max()),
        sample_accuracy_pass=bool(abs(error).max() <= 1e-4),
        controls_outside_every_acquired_radial_interval=int(np.asarray(outside)[:, held].all(0).sum()),
        production_capture_authorized=False, new_electronic_points=0)
    atomic_json_write(output/'report.json', report, allow_nan=False)
    view = output/'original_validation_view'; view.mkdir(exist_ok=True)
    runtime = Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    for label, target in (('pair_runtime', runtime), ('pair_residual_scan_monotone', output)):
        path = view/label
        if not path.exists():path.symlink_to(target)
    (view/'independent_capture').mkdir(exist_ok=True)
    np.savez_compressed(view/'independent_capture/qm_observations.npz',
        xyz_angstrom=data['xyz'], frames=data['frames'], observations=y, held=held, ids=data['ids'])
    reference = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for label in ('correct_pair_residual.py', 'complete_pair_scans.py', 'validate_corrected_pair.py'):
        shutil.copyfile(reference/label, view/label)
    with (output/'original_validation.log').open('w') as log:
        status = subprocess.run([sys.executable, str(view/'validate_corrected_pair.py')],
            cwd=view, stdout=log, stderr=subprocess.STDOUT).returncode
    print(json.dumps(dict(**report, validator_returncode=status)), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); run(args.previous.resolve(), args.output.resolve())
