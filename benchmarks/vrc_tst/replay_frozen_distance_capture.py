"""Repeat the demonstrated native distance fit on the current frozen data.

No numerical algorithm is implemented here. Delegate fitting, training
selection, radial completion and validation to their existing owners.
"""
import argparse
import json
from pathlib import Path
from two_molecular_reactions import host_identity


def run(case, source, baseline, proof_validation, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from repeat_demonstrated_capture import fit
    from compare_radial_gram_capture import run as complete_and_validate
    import repeat_demonstrated_capture
    import numpy as np
    proof = json.loads(proof_validation.read_text())
    expected_id = '4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
    if (proof['potential_id'] != expected_id or not proof['sample_accuracy_pass']
            or not proof['derivative_identity_checks_pass'] or proof['validation_count'] != 43):
        raise ValueError('the demonstrated reference must pass on the current runtime')
    datafile = source/'fit_root_followed/endpoints.npz'; data = np.load(datafile)
    output.mkdir(parents=True, exist_ok=True)
    request = dict(schema='matrix.vrc.frozen-native-distance-replay.v1', host=host,
        authorization='Repeat the already authorized successful CH3OH+OH native procedure on the declared current data',
        case_sha256=sha256_file(case), observations_sha256=sha256_file(datafile),
        baseline_sha256=sha256_file(baseline), reference_validation_sha256=sha256_file(proof_validation),
        fitting_owner_sha256=sha256_file(repeat_demonstrated_capture.__file__),
        driver_sha256=sha256_file(__file__), frozen_radial_baseline=True,
        physical_refits=0, new_qm=0, training_count=len(data['xyz'])-len(data['held']),
        control_count=len(data['held']), control_ids=data['ids'][data['held']].tolist(),
        original_distance_grid=True, original_absolute_ridge=True,
        original_complete_configuration_huber_selection=True, controls_used_for_selection=False)
    manifest = output/'replay_request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != request:
        raise ValueError('frozen distance replay changed')
    atomic_json_write(manifest, request, allow_nan=False)
    for name in ('construction.json', 'complex.xyzin', 'fit_root_followed'):
        target = output/name
        if not target.exists():
            target.symlink_to(source/name)
        if target.resolve() != (source/name).resolve():
            raise ValueError('frozen molecular input binding changed')
    proof_path = output/'reference_proof.json'
    atomic_json_write(proof_path, dict(passed=True, potential_id=expected_id,
        complete_reference_validation_sha256=sha256_file(proof_validation)), allow_nan=False)
    parent = output/'demonstrated_procedure/parent_field.json'
    if not parent.exists():
        fit(case, output, proof_path, radial_baseline=baseline)
    else:
        old = json.loads((output/'demonstrated_procedure/request.json').read_text())
        if old['source_sha256'] != sha256_file(datafile) or old['radial_baseline_sha256'] != sha256_file(baseline):
            raise ValueError('completed native coefficients belong to different data or baseline')
    try:
        complete_and_validate(case, source, baseline, output/'validated', proof_validation,
            selected_field=parent, include_acquired_knots=True, expected_control_count=len(data['held']))
        status = dict(completed=True, passed=True)
    except RuntimeError as exc:
        status = dict(completed=True, passed=False, error=str(exc))
    atomic_json_write(output/'status.json', status, allow_nan=False)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'source', 'baseline', 'proof_validation', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ('case', 'source', 'baseline', 'proof_validation', 'output')))
