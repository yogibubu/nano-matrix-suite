"""Read-only qualification audit of completed distance-kernel coefficients.

No coefficient solves, fitting, candidate selection or model export occurs.
Posterior targets are inspected to distinguish capacity from selection.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root, name, *, manifest_name='replay_request.json',
        final_relative='validated/final_scan_complete/model.json'):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    case = root/name; saved = case/'demonstrated_procedure'
    request_path = case/manifest_name
    request = json.loads(request_path.read_text())
    source = case/'fit_root_followed/endpoints.npz'
    if sha256_file(source) != request['observations_sha256']:
        raise ValueError('frozen observations changed')
    progress = json.loads((saved/'progress.json').read_text())
    rows = progress['candidates']
    if len(rows) != 192:
        raise ValueError('complete original 192-candidate comparison required')
    model_path = saved/'parent_field.json'
    parent = PairResidualInteraction.from_dict(json.loads(model_path.read_text()))
    data = np.load(source); held = data['held']
    xyz = np.ascontiguousarray(data['xyz'][held]); frames = data['frames'][held]
    target = np.column_stack((data['energies'][held, 0], data['derivatives'][held, 0]))
    if hasattr(parent.pair, 'predict_jets'):
        mean = parent.pair.predict_jets(xyz, frames)
    else:
        e, g, _, _ = parent.pair.evaluate_arrays(xyz)
        mean = np.column_stack((e, np.einsum('nka,na->nk', frames, g.reshape(len(xyz), -1))))
    q, jac = parent.chart.jets(xyz)
    dq = np.einsum('nka,nap->nkp', frames, jac)
    template = parent.residual
    completed = ScanCompletedPairInteraction.from_dict(json.loads(
        (case/final_relative).read_text()))
    scan_change = completed.predict_jets(xyz, frames)-parent.predict_jets(xyz, frames)
    audit = []
    for row in rows:
        coefficient_file = saved/(row['name']+'.npz')
        coefficient = np.load(coefficient_file)['coefficients']
        residual = EnvelopedHermiteResidual(template.points, template.directions, coefficient,
            np.asarray(row['lengths']), row['mixture'], row['envelope_normalization'],
            envelope_power=row['envelope_power'], reflection=template.reflection,
            envelope_scale_angstrom=template.envelope_scale_angstrom,
            envelope_indices=template.envelope_indices, covariance_scale=template.covariance_scale,
            symmetry_permutations=template.symmetry_permutations)
        e, g = residual.predict(q, dq)
        error = mean+np.column_stack((e, g))-target
        audit.append(dict(name=row['name'], training_pass=row['training_pass'],
            original_training_score=row['training_cv'],
            control_energy_max=float(abs(error[:, 0]).max()),
            control_gradient_max=float(abs(error[:, 1:]).max()),
            failed_controls=int(np.any(abs(error)>1e-4, axis=1).sum()),
            all_controls_pass=bool(abs(error).max()<=1e-4),
            coefficient_sha256=sha256_file(coefficient_file)))
    eligible = [r for r in audit if r['training_pass']]
    report = dict(schema='matrix.vrc.saved-distance-capacity-audit.v1', host=host,
        observations_sha256=sha256_file(source), original_model_sha256=sha256_file(model_path),
        original_replay_sha256=sha256_file(request_path),
        driver_sha256=sha256_file(__file__), candidate_count=len(audit),
        training_admissible_count=len(eligible),
        candidates_passing_all_controls=sum(r['all_controls_pass'] for r in audit),
        candidates_passing_training_and_controls=sum(r['all_controls_pass'] for r in eligible),
        fewest_failed_controls_over_training_admissible_candidates=min(r['failed_controls'] for r in eligible),
        lowest_control_maximum_error_over_training_admissible_candidates=min(
            max(r['control_energy_max'], r['control_gradient_max']) for r in eligible),
        selected_scan_completion_control_change_max=float(abs(scan_change).max()),
        diagnostic_only=True, model_selected=False, coefficients_changed=False,
        new_qm=0, energy_gate=1e-4, gradient_gate=1e-4, candidates=audit)
    out = case/'saved_candidate_audit'; out.mkdir(exist_ok=True)
    atomic_json_write(out/'summary.json', report, allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn'))
    args = parser.parse_args(); run(args.root.resolve(), args.name)
