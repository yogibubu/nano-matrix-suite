"""Resume the complete demonstrated atomic-field/distance-kernel chain.

This is an orchestration adapter, not a new fit. Original atomic checkpoints
are checked against the reconstructed parameterization before reuse. Cached
kernel coefficients are reused only when observations and their roles match.
The previously approved acquired-knot repair is retained in scan completion.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from two_molecular_reactions import host_identity


def run(name, output_root, proof):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_fit import PairFitParameterization
    from repeat_demonstrated_capture import fit
    from compare_radial_gram_capture import run as complete_and_validate

    archive = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')
    original = archive/name/'with_fixed_radial_scans'
    source = (Path('/Users/vincenzobarone/CodexRuns/bane-denser-construction-20261211')/
              'data'/name/'with_fixed_radial_scans') if name == 'h2s_oh' else original
    case = archive/(name+'.json')
    old = original/'demonstrated_procedure'
    data = np.load(source/'fit_root_followed/endpoints.npz')
    train = np.setdiff1d(np.arange(len(data['xyz'])), data['held'])
    expected = (415, 9) if name == 'h2s_oh' else (392, 32)
    if (len(train), len(data['held'])) != expected:
        raise ValueError('construction/control roles differ from the approved design')
    old_request = json.loads((old/'request.json').read_text())
    if sha256_file(original/'fit_root_followed/endpoints.npz') != old_request['source_sha256']:
        raise ValueError('original checkpoint observations changed')
    if not set(old_request['training_ids']).issubset(set(data['ids'][train].tolist())):
        raise ValueError('an old construction target is no longer construction')
    root = output_root/name
    root.mkdir(parents=True, exist_ok=True)
    for item in ('construction.json', 'complex.xyzin'):
        target = root/item
        if not target.exists():
            target.symlink_to(source/item)
        if target.resolve() != (source/item).resolve():
            raise ValueError('source binding changed')
    # The role-adjusted packet contains only observations. The fitter also
    # reads its original grouped initialization before the resume checkpoint.
    packet = root/'fit_root_followed'
    if packet.is_symlink():
        if packet.resolve() != (source/'fit_root_followed').resolve():
            raise ValueError('source binding changed')
        packet.unlink()
    packet.mkdir(exist_ok=True)
    for label, saved_path in (
            ('endpoints.npz', source/'fit_root_followed/endpoints.npz'),
            ('grouped', original/'fit_root_followed/grouped')):
        target = packet/label
        if not saved_path.exists():
            raise FileNotFoundError(saved_path)
        if not target.exists():
            target.symlink_to(saved_path)
        if target.resolve() != saved_path.resolve():
            raise ValueError('original initializer or observations changed')

    construction = json.loads((source/'construction.json').read_text())
    case_record = json.loads(case.read_text())
    groups = [np.array(g)-1 for g in construction['fragment_atoms']]
    oracle = read_oracle_sonic_contract(source/'complex.xyzin')
    smith = read_gic_definition_from_xyzin(source/'complex.xyzin')
    seed, old_parameters, _, _ = automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom), groups, oracle.primary_topology,
        construction['electronic_pivot_seeds'],
        [f['charge'] for f in case_record['fragments']],
        radial_centers='atoms', radial_form='exppe')
    origins = np.eye(len(seed.model.atoms))
    for i, recipe in enumerate(seed.recipes):
        origins[len(seed.atoms)+i] = np.eye(len(seed.model.atoms))[int(recipe['origin'])]
    parameters = PairFitParameterization(seed.model, old_parameters.charge_groups,
        independent_groups=True, pivot_origin_weights=origins)
    out = root/'demonstrated_procedure'
    out.mkdir(exist_ok=True)
    recovery = []
    same_roles = (old_request['source_sha256'] == sha256_file(source/'fit_root_followed/endpoints.npz')
                  and old_request['training_ids'] == data['ids'][train].tolist()
                  and old_request['control_ids'] == data['ids'][data['held']].tolist())
    for attempt in range(2):
        report_path = old/f'physical{attempt}.json'
        report = json.loads(report_path.read_text())
        recovered = MappedExpPEGaussianModel(seed.atoms, seed.recipes,
                                             parameters.build(np.array(report['parameters'])))
        saved = json.loads((old/f'physical{attempt}_field.json').read_text())
        if recovered.to_dict() != saved:
            raise ValueError('atomic physical parameterization does not reconstruct the saved model')
        recovery.append(dict(attempt=attempt, report_sha256=sha256_file(report_path),
            model_sha256=sha256_file(old/f'physical{attempt}_field.json'),
            parameter_count=len(report['parameters']), exact_model_reconstruction=True))
        if same_roles:
            if not (out/report_path.name).exists():
                shutil.copyfile(report_path, out/report_path.name)
        else:
            checkpoint = out/f'physical{attempt}_checkpoint.json'
            if not checkpoint.exists():
                atomic_json_write(checkpoint, dict(parameters=report['parameters'],
                    source_checkpoint=str(report_path), source_sha256=sha256_file(report_path)),
                    allow_nan=False)
    if same_roles:
        for path in old.glob('p*.*'):
            if path.name.startswith('physical') or path.suffix not in ('.npz', '.json'):
                continue
            if path.name.startswith('p') and '_l' in path.name and not (out/path.name).exists():
                shutil.copyfile(path, out/path.name)
    manifest = dict(schema='matrix.vrc.faithful-reference-transfer.v1', host=host,
        observations_sha256=sha256_file(source/'fit_root_followed/endpoints.npz'),
        training_ids=data['ids'][train].tolist(), control_ids=data['ids'][data['held']].tolist(),
        reference_proof_sha256=sha256_file(proof), atomic_checkpoint_recovery=recovery,
        native_coefficients_reused=same_roles, physical_max_nfev_per_start=500,
        radial_centers='atoms', kernel_mean='unmodified physical field',
        kernel_coordinates='complete raw interfragment distance vector',
        scan_completion_order='after native kernel', acquired_knot_repair_retained=True,
        controls_used_for_selection=False, new_electronic_points=0)
    manifest_path = root/'faithful_transfer_request.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('faithful-transfer inputs changed')
    atomic_json_write(manifest_path, manifest, allow_nan=False)
    print(json.dumps(dict(stage='verified_checkpoint_bindings', **manifest)), flush=True)
    fit(case, root, proof, pivot_centers=False, radial_baseline=None)
    if same_roles:
        previous = json.loads((old/'parent_field.json').read_text())
        current = json.loads((out/'parent_field.json').read_text())
        if previous != current:
            raise ValueError('cached native parent was not reconstructed exactly')
    parent = out/'parent_field.json'
    regression = proof.parent/'pair_residual_scan_monotone/validation.json'
    complete_and_validate(case, source, parent, root/'qualification', regression,
        selected_field=parent, include_acquired_knots=True,
        expected_control_count=expected[1])


def audit(output_root):
    """Record where the unchanged completion acts; do not refit or select."""
    host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        root = output_root/name
        datafile = root/'fit_root_followed/endpoints.npz'
        data = np.load(datafile)
        model = root/'qualification/final_scan_complete/model.json'
        field = ScanCompletedPairInteraction.from_dict(json.loads(model.read_text()))
        x, frames, held = data['xyz'], data['frames'], data['held']
        y = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
        parent = field.parent.predict_jets(x[held], frames[held])
        final = field.predict_jets(x[held], frames[held])
        active = np.zeros(len(held), int)
        for patch in field.patches:
            q = patch.chart.features(x[held])
            lo, hi = patch.electronic.record['radii'][0], patch.electronic.record['radii'][-1]
            active += ((q[:, 0] > lo-patch.transition_width)
                       & (q[:, 0] < hi+patch.transition_width)
                       & (np.linalg.norm(q[:, 1:], axis=1) < patch.support))
        rows = [dict(index=int(i), id=str(data['ids'][i]), active_scan_patches=int(active[j]),
                     parent_errors=(parent[j]-y[i]).tolist(),
                     final_errors=(final[j]-y[i]).tolist(),
                     scan_correction=(final[j]-parent[j]).tolist())
                for j, i in enumerate(held)]
        report = dict(schema='matrix.vrc.faithful-transfer-read-only-audit.v1',
            model_sha256=sha256_file(model), observations_sha256=sha256_file(datafile),
            controls=rows, controls_reached_by_scan_completion=int(np.count_nonzero(active)),
            max_control_scan_correction=float(abs(final-parent).max()),
            coefficient_fit_performed=False, candidate_selection_performed=False,
            control_roles_changed=False, new_electronic_points=0)
        atomic_json_write(root/'completion_coverage_audit.json', report, allow_nan=False)
        print(json.dumps(dict(case=name, controls_reached=report['controls_reached_by_scan_completion'],
                              max_correction=report['max_control_scan_correction'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn'))
    parser.add_argument('output_root', type=Path)
    parser.add_argument('reference_proof', type=Path)
    args = parser.parse_args()
    run(args.name, args.output_root.resolve(), args.reference_proof.resolve())
