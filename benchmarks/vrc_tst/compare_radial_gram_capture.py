"""Approved native radial/angular comparison after a fixed radial baseline.

Reuses fit_radial_angular_capture.radial_band without altering its grid,
normalization, block deletion, score or coefficient solve. All original
controls and the original validator remain explicit and unchanged.
"""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,source,baseline,output,reference_regression,*,selected_field=None,include_acquired_knots=False,radial_width_fractions=None,expected_control_count=32):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from fit_radial_angular_capture import fit
    from complete_demonstrated_scan_fit import complete
    regression=json.loads(reference_regression.read_text())
    if (regression['potential_id']!='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
            or not regression['sample_accuracy_pass'] or not regression['derivative_identity_checks_pass']):
        raise ValueError('unchanged demonstrated reference must pass before comparison')
    output.mkdir(parents=True,exist_ok=True)
    for name in ('construction.json','complex.xyzin','fit_root_followed'):
        target=output/name
        if not target.exists():target.symlink_to(source/name)
        if target.resolve()!=(source/name).resolve():raise ValueError('input binding changed')
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    if len(data['held'])!=expected_control_count or len(data['xyz'])!=424:raise ValueError('molecular dataset differs from its declared construction/control design')
    request=dict(schema='matrix.vrc.authorized-gram-comparison-inputs.v1',host=host,
        observations_sha256=sha256_file(datafile),baseline_sha256=sha256_file(baseline),
        case_sha256=sha256_file(case),driver_sha256=sha256_file(__file__),
        reference_regression_sha256=sha256_file(reference_regression),
        control_ids=data['ids'][data['held']].tolist(),new_qm_points=0,
        authorization='User explicitly approved the existing FragmentAngularGramChart and its native fitting grid, 2026-12-11')
    if selected_field is not None:
        request.update(protocol='matrix.vrc.authorized-training-gate-selection.v1',
            selected_field_sha256=sha256_file(selected_field),
            authorization='User explicitly approved original training E/G gates before the unchanged native score, 2026-12-11')
    if include_acquired_knots:
        request.update(parent_restriction='257 analytic samples plus acquired radial knots',
            knot_authorization='User explicitly approved adding the acquired knots to the analytic parent restriction')
    manifest=output/'comparison_request.json'
    if manifest.exists() and json.loads(manifest.read_text())!=request:raise ValueError('comparison inputs or implementation changed')
    atomic_json_write(manifest,request,allow_nan=False)
    if selected_field is None:fit(case,output,radial_baseline=baseline,radial_width_fractions=radial_width_fractions)
    else:
        (output/'radial_angular').mkdir(exist_ok=True)
        shutil.copyfile(selected_field,output/'radial_angular/candidate_field.json')
    bindings=json.loads((source/'demonstrated_scan_complete/molecular_bindings.json').read_text())
    radial_request=json.loads((source/'demonstrated_scan_complete/request.json').read_text())
    final=output/'final_scan_complete'
    complete(datafile,output/'radial_angular/candidate_field.json',final,
        tuple(bindings['frame_atoms']),tuple(tuple(g) for g in radial_request['fragment_atoms']),
        [np.array(m) for m in bindings['orthogonal_molecular_images']],include_acquired_knots=include_acquired_knots)
    view=output/'original_validation_view';view.mkdir(exist_ok=True)
    runtime=Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    if not (view/'pair_residual_scan_monotone').exists():(view/'pair_residual_scan_monotone').symlink_to(final)
    (view/'independent_capture').mkdir(exist_ok=True)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    np.savez_compressed(view/'independent_capture/qm_observations.npz',xyz_angstrom=data['xyz'],
        frames=data['frames'],observations=y,held=data['held'],ids=data['ids'])
    reference=Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for name in ('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py'):
        shutil.copyfile(reference/name,view/name)
    with (final/'original_validation.log').open('w') as log:
        status=subprocess.run([sys.executable,str(view/'validate_corrected_pair.py')],cwd=view,
            stdout=log,stderr=subprocess.STDOUT).returncode
    validation=json.loads((final/'validation.json').read_text())
    print(json.dumps(validation),flush=True)
    if status:raise RuntimeError('native Gram comparison rejected by unchanged original validator; checkpoints retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('case','source','baseline','output','reference_regression'):p.add_argument(n,type=Path)
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('case','source','baseline','output','reference_regression')))
