"""Fit acquired radial paths before the intermediate molecular configurations.

Reuses the demonstrated ScanCurve/ScanPatch constructor and the unchanged
finite Hermite search. No electronic calls or observation-role changes.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(case_path,source,physical_source,output,proof):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from complete_demonstrated_scan_fit import complete
    from repeat_demonstrated_capture import fit
    output.mkdir(parents=True,exist_ok=True)
    for name in ('construction.json','complex.xyzin','fit_root_followed'):
        target=output/name
        if not target.exists():target.symlink_to(source/name)
        if target.resolve()!=(source/name).resolve():raise ValueError('input binding changed')
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    bindings=json.loads((source/'demonstrated_scan_complete/molecular_bindings.json').read_text())
    frame=tuple(bindings['frame_atoms']);groups=tuple(tuple(g) for g in json.loads((source/'demonstrated_scan_complete/request.json').read_text())['fragment_atoms'])
    operations=[np.asarray(m) for m in bindings['orthogonal_molecular_images']]
    parent_record=json.loads((physical_source/'demonstrated_procedure/parent_field.json').read_text())
    parent_record['residual']['coefficients']=[0.]*len(parent_record['residual']['coefficients'])
    physical=output/'physical_parent.json';atomic_json_write(physical,parent_record,allow_nan=False)
    baseline=output/'radial_baseline'
    radial=complete(datafile,physical,baseline,frame,groups,operations)
    request=json.loads((baseline/'request.json').read_text())
    radial_indices=np.unique(np.concatenate(request['training_lines']))
    if np.intersect1d(radial_indices,data['held']).size:raise ValueError('excluded point entered radial fitting')
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    error=abs(radial.predict_jets(data['xyz'][radial_indices],data['frames'][radial_indices])-y[radial_indices])
    if error.max()>1.e-4:raise ValueError('radial baseline does not retain the acquired radial jets')
    stage=dict(schema='matrix.vrc.radial-first-stage.v1',host=host,
        observations_sha256=sha256_file(datafile),physical_source_sha256=sha256_file(physical_source/'demonstrated_procedure/parent_field.json'),
        radial_model_sha256=sha256_file(baseline/'model.json'),
        radial_indices=radial_indices.tolist(),radial_source_ids=data['ids'][radial_indices].tolist(),
        radial_energy_max=float(error[:,0].max()),radial_gradient_max=float(error[:,1:].max()),
        original_control_ids=data['ids'][data['held']].tolist(),controls_unchanged=True,new_qm_points=0,
        intermediate_stage='same demonstrated finite Hermite family on deviations from the frozen radial baseline')
    atomic_json_write(output/'radial_stage.json',stage,allow_nan=False)
    fit(case_path,output,proof,pivot_centers=True,radial_baseline=baseline/'model.json')
    final=output/'final_scan_complete'
    complete(datafile,output/'demonstrated_procedure/parent_field.json',final,frame,groups,operations)
    # Execute the demonstrated validator verbatim, with a data-key adapter.
    view=output/'original_validation_view';view.mkdir(exist_ok=True)
    runtime=Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    if not (view/'pair_residual_scan_monotone').exists():(view/'pair_residual_scan_monotone').symlink_to(final)
    (view/'independent_capture').mkdir(exist_ok=True)
    np.savez_compressed(view/'independent_capture/qm_observations.npz',xyz_angstrom=data['xyz'],
        frames=data['frames'],observations=y,held=data['held'],ids=data['ids'])
    reference=Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for name in ('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py'):
        shutil.copyfile(reference/name,view/name)
    with (final/'original_validation.log').open('w') as log:
        result=subprocess.run([sys.executable,str(view/'validate_corrected_pair.py')],cwd=view,
                              stdout=log,stderr=subprocess.STDOUT)
    if (final/'validation.json').exists():print((final/'validation.json').read_text(),flush=True)
    if result.returncode:raise RuntimeError('radial-first fit rejected by the unchanged validator; checkpoints retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('case','source','physical_source','output','proof'):p.add_argument(n,type=Path)
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('case','source','physical_source','output','proof')))
