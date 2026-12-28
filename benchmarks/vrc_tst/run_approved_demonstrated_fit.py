"""Run the demonstrated fitter, scan completion and original validator.

Only molecular input bindings and an NPZ key adapter surround the existing
scientific procedure. The original validator is copied and executed verbatim.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(case_path,root,reference,proof_path,generic_reference,*,pivot_centers=False,radial_form='exppe'):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import FragmentBodyChart
    from repeat_demonstrated_capture import fit
    from complete_demonstrated_scan_fit import complete
    verified=json.loads(generic_reference.read_text())
    if verified['potential_id']!='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6' or not verified['sample_accuracy_pass']:
        raise ValueError('generic bindings must reproduce the successful reference first')
    fit(case_path,root,reference_proof=proof_path,pivot_centers=pivot_centers,radial_form=radial_form)
    c=json.loads((root/'construction.json').read_text());case=json.loads(case_path.read_text())
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    x,frames=data['xyz'],data['frames'];groups=tuple(tuple(a-1 for a in g) for g in c['fragment_atoms'])
    origin=case['reference_atoms_zero_based'][0];target,partner=groups
    oracle=read_oracle_sonic_contract(root/'complex.xyzin')
    neighbors=[b-1 if a-1==origin else a-1 for a,b in oracle.primary_topology.bonds if origin in (a-1,b-1)]
    neighbors=[i for i in neighbors if i in target]
    reference_x=x[0]
    axis=min(neighbors,key=lambda i:(c['atoms'][i]=='H',float(np.linalg.norm(reference_x[i]-reference_x[origin])),i))
    u=reference_x[axis]-reference_x[origin]
    candidates=[i for i in target if i not in (origin,axis)
        and np.linalg.norm(np.cross(u,reference_x[i]-reference_x[origin]))>1.e-6]
    plane=min(candidates,key=lambda i:(i not in neighbors,float(np.linalg.norm(reference_x[i]-reference_x[origin])),i))
    frame=(int(origin),int(axis),int(plane))
    parent_path=root/'demonstrated_procedure/parent_field.json'
    parent=PairResidualInteraction.from_dict(json.loads(parent_path.read_text()))
    current={tuple(sorted(p)):i for i,p in enumerate(parent.chart.pairs)}
    a_to_current=[current[tuple(sorted((a,b)))] for a in target for b in partner]
    current_to_a={j:i for i,j in enumerate(a_to_current)}
    permutations=tuple(tuple(current_to_a[p[j]] for j in a_to_current)
                       for p in parent.residual.symmetry_permutations)
    nb=len(partner)
    if any(p[j]%nb!=j for p in permutations for j in range(nb)):
        raise ValueError('the demonstrated partner-label binding must remain fixed')
    matrices=FragmentBodyChart(groups,frame).symmetry_matrices(reference_x,permutations)
    operations=[m[:3,:3] for m in matrices]
    operations.sort(key=lambda m:(not np.allclose(m,np.eye(3),atol=1.e-12,rtol=0),tuple(np.round(m,12).ravel())))
    output=root/'demonstrated_scan_complete'
    complete(source,parent_path,output,frame,groups,operations)
    # Bind the original validator to the new observations without altering one
    # numerical line, derivative step, normalization or acceptance threshold.
    view=root/'original_validation_view';view.mkdir(exist_ok=True)
    runtime=Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime,target_is_directory=True)
    if not (view/'pair_residual_scan_monotone').exists():(view/'pair_residual_scan_monotone').symlink_to(output,target_is_directory=True)
    (view/'independent_capture').mkdir(exist_ok=True)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    np.savez_compressed(view/'independent_capture/qm_observations.npz',xyz_angstrom=x,frames=frames,
                        observations=y,held=data['held'],ids=data['ids'])
    for name in ('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py'):
        shutil.copyfile(reference/name,view/name)
    manifest=dict(schema='matrix.vrc.demonstrated-molecular-bindings.v1',
        source_sha256=sha256_file(source),parent_sha256=sha256_file(parent_path),
        adapter_observations_sha256=sha256_file(view/'independent_capture/qm_observations.npz'),
        producer_sha256={str(p):sha256_file(p) for p in (Path(__file__),Path(sys.modules[fit.__module__].__file__),
            Path(sys.modules[complete.__module__].__file__))},
        original_validator_sha256=sha256_file(reference/'validate_corrected_pair.py'),
        frame_atoms=list(frame),orthogonal_molecular_images=[m.tolist() for m in operations],
        source_controls_unchanged=True,reference_programs_are_verbatim=True,
        reference_programs_role='unchanged scientific reference and validator; molecular production uses the listed input-binding drivers')
    atomic_json_write(output/'molecular_bindings.json',manifest,allow_nan=False)
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with (output/'original_validation.log').open('w') as log:
        result=subprocess.run([sys.executable,str(view/'validate_corrected_pair.py')],cwd=view,env=environment,
                              stdout=log,stderr=subprocess.STDOUT)
    validation=output/'validation.json'
    if validation.exists():print(validation.read_text(),flush=True)
    if result.returncode:raise RuntimeError('the unchanged original validator rejected the molecular fit; no procedure changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','root','reference','proof','generic_reference'):p.add_argument(name,type=Path)
    p.add_argument('--pivot-centers',action='store_true')
    p.add_argument('--radial-form',choices=('exppe','double-exponential'),default='exppe')
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('case','root','reference','proof','generic_reference')),pivot_centers=a.pivot_centers,radial_form=a.radial_form)
