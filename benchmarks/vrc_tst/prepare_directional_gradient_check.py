"""Prepare two rigid-fragment energy/gradient checks, never launch them."""
import argparse
import json
from pathlib import Path
import shutil
import sys


def prepare(source_result, targets, fit_errors, index, output, coordinate_request, step_bohr=.003,
            allow_excluded_validation=False, direction_frames=None,
            axis_cartesian=None, moving_fragment_index=None, resources=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from qualify_rigid_water import verify_host, save
    from matrix_core import CalculationResources, sha256_file
    from matrix_gui.calculation_gateway import prepare_gateway_command
    from matrix_smith.fragment_response import rigid_fragment_tangent_frames
    from matrix_chem import read_oracle_sonic_contract
    from matrix_pyscf import mcpdft_points, lagrange_response, reference_state, reference_stability
    host=verify_host();record=json.loads(source_result.read_text())
    public=json.loads(coordinate_request.read_text());coordinate=Path(public['coordinate_file'])
    contract=read_oracle_sonic_contract(coordinate)
    groups=tuple(tuple(a-1 for a in fragment.atoms) for fragment in contract.primary_topology.fragments)
    central=record['input'];data=np.load(targets);errors=np.load(fit_errors)['errors']
    xyz=np.asarray(central['coordinates_angstrom'],float)
    is_excluded=central['role']=='excluded' or index in data['validation_indices']
    if is_excluded and not allow_excluded_validation:
        raise ValueError('the direction must be selected on training data only')
    if not np.allclose(xyz,data['xyz_angstrom'][index],atol=1.e-12,rtol=0):
        raise ValueError('central immutable record and training index differ')
    if central['operation']!='mcpdft-endpoints' or not np.isfinite(step_bohr) or step_bohr<=0:
        raise ValueError('an endpoint record and a positive finite step are required')
    frame=(rigid_fragment_tangent_frames(xyz[None],groups)[0] if direction_frames is None
           else np.load(direction_frames)[index])
    if (frame.shape!=(errors.shape[1]-1,xyz.size) or not np.all(np.isfinite(frame))):
        raise ValueError('direction frame must match the fitted derivative observations')
    fixed_axis=axis_cartesian is not None
    if fixed_axis:
        axis=np.asarray(axis_cartesian,float)
        if (axis.shape!=(3,) or not np.isfinite(axis).all()
                or type(moving_fragment_index) is not int or not 0<=moving_fragment_index<len(groups)):
            raise ValueError('finite fixed geometric axis and declared moving fragment required')
        selected=np.asarray(groups[moving_fragment_index],int)
    else:
        if moving_fragment_index is not None:raise ValueError('supply the fixed geometric axis')
        residual=(frame.T@errors[index,1:]).reshape(-1,3)
        torques=[np.sum(np.cross(xyz[list(g)]-xyz[list(g)].mean(0),residual[list(g)]),axis=0)for g in groups]
        selected=np.asarray(groups[int(np.argmax([np.linalg.norm(t)for t in torques]))],int)
        axis=torques[int(np.argmax([np.linalg.norm(t)for t in torques]))]
    if np.linalg.norm(axis)<1.e-12:raise ValueError('no nonzero angular residual identified')
    axis/=np.linalg.norm(axis);center=xyz[selected].mean(0)
    velocity=np.cross(axis,(xyz[selected]-center)/.529177210903)
    norm=np.linalg.norm(velocity);velocity/=norm
    full=np.zeros_like(xyz);full[selected]=velocity
    source=source_result.with_name('reference.chk')
    if not source.is_file():raise ValueError('the completed central checkpoint is required')
    jobs=[];seeds={};output.mkdir(parents=True,exist_ok=True)
    for sign,label in [(-1,'minus'),(1,'plus')]:
        displaced=xyz.copy();displaced[selected]=center+Rotation.from_rotvec(axis*sign*step_bohr/norm).apply(xyz[selected]-center)
        job=dict(central,id='directional_'+label,role='directional_validation',coordinates_angstrom=displaced.tolist())
        for key in ('electronic_reference_checkpoint','electronic_reference_sha256'):job.pop(key,None)
        jobs.append(job);target=output/'results'/job['id']/'reference.chk';target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(source,target)
        seeds[str(target.resolve())]=dict(source=str(source.resolve()),source_sha256=sha256_file(source))
    driver=Path(__file__).with_name('acquire_electronic_points.py').resolve()
    implementations=[driver,Path(mcpdft_points.__file__),Path(lagrange_response.__file__),
                     Path(reference_state.__file__),Path(reference_stability.__file__)]
    request=dict(schema='matrix.vrc.electronic-acquisition.v1',host=host['fqdn'],
        implementation_sha256={str(p.resolve()):sha256_file(p)for p in implementations},
        purpose='independent central energy-difference validation of saved analytic endpoint gradients',
        electronic_job_count=2,new_optimizations=0,new_hessians=0,jobs=jobs,
        central_result=str(source_result.resolve()),central_result_sha256=sha256_file(source_result),
        coordinate_file=str(coordinate),coordinate_file_sha256=sha256_file(coordinate),fragment_atoms_zero_based=groups,
        selection_scope=('fixed geometric rotation axis; no fitted-PES point selection'
                         if fixed_axis else ('excluded-point gradient validation only; no point enters fitting'
                         if is_excluded else 'training angular residual only; original excluded configurations unchanged')),
        validation_only=True,original_excluded_indices=data['validation_indices'].tolist(),
        direction_frame_source=None if direction_frames is None else str(direction_frames.resolve()),
        direction_frame_sha256=None if direction_frames is None else sha256_file(direction_frames),
        checkpoint_seed_provenance=seeds,step_bohr=step_bohr,direction_bohr_per_bohr=full.tolist(),
        analytic_directional_derivatives={name:float(np.sum(np.asarray(record['result']['gradient_'+name+'_hartree_per_bohr'])*full))for name in ('pdft','casscf')})
    path=output/'request.json';save(path,request)
    prepared=prepare_gateway_command(protocol='surface.scan.v1',command=(sys.executable,str(driver),str(path.resolve())),
        backend='PySCF MC-PDFT endpoint derivative check',input_path=path,
        resources=resources or CalculationResources(1,4,16.,concurrent_jobs=2),host=host['fqdn'],workdir=output)
    save(output/'launch_plan.json',prepared.launch_plan.to_dict())
    return dict(plan_sha256=prepared.launch_plan.sha256,jobs=2,host=host)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source_result',type=Path);p.add_argument('targets',type=Path);p.add_argument('fit_errors',type=Path);p.add_argument('index',type=int);p.add_argument('output',type=Path);p.add_argument('--coordinate-request',type=Path,required=True)
    p.add_argument('--allow-excluded-validation',action='store_true',help='prepare validation-only energy differences around an excluded point; requires a separate launch approval')
    p.add_argument('--direction-frames',type=Path,help='saved physical directional frames matching the E/G fit')
    a=p.parse_args();print(json.dumps(prepare(a.source_result,a.targets,a.fit_errors,a.index,a.output,a.coordinate_request,allow_excluded_validation=a.allow_excluded_validation,direction_frames=a.direction_frames),indent=2))
