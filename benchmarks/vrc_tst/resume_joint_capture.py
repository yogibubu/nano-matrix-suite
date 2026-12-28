"""Resume an unchanged reduced capture problem in exact joint coordinates."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(parent,root,case,candidate,inspect_only=False,additional_iterations=0,direct_fit=False,acceptance=None,checkpoint_native_bounds=False,smoothing_iterations_used=0,resume_smoothing=False,block_checkpoint_coordinates=False,common_coordinate_unit=False):
    host=host_identity()
    if common_coordinate_unit and not block_checkpoint_coordinates:
        raise ValueError('common coordinate unit requires the approved block map')
    if block_checkpoint_coordinates and not (checkpoint_native_bounds and direct_fit):
        raise ValueError('block checkpoint map requires the approved direct native-bound path')
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics import capture_joint_preconditioning as owner
    from matrix_kinetics import capture_constrained_global as constraint_owner
    from matrix_kinetics.capture_joint_preconditioning import phase_one_joint,smooth_joint,joint_data_map,phase_one_checkpoint,smooth_checkpoint
    name=candidate;old=parent/case/name;out=root/case/name
    metadata_path=old/'problem_manifest.json'
    if metadata_path.exists():
        metadata=json.loads(metadata_path.read_text())
        if sha256_file(old/'problem.npz')!=metadata['problem_sha256'] or sha256_file(old/'rank_reduction.json')!=metadata['rank_reduction_sha256']:
            raise ValueError('saved problem fingerprint mismatch')
    else:
        metadata_path=parent/case/'request.json'
        metadata=json.loads(metadata_path.read_text())
    reduction=json.loads((old/'rank_reduction.json').read_text())
    if additional_iterations<0:raise ValueError('additional budget must be nonnegative')
    smoothing_total_cap=int(metadata.get('smoothing_maxiter',metadata['maxiter']))
    total_cap=int(metadata['maxiter'])+additional_iterations
    physical_count=int(reduction['physical_terms'])
    problem=old/'problem.npz';a=np.load(problem)
    if resume_smoothing:
        if not direct_fit or not checkpoint_native_bounds:
            raise ValueError('smoothing restart requires the approved direct native-bound coordinate path')
        previous=json.loads((old/'request.json').read_text())
        checkpoint=old/'smoothing_checkpoint.npz';progress=json.loads((old/'smoothing_progress.json').read_text())
        used=int(previous['smoothing_iterations_used'])+int(progress['iteration'])
        if (old/'smoothing.json').exists():
            used=max(used,int(json.loads((old/'smoothing.json').read_text())['iterations_including_prior_checkpoint']))
        if smoothing_iterations_used not in (0,used):raise ValueError('restart iteration count disagrees with saved provenance')
        smoothing_iterations_used=used
        completed=int(previous['completed_feasibility_iterations'])
        coefficients=np.load(checkpoint)['x']
        initial=np.r_[float(abs(a['data_matrix']@coefficients-a['target']).max()),coefficients]
        if acceptance is None or sha256_file(acceptance)!=previous['acceptance_sha256']:
            raise ValueError('smoothing restart must preserve its acceptance policy')
    else:
        checkpoint=old/'phase_one_checkpoint.npz';progress=json.loads((old/'phase_one_progress.json').read_text())
        completed=int(progress.get('total_iteration',progress['iteration']))
        initial=np.load(checkpoint)['x']
    remaining=total_cap-completed
    if not 0<=smoothing_iterations_used<smoothing_total_cap:raise ValueError('no authorized smoothing budget remains')
    smoothing_cap=smoothing_total_cap-smoothing_iterations_used
    policy=json.loads(acceptance.read_text()) if acceptance is not None else None
    if policy is not None and policy['energy_max_error_hartree']!=policy['projected_gradient_max_error_hartree_per_bohr']:
        raise ValueError('common slack requires equal numeric energy and gradient gates')
    accuracy_limit=1. if policy is None else float(policy['energy_max_error_hartree'])/float(policy['observation_normalization_unit'])
    shape_relaxation=0. if policy is None else float(policy['radial_derivative_slack_hartree_per_angstrom'])/float(policy['observation_normalization_unit'])
    if not 0<=physical_count<len(initial)-1 or a['data_matrix'].shape[1]!=len(initial)-1:
        raise ValueError('incompatible problem dimensions and physical metadata')
    if inspect_only:
        print(json.dumps(dict(case=case,candidate=candidate,physical_count=physical_count,
            data_rows=a['data_matrix'].shape[0],variables=a['data_matrix'].shape[1],
            completed_iterations=completed,remaining_iterations=remaining,
            smoothing_iterations_used=smoothing_iterations_used,smoothing_iterations_remaining=smoothing_cap,no_coefficient_solve=True)),flush=True)
        return
    if remaining<=0 and not direct_fit:raise ValueError('original feasibility budget exhausted')
    out.mkdir(parents=True,exist_ok=True)
    request=dict(schema='matrix.capture.joint-coordinate-continuation.v1',host=host,
        direct_constrained_fit=direct_fit,auxiliary_slack_optimization_skipped=direct_fit,
        checkpoint_native_bounds=checkpoint_native_bounds,coordinate_correction_authorized=checkpoint_native_bounds,
        resumed_smoothing_checkpoint=resume_smoothing,block_checkpoint_coordinates=block_checkpoint_coordinates,
        common_coordinate_unit=common_coordinate_unit,
        case=case,candidate=candidate,physical_count=physical_count,parent_request_sha256=sha256_file(metadata_path),problem_sha256=sha256_file(problem),
        checkpoint_sha256=sha256_file(checkpoint),driver_sha256=sha256_file(__file__),owner_sha256=sha256_file(owner.__file__),
        constraint_owner_sha256=sha256_file(constraint_owner.__file__),
        completed_feasibility_iterations=completed,remaining_feasibility_iterations=remaining,
        total_feasibility_cap=total_cap,smoothing_cap=smoothing_cap,
        smoothing_total_cap=smoothing_total_cap,smoothing_iterations_used=smoothing_iterations_used,authorized_additional_feasibility_iterations=additional_iterations,independent_terms=len(initial)-1,new_qm=0,
        objectives_unchanged=True,acceptance=policy,acceptance_sha256=sha256_file(acceptance) if acceptance is not None else None,
        accuracy_tubes_unchanged=policy is None,shape_constraints_unchanged=policy is None,
        starting_accuracy_slack=float(initial[0]),starting_actual_normalized_error=float(abs(a['data_matrix']@initial[1:]-a['target']).max()),
        authorization='User explicitly requested further condition improvement, then error improvement')
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('continuation fingerprint changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    for key in ('problem.npz','rank_reduction.json'):
        destination=out/key;source=old/key
        if not destination.exists():destination.symlink_to(source.resolve())
        elif sha256_file(destination)!=sha256_file(source):raise ValueError('immutable input changed')
    atomic_json_write(out/'problem_manifest.json',dict(schema='matrix.capture.saved-linear-problem.v1',
        maxiter=total_cap,smoothing_maxiter=smoothing_total_cap,physical_terms=physical_count,problem_sha256=sha256_file(problem),
        rank_reduction_sha256=sha256_file(old/'rank_reduction.json'),case=case,candidate=candidate),allow_nan=False)
    _,_,conditioning=joint_data_map(a['data_matrix'])
    conditioning['joint_whitening_applied_to_solver']=not checkpoint_native_bounds
    if checkpoint_native_bounds:conditioning['solver_coordinates']='checkpoint increments; native physical bounds; saved D unchanged'
    atomic_json_write(out/'data_conditioning.json',conditioning,allow_nan=False)
    print(json.dumps(dict(stage='joint conditioning',**conditioning)),flush=True)
    if direct_fit:
        report=dict(auxiliary_slack_optimization_skipped=True,initial_accuracy_slack=float(initial[0]),
            constructive_feasibility_check_deferred_to_original_constrained_QP=True,
            independent_iterations_consumed=0)
        x=initial[1:]
    elif (out/'phase_one.json').exists():
        report=json.loads((out/'phase_one.json').read_text());x=np.load(out/'phase_one.npz')['x']
    else:
        def log(v,r):
            record=dict(**r,total_iteration=completed+r['iteration'])
            atomic_json_write(out/'phase_one_progress.json',record,allow_nan=False)
            np.savez_compressed(out/'phase_one_checkpoint.npz',x=v)
            if r['iteration']%5==0:print(json.dumps(dict(stage='joint feasibility',**record)),flush=True)
        feasibility=phase_one_checkpoint if checkpoint_native_bounds else phase_one_joint
        x,report,dual=feasibility(a['data_matrix'],a['target'],a['shape_matrix'],a['shape_lower'],initial[1:],
            physical_count=physical_count,maxiter=remaining,checkpoint=log,initial_slack=initial[0],
            accuracy_limit=accuracy_limit,shape_relaxation=shape_relaxation)
        report['total_feasibility_iterations']=completed+report['iterations']
        atomic_json_write(out/'phase_one.json',report,allow_nan=False);np.savez_compressed(out/'phase_one.npz',x=x,dual=dual)
    print(json.dumps(dict(stage='joint feasibility result',**report)),flush=True)
    state='READY_FOR_CONSTRAINED_QP' if direct_fit else ('FEASIBILITY_NUMERICAL_FAIL' if not report['numerically_converged'] else ('ACCURACY_TUBE_UNREACHED' if not report['within_accuracy_tube'] else 'FEASIBLE'))
    if state in ('FEASIBLE','READY_FOR_CONSTRAINED_QP'):
        def smoothing_log(v,r):
            atomic_json_write(out/'smoothing_progress.json',r,allow_nan=False);np.savez_compressed(out/'smoothing_checkpoint.npz',x=v)
            print(json.dumps(dict(stage='checkpoint smoothing' if checkpoint_native_bounds else 'whitened smoothing',**r)),flush=True)
        smoothing_backend=smooth_checkpoint if checkpoint_native_bounds else smooth_joint
        coordinate_options=dict(block_coordinates=block_checkpoint_coordinates,common_variable_units=common_coordinate_unit) if checkpoint_native_bounds else {}
        x,smoothing,dual=smoothing_backend(a['data_matrix'],a['target'],a['shape_matrix'],a['shape_lower'],x,
            a['regularizer'],a['bend_matrix'],a['bend_fixed'],physical_count=physical_count,maxiter=smoothing_cap,checkpoint=smoothing_log,
            accuracy_limit=accuracy_limit,shape_relaxation=shape_relaxation,**coordinate_options)
        smoothing['iterations_including_prior_checkpoint']=smoothing_iterations_used+smoothing['iterations']
        atomic_json_write(out/'smoothing.json',smoothing,allow_nan=False);np.savez_compressed(out/'solution.npz',x=x,dual=dual)
        state='SMOOTHING_SOLVED_NEEDS_VALIDATION' if smoothing['numerically_converged'] else 'SMOOTHING_NUMERICAL_FAIL'
    status=dict(completed=True,passed=False,state=state,phase_one=report,new_qm=0,
        released_for_vrc_or_md=False,candidate=name)
    atomic_json_write(out/'status.json',status,allow_nan=False)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('root',type=Path)
    p.add_argument('--case',required=True);p.add_argument('--candidate',required=True)
    p.add_argument('--inspect',action='store_true',help='Validate metadata and report dimensions without fitting')
    p.add_argument('--additional-feasibility-iterations',type=int,default=0,help='Explicitly authorized additional budget; default zero')
    p.add_argument('--common-coordinate-unit',action='store_true',help='Approved common unit balances the normalized QP curvature')
    p.add_argument('--block-checkpoint-coordinates',action='store_true',help='Approved bound-preserving Schur/Cholesky coordinate map')
    p.add_argument('--resume-smoothing',action='store_true',help='Resume the saved QP coefficients and remaining budget with a translated origin')
    p.add_argument('--smoothing-iterations-used',type=int,default=0,help='Already consumed iterations from the existing smoothing cap')
    p.add_argument('--checkpoint-native-bounds',action='store_true',help='Approved translation at checkpoint with native physical bounds')
    p.add_argument('--acceptance',type=Path,help='Explicitly authorized acceptance policy; objective normalization unchanged')
    p.add_argument('--direct-constrained-fit',action='store_true',help='Explicitly authorized direct QP, with no auxiliary slack minimization')
    a=p.parse_args();run(a.parent.resolve(),a.root.resolve(),a.case,a.candidate,a.inspect,a.additional_feasibility_iterations,a.direct_constrained_fit,a.acceptance,a.checkpoint_native_bounds,a.smoothing_iterations_used,a.resume_smoothing,a.block_checkpoint_coordinates,a.common_coordinate_unit)
