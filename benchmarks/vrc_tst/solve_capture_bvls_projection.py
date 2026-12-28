"""General direct BVLS solve of a fingerprinted, already prepared capture QP."""
import argparse
import json
from pathlib import Path
import platform
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(parent,root,case,candidate,threads,acceptance,nnls_checkpoint=None,iterations_used=0):
    host=host_identity()
    import scipy,threadpoolctl
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics import capture_joint_preconditioning as common
    from matrix_kinetics import capture_bvls_projection as backend
    from matrix_kinetics.capture_joint_preconditioning import prepare_smoothing_coordinates,finish_smoothing_coordinates
    from matrix_kinetics.capture_bvls_projection import least_distance_bvls
    old=parent/case/candidate;out=root/case/candidate;out.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((old/'problem_manifest.json').read_text());source=old/'problem.npz';checkpoint=old/'phase_one_checkpoint.npz'
    if sha256_file(source)!=metadata['problem_sha256']:raise ValueError('saved matrix changed')
    a=np.load(source);initial=np.load(checkpoint)['x'][1:];physical=int(metadata['physical_terms'])
    policy=json.loads(acceptance.read_text())
    if policy['energy_max_error_hartree']!=policy['projected_gradient_max_error_hartree_per_bohr']:
        raise ValueError('this saved observation layout requires equal numeric E/G gates')
    normalization=float(policy['observation_normalization_unit'])
    accuracy_limit=policy['energy_max_error_hartree']/normalization
    shape_relaxation=policy['radial_derivative_slack_hartree_per_angstrom']/normalization
    limit=int(metadata.get('smoothing_maxiter',500))
    if limit!=500:raise ValueError('authorized BVLS iteration cap is 500')
    if not 0<=iterations_used<limit:raise ValueError('no authorized BVLS budget remains')
    remaining_iterations=limit-iterations_used
    request=dict(schema='matrix.capture.bvls-projection.v1',host=host,case=case,candidate=candidate,
        acceptance_sha256=sha256_file(acceptance),acceptance=policy,source_problem_sha256=sha256_file(source),source_checkpoint_sha256=sha256_file(checkpoint),
        driver_sha256=sha256_file(__file__),common_owner_sha256=sha256_file(common.__file__),backend_owner_sha256=sha256_file(backend.__file__),
        physical_terms=physical,variables=len(initial),inequalities=2*len(a['target'])+len(a['shape_lower'])+physical,
        maximum_bvls_iterations=limit,prior_bvls_iterations=iterations_used,remaining_bvls_iterations=remaining_iterations,bvls_tolerance=1e-13,preparation_blas_threads=1,bvls_blas_threads=threads,
        new_qm=0,all_source_rows_retained=True,all_inequalities_retained=True,
        authorization='User explicitly approved BVLS and acceptance policy v2 on 14 December 2026',
        nnls_checkpoint_sha256=sha256_file(nnls_checkpoint) if nnls_checkpoint is not None else None,
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threadpoolctl=threadpoolctl.__version__))
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('solver request changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    for key in ('problem.npz','rank_reduction.json'):
        if not (out/key).exists():(out/key).symlink_to((old/key).resolve())
    atomic_json_write(out/'problem_manifest.json',metadata,allow_nan=False)
    if (out/'status.json').exists():print((out/'status.json').read_text());return
    with threadpoolctl.threadpool_limits(limits=1,user_api='blas'):
        print(json.dumps(dict(stage='preparing unchanged regularized QP',variables=len(initial))),flush=True)
        q=prepare_smoothing_coordinates(a['data_matrix'],a['target'],a['shape_matrix'],a['shape_lower'],initial,
            a['regularizer'],a['bend_matrix'],a['bend_fixed'],physical_count=physical,accuracy_limit=accuracy_limit,shape_relaxation=shape_relaxation)
        np.savez_compressed(out/'prepared_qp.npz',matrix=q['matrix'],lower=q['lower'],transform=q['transform'],
            offset=q['offset'],hessian=q['h'],linear=q['c'],scale=q['scale'])
        atomic_json_write(out/'preparation.json',dict(matrix_regularization=q['conditioning'],
            quadratic_whitening_error=q['whitening_error'],objective_scalar_scale=float(q['scale']),
            prepared_qp_sha256=sha256_file(out/'prepared_qp.npz')),allow_nan=False)
    def save_problem(problem):
        np.savez_compressed(out/'nnls_problem.npz',**problem)
        print(json.dumps(dict(stage='one native BVLS solve started',maximum_iterations=remaining_iterations,blas_threads=threads)),flush=True)
    def save_solution(solution,report):
        np.savez_compressed(out/'nnls_checkpoint.npz',**solution)
        atomic_json_write(out/'nnls_result.json',report,allow_nan=False)
    with threadpoolctl.threadpool_limits(limits=threads,user_api='blas'):
        z,report,dual=least_distance_bvls(q['matrix'],q['lower'],maxiter=remaining_iterations,tol=1e-13,verbose=2,
            linear_problem_callback=save_problem,linear_solution_callback=save_solution,
            nnls_start=np.load(nnls_checkpoint)['weights'] if nnls_checkpoint is not None else None)
    report['iterations_including_prior_checkpoint']=iterations_used+report['iterations']
    with threadpoolctl.threadpool_limits(limits=1,user_api='blas'):
        if z is None:
            atomic_json_write(out/'solver.json',report,allow_nan=False)
            status=dict(completed=True,passed=False,state='BVLS_NO_STABLE_PRIMAL_RECOVERY',
                field_coefficients_updated=False,new_qm=0,released_for_vrc_or_md=False,solver=report)
        else:
            np.savez_compressed(out/'projection.npz',z=z,dual=dual)
            x,report,original_dual=finish_smoothing_coordinates(q,z,dual,report)
            np.savez_compressed(out/'solution.npz',x=x,dual=original_dual)
            atomic_json_write(out/'solver.json',report,allow_nan=False)
            status=dict(completed=True,passed=False,state='BVLS_SOLVED_NEEDS_VALIDATION' if report['numerically_converged'] else 'BVLS_QUALIFICATION_FAIL',
                actual_normalized_error=report['actual_normalized_error'],new_qm=0,released_for_vrc_or_md=False,solver=report)
        atomic_json_write(out/'status.json',status,allow_nan=False)
        print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('root',type=Path)
    p.add_argument('--case',required=True);p.add_argument('--candidate',required=True);p.add_argument('--threads',type=int,default=8);p.add_argument('--acceptance',type=Path,required=True);p.add_argument('--nnls-checkpoint',type=Path);p.add_argument('--iterations-used',type=int,default=0)
    a=p.parse_args();run(a.parent.resolve(),a.root.resolve(),a.case,a.candidate,a.threads,a.acceptance,a.nnls_checkpoint,a.iterations_used)
