"""Preserve all acquired mixed Hessians using the resident bounded Hermite field.

The accepted positive matrix-log field is unchanged. The mean response uses
analytic force values and mixed Hessians from the existing five-point dataset;
no finite difference of electronic derivatives and no new QM point is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive,primitive_b_matrix
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath,SaturatingPeriodicVectorField

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-acquired-jets',action='store_true',
        help='Impose all five acquired force/mixed-Hessian jets; interpolation, no held-out response validation')
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    previous=ROOT/'complete-conditional-bath-v2'
    out=ROOT/('complete-conditional-bath-v4' if args.all_acquired_jets else 'complete-conditional-bath-v3');out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    old=json.loads((previous/'result.json').read_text())
    if not old['passed']:raise ValueError('Qualified matrix field required')
    z=np.load(previous/'observations.npz');data=np.load(ROOT/'finite-observations.npz')
    accepted=PeriodicResponseQuadraticBath.from_dict(json.loads((previous/'bath-field.json').read_text()))
    angle=z['angles_radian'];D=z['transform_angstrom'];origin=z['origin_angstrom']
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    slope=np.array([primitive_b_matrix([primitive],origin+t*D[:,0].reshape(origin.shape))[0]@D[:,0] for t in z['t']])
    h=accepted.evaluate(angle[:,None]);H=h['hessian'];H1=h['hessian_first'][:,:,:,0]
    measured=np.einsum('ia,pij,jb->pab',D/.529177210903,data['hessian_hartree_per_bohr2'],D/.529177210903)*219474.6313705
    gp=measured[:,1:,0]/slope[:,None]
    mean=-np.linalg.solve(H,z['force_cm'][...,None])[...,0]
    first=-np.linalg.solve(H,(gp+np.einsum('pij,pj->pi',H1,mean))[...,None])[...,0]
    amplitude=np.maximum(1.,2*np.max(abs(mean),axis=0))
    targets=amplitude*np.arctanh(mean/amplitude);derivatives=first/(1-(mean/amplitude)**2)
    ids=np.arange(5) if args.all_acquired_jets else np.array([0,1,2,4]);parity=z['parities']
    # The reflected outer node supplies symmetry, not a new electronic sample.
    reflected=np.array([3,4]) if args.all_acquired_jets else np.array([4])
    nodes=np.r_[angle[ids],-angle[reflected]][:,None]
    values=np.vstack([targets[ids],targets[reflected]*parity])
    firsts=np.vstack([derivatives[ids],-derivatives[reflected]*parity])[:,:,None]
    second=np.zeros((len(nodes),26,1,1))
    candidates=[];chosen=None
    for length in (.1,.2,.35,.5,.7):
        base=PeriodicShepardHermiteField(nodes,values,firsts,second,np.array([length]))
        field=PeriodicResponseQuadraticBath(accepted.reference_cholesky,
            SaturatingPeriodicVectorField(base,amplitude),accepted.matrix_log)
        p=field.evaluate(angle[:,None]);mixed=p['force_first'][:,:,0]*slope[:,None]
        force_error=np.max(abs(p['force']-z['force_cm']),axis=1)
        mixed_error=np.max(abs(mixed-measured[:,1:,0]),axis=1)
        # This independent algebraic gate must pass on every acquired training
        # point; the inner point remains excluded from the Hermite construction.
        passed=bool(force_error[3]<=5 and mixed_error[3]<=5
            and max(mixed_error[ids])<1e-5 and max(force_error[ids])<1e-5)
        row=dict(length_radian=length,force_errors_cm=force_error.tolist(),
            mixed_hessian_errors_cm=mixed_error.tolist(),passed=passed)
        candidates.append(row)
        if passed:chosen=field;break
    report=dict(host=socket.getfqdn(),passed=chosen is not None,candidates=candidates,
        matrix_field_unchanged=True,known_mixed_hessians_imposed=True,new_electronic_points=0,
        measured_sample_count=5,training_indices=ids.tolist(),
        selection_point_index=None if args.all_acquired_jets else 3,
        all_acquired_mixed_hessians_imposed=bool(args.all_acquired_jets),
        response_interpolation_not_independent_validation=bool(args.all_acquired_jets),
        reflected_outer_node_is_symmetry_not_new_QM=True,
        second_response_jets='zero local Hermite completion; not measured third/fourth electronic derivatives',
        selection_check_not_independent_validation=True,
        source_sha256={str(previous/'bath-field.json'):hashlib.sha256((previous/'bath-field.json').read_bytes()).hexdigest(),
            str(ROOT/'finite-observations.npz'):hashlib.sha256((ROOT/'finite-observations.npz').read_bytes()).hexdigest()})
    if chosen is not None:
        (out/'bath-field.json').write_text(json.dumps(chosen.to_dict(),indent=2)+'\n')
        for name in ('observations.npz','conditional-reference.npz'):
            (out/name).write_bytes((previous/name).read_bytes())
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
