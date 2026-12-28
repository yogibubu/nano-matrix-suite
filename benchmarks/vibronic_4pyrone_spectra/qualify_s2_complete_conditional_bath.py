"""Fit all 26 transverse S2 directions from the immutable five E/G/H points.

The inversion curve is unchanged. A positive periodic matrix-log Hessian and
bounded mean response reuse the general DVR owners; no new electronic point is
requested. The inner observation is a model-selection check, not independent
validation. This acquisition does not measure transverse cubic/quartic terms.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from scipy.linalg import null_space
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive,eval_primitive,primitive_b_matrix
from matrix_dvr.analytic_fit_policy import validate_sample_plan
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.response_bath import SaturatingPeriodicVectorField,PeriodicResponseQuadraticBath
from matrix_dvr.full_metric import cartesian_affine_rotation_metric_grid

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
BOHR=.529177210903;CM=219474.6313705;AMU=1822.888486209


def save(path,record):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine',action='store_true',help='Second finite degree/tail family; preserve initial fit audit')
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    validate_sample_plan(sample_count=5,sample_budget=5)
    start=perf_counter();out=ROOT/('complete-conditional-bath-v2' if args.refine else 'complete-conditional-bath-v1');out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    paths=[ROOT/'finite-observations.npz',ROOT/'path.npz',
        ROOT/'mode23-refined-v2/observations.npz',ROOT/'inversion-cut/coordinate-provenance-v2.json']
    data,path,chart=[np.load(p) for p in paths[:3]]
    provenance=json.loads(paths[3].read_text());m=chart['masses_amu'];roots=np.repeat(np.sqrt(m),3)
    origin=chart['origin_angstrom'];first=chart['transform_angstrom']
    center=origin-np.average(origin,axis=0,weights=m)
    rigid=np.column_stack([(np.sqrt(m)[:,None]*np.broadcast_to(a,origin.shape)).ravel() for a in np.eye(3)]
        +[(np.sqrt(m)[:,None]*np.cross(a,center)).ravel() for a in np.eye(3)])
    complement=null_space(np.column_stack([rigid,first*roots[:,None]]).T)
    normal=path['plane_normal'];reflection=np.eye(3)-2*np.outer(normal,normal)
    action=np.einsum('ab,ibk->iak',reflection,complement.reshape(len(m),3,-1)).reshape(len(roots),-1)
    ev,u=np.linalg.eigh(complement.T@action)
    if np.max(abs(abs(ev)-1))>1e-8:raise ValueError('Complement has no definite reflection parity')
    complement=complement@u;parities=np.r_[-1,-1,1,np.where(ev<0,-1,1)]
    # New axes are scaled with their own observed minimum diagonal curvature;
    # this changes units only and never deletes an off-diagonal force element.
    raw=complement/roots[:,None]*BOHR/np.sqrt(AMU)
    h=np.einsum('ia,ij,ja->a',raw/BOHR,data['hessian_hartree_per_bohr2'][0],raw/BOHR)*CM
    if min(h)<=0:raise ValueError('Complement diagonal curvature not positive at S2 minimum')
    extra=raw/np.sqrt(2*np.sqrt(h*CM))[None,:]*np.sqrt(CM)
    D=np.column_stack([first,extra]);bath=D[:,1:]/BOHR
    H=np.einsum('ia,pij,jb->pab',bath,data['hessian_hartree_per_bohr2'],bath)*CM
    force=data['gradient_hartree_per_bohr']@bath*CM
    if np.min(np.linalg.eigvalsh(H))<=0:
        raise ValueError('Observed 26-mode transverse Hessian is unstable; select additional active coordinates')
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    angle=np.array([np.angle(np.exp(1j*(eval_primitive(primitive,origin+t*first[:,0].reshape(origin.shape))
        -provenance['planar_angle_radian']))) for t in data['t']])
    scale=abs(provenance['reference_displacement_radian']);ref=2
    L=np.linalg.cholesky(H[ref]);inverse=np.linalg.inv(L)
    relative=np.einsum('ia,pab,jb->pij',inverse,H,inverse)
    eigen,vectors=np.linalg.eigh(relative)
    logarithm=np.einsum('pik,pk,pjk->pij',vectors,np.log(eigen),vectors)
    tri=np.tril_indices(26);logvalues=logarithm[:,tri[0],tri[1]]
    parity_matrix=parities[tri[0]]*parities[tri[1]]
    symmetry_error=float(np.max(abs(H[ref][parities[:,None]!=parities[None,:]])))
    response=-np.linalg.solve(H,force[...,None])[...,0]
    amplitude=np.maximum(1.,2*np.max(abs(response),axis=0));targets=amplitude*np.arctanh(response/amplitude)
    first_angle=float(primitive_b_matrix([primitive],origin)[0]@first[:,0])
    force_first=bath.T@data['hessian_hartree_per_bohr2'][ref]@(first[:,0]/BOHR)*CM/first_angle
    training=np.array([True,True,True,False,True]);candidates=[];accepted=[]
    family=([(degree,tail) for degree in (6,8,10) for tail in (.15,.2,.25,.3,.35,.4,.5,.7)]
        if args.refine else [(4,.35),(6,.35),(4,.7),(6,.7),(4,1.5),(6,1.5)])
    for degree,tail in family:
        controls=dict(orders=[(0,)],scales=[scale],tail_lengths_radian=[tail],
            relative_ridge=1e-10,derivative_weights=[1.],envelope_power=4)
        matrix,ma=fit_periodic_vector_field(angle[training,None],logvalues[None,training],
            powers=[[1],[2],[degree-1],[degree]],anchor_powers=[[0]],
            anchor_coefficients=np.zeros((1,len(tri[0]))),component_parity=parity_matrix,**controls)
        # First obtain H'(0) from the positive matrix owner, then anchor the
        # response derivative so the measured full planar mixed Hessian is kept.
        from matrix_dvr.periodic_fields import PeriodicQuadraticBath,PeriodicVectorField
        zero=PeriodicVectorField(np.zeros((1,1),int),np.zeros((1,26)),np.ones(1),np.ones(1),1)
        hfirst=PeriodicQuadraticBath(L,zero,matrix).evaluate(np.zeros((1,1)))['hessian_first'][0,:,:,0]
        bfirst=-np.linalg.solve(H[ref],force_first+hfirst@response[ref])
        target_first=bfirst/(1-(response[ref]/amplitude)**2)
        anchors=np.stack([targets[ref],target_first])
        # Reflection parities constrain free coefficients; the small measured
        # reference force and its exact first derivative remain explicit anchors.
        base,ba=fit_periodic_vector_field(angle[training,None],targets[None,training],
            powers=[[2],[3],[degree],[degree+1]],anchor_powers=[[0],[1]],
            anchor_coefficients=anchors,component_parity=parities,**controls)
        field=PeriodicResponseQuadraticBath(L,SaturatingPeriodicVectorField(base,amplitude),matrix)
        try:
            predicted=field.evaluate(angle[:,None],derivatives=False)
        except ValueError as error:
            if 'Matrix-log continuation exceeds' not in str(error):raise
            candidates.append(dict(degree=degree,tail_radian=tail,passed=False,
                shape_passed=False,observation_condition_error=str(error)))
            continue
        gate_force=float(np.max(abs(predicted['force'][3]-force[3])))
        gate_hessian=float(np.max(abs(predicted['hessian'][3]-H[3])))
        lower=np.linalg.eigvalsh(H).min()/4;upper=np.linalg.eigvalsh(H).max()*4
        continuation_error=None;global_min=global_max=None
        try:
            global_field=field.evaluate(np.linspace(-np.pi,np.pi,257)[:,None],derivatives=False)
            eigglobal=np.linalg.eigvalsh(global_field['hessian'])
            global_min=float(eigglobal.min());global_max=float(eigglobal.max())
            shape=bool(global_min>=lower and global_max<=upper)
        except ValueError as error:
            if 'Matrix-log continuation exceeds' not in str(error):raise
            shape=False;continuation_error=str(error)
        row=dict(degree=degree,tail_radian=tail,held_out_force_error_cm=gate_force,
            held_out_hessian_error_cm=gate_hessian,global_minimum_curvature_cm=global_min,
            global_maximum_curvature_cm=global_max,shape_passed=shape,continuation_error=continuation_error,
            passed=gate_force<=5 and gate_hessian<=5 and shape,matrix_fit=ma,response_fit=ba)
        candidates.append(row)
        if row['passed']:
            accepted.append((field,predicted));break
    report=dict(host=socket.getfqdn(),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        sample_count=5,new_electronic_points=0,conditional_dimension=26,
        coordinate_order='inversion chord; original transverse parent 4,8,23; 23 complementary axes',
        minimum_observed_transverse_curvature_cm=float(np.linalg.eigvalsh(H).min()),
        planar_parity_cross_block_roundoff_cm=symmetry_error,candidates=candidates,
        passed=bool(accepted),held_out_index=3,held_out_t=.5,
        selection_check_not_independent_validation=True,
        omitted_terms='transverse cubic/quartic and off-path bath-force derivatives not acquired',
        wall_seconds=perf_counter()-start)
    np.savez_compressed(out/'observations.npz',transform_angstrom=D,origin_angstrom=origin,masses_amu=m,
        t=data['t'],angles_radian=angle,hessian_cm=H,force_cm=force,parities=parities)
    if accepted:
        field,predicted=accepted[0];save(out/'bath-field.json',field.to_dict())
        full_points=np.zeros((5,27));full_points[:,0]=data['t']
        metric=cartesian_affine_rotation_metric_grid(origin,m,D.reshape(len(m),3,27),full_points)
        w=[]
        for k,h in zip(metric['kinetic_cm'][:,1:27,1:27],predicted['hessian']):
            val,u=np.linalg.eigh(k);root=(u*np.sqrt(val))@u.T
            w.append(np.sqrt(np.linalg.eigvalsh(root@h@root)))
        report['conditional_zero_point_cm']=(.5*np.sum(w,axis=1)).tolist()
        report['planar_minus_minimum_zero_point_cm']=float(.5*(np.sum(w[2])-np.sum(w[0])))
        np.savez_compressed(out/'conditional-reference.npz',kinetic_cm=metric['kinetic_cm'],
            log_volume_gradient=metric['log_volume_gradient'],frequencies_cm=w)
    save(out/'result.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'},indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
