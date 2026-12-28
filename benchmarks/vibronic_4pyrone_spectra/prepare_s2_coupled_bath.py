"""Fit an explicitly truncated, symmetry-adapted transverse S2 bath.

Only existing E/G/H observations are consumed. The two transverse directions
are odd projections of modes 4/8; their cubic/quartic self terms are not inferred.
"""
import json
from pathlib import Path
import socket
import numpy as np
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_chem.primitive_coordinates import Primitive, eval_primitive, primitive_b_matrix
from matrix_dvr.analytic_fit_policy import validate_sample_plan
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.response_bath import SaturatingPeriodicVectorField, PeriodicResponseQuadraticBath

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
BOHR=.529177210903
CM=219474.6313705
AMU=1822.888486209


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    validate_sample_plan(sample_count=5,sample_budget=5)
    out=ROOT/'coupled-block';out.mkdir(exist_ok=True)
    request=json.loads((ROOT/'request.json').read_text())
    raw=read_gaussian_fchk(Path(request['source']))
    path=np.load(ROOT/'path.npz');data=np.load(ROOT/'finite-observations.npz')
    m=raw.masses_amu;roots=np.sqrt(m)[:,None];n=len(m)
    planar=path['planar_projection_angstrom'];delta=path['displacement_angstrom']
    normal=path['plane_normal'];reflection=np.eye(3)-2*np.outer(normal,normal)
    modes=gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes,m).reshape(27,n,3)
    center=planar-np.average(planar,axis=0,weights=m)
    rigid=np.column_stack([(roots*np.broadcast_to(axis,(n,3))).ravel() for axis in np.eye(3)]
        +[(roots*np.cross(np.broadcast_to(axis,(n,3)),center)).ravel() for axis in np.eye(3)])
    rigid=np.linalg.svd(rigid,full_matrices=False)[0]
    tangent=(delta*roots).ravel();tangent-=rigid@(rigid.T@tangent);tangent/=np.linalg.norm(tangent)
    constraints=np.column_stack([rigid,tangent])
    seed=[];records=[]
    for i in (3,7):
        odd=(modes[i]-modes[i]@reflection)/2
        value=odd.ravel()-constraints@(constraints.T@odd.ravel())
        seed.append(value)
        records.append(dict(parent_mode_1based=i+1,parent_frequency_cm=float(raw.harmonic_frequencies_cm[i]),
            odd_fraction=float(np.sum(odd**2)),retained_after_rigid_and_path_projection=float(value@value)))
    seed=np.column_stack(seed);ev,U=np.linalg.eigh(seed.T@seed)
    if min(ev)<.1:raise ValueError('Mode projections cannot define the requested transverse block')
    frame=seed@((U/np.sqrt(ev))@U.T)
    gram_error=float(abs(frame.T@frame-np.eye(2)).max())
    parity_error=float(abs(frame.reshape(n,3,2)+np.einsum('ab,ibk->iak',reflection,frame.reshape(n,3,2))).max())
    frequencies=np.array([raw.harmonic_frequencies_cm[3],raw.harmonic_frequencies_cm[7]])
    cartesian=(frame/np.repeat(np.sqrt(m),3)[:,None]
        /np.sqrt(2*AMU*frequencies/CM)[None,:])*BOHR
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    alpha0=provenance['planar_angle_radian']
    angles=np.array([np.angle(np.exp(1j*(eval_primitive(primitive,planar+t*delta)-alpha0))) for t in data['t']])
    scale=abs(provenance['reference_displacement_radian'])
    first=float(primitive_b_matrix([primitive],planar)[0]@delta.ravel())
    g=np.einsum('pi,ij->pj',data['gradient_hartree_per_bohr'],cartesian/BOHR)*CM
    H=np.einsum('ia,pij,jb->pab',cartesian/BOHR,data['hessian_hartree_per_bohr2'],cartesian/BOHR)*CM
    if np.any(np.linalg.eigvalsh(H)<=0):raise ValueError('Measured transverse block is not positive; no repair allowed')
    reference=2  # Actual planar observation, q=0.
    L=np.linalg.cholesky(H[reference]);inverse=np.linalg.inv(L)
    relative=np.einsum('ia,pab,jb->pij',inverse,H,inverse)
    eigen,vectors=np.linalg.eigh(relative)
    logarithm=np.einsum('pik,pk,pjk->pij',vectors,np.log(eigen),vectors)
    tri=np.tril_indices(2)
    log_values=logarithm[:,tri[0],tri[1]]
    response=-np.linalg.solve(H,g[...,None])[...,0]
    gp=(cartesian/BOHR).T@data['hessian_hartree_per_bohr2'][reference]@(delta.ravel()/BOHR)*CM/first
    response_first=-np.linalg.solve(H[reference],gp)
    # An analytic tanh response bound avoids an unbounded g/H continuation.
    amplitudes=np.maximum(1.,2*np.max(abs(response),axis=0))
    targets=amplitudes*np.arctanh(response/amplitudes)
    training=np.array([True,True,True,False,True])
    controls=dict(orders=[(0,)],scales=[scale],tail_lengths_radian=[.7],relative_ridge=1e-10,
                  derivative_weights=[1.],envelope_power=4)
    matrix,ma=fit_periodic_vector_field(angles[training,None],log_values[None,training],
        powers=[[2],[4]],anchor_powers=[[0]],anchor_coefficients=np.zeros((1,3)),
        component_parity=[1,1,1],**controls)
    base,ga=fit_periodic_vector_field(angles[training,None],targets[None,training],
        powers=[[3],[5]],anchor_powers=[[1]],anchor_coefficients=response_first[None,:],
        component_parity=[-1,-1],**controls)
    field=PeriodicResponseQuadraticBath(L,SaturatingPeriodicVectorField(base,amplitudes),matrix)
    predicted=field.evaluate(angles[:,None],derivatives=False)
    checks=[]
    for i,t in enumerate(data['t']):
        checks.append(dict(t=float(t),held_out=bool(not training[i]),
            force_error_cm=float(abs(predicted['force'][i]-g[i]).max()),
            hessian_error_cm=float(abs(predicted['hessian'][i]-H[i]).max()),
            minimum_observed_eigenvalue_cm=float(np.linalg.eigvalsh(H[i]).min())))
    # Freeze accuracy gates before any variational calculation.
    passed=checks[3]['force_error_cm']<=5. and checks[3]['hessian_error_cm']<=5.
    record=dict(schema='matrix.pyrone.s2.transverse_bath_fit.v1',host=socket.getfqdn(),
        parent_modes=records,orthogonality_error=gram_error,odd_parity_error=parity_error,
        checks=checks,held_out_force_tolerance_cm=5.,held_out_hessian_tolerance_cm=5.,
        passed=passed,response_amplitudes=amplitudes.tolist(),tail_length_radian=.7,
        matrix_fit=ma,response_fit=ga,new_electronic_points=0,
        model='periodic inversion with two conditional harmonic transverse coordinates; mutual quadratic term retained',
        unmeasured_transverse_cubic_quartic_terms='omitted as explicit model truncation, not measured zeros',
        source_envelope_only_electronic_validation=True)
    (out/'bath-fit.json').write_text(json.dumps(record,indent=2)+'\n')
    (out/'bath-field.json').write_text(json.dumps(field.to_dict(),indent=2)+'\n')
    np.savez_compressed(out/'chart.npz',origin_angstrom=planar,
        transform_angstrom=np.column_stack([delta.ravel(),cartesian]),masses_amu=m,
        angles_radian=angles,observed_force_cm=g,observed_hessian_cm=H,
        observed_mean_response=response)
    print(json.dumps(record,indent=2),flush=True)
    if not passed:raise ValueError('Transverse model failed frozen held-out gates; no VCI or new QM launched')


if __name__=='__main__':main()
