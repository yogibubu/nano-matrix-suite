"""Finite-path optical curvature sensitivity at unchanged saved nuclear states.

Uses only the five frozen electronic records. The added property is bounded
and periodic in the physical inversion angle. This is a model sensitivity,
not a qualified global nonlinear transition-property surface.
"""
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_apoc.state import electronic_state_from_gaussian_fchk
from matrix_apoc.dyson_tracking import reorient_electronic_state,cross_ao_overlap
from matrix_apoc.transition_tracking import configuration_transition_overlaps
from matrix_gaussian.electronic import gaussian_state_fingerprint_data
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_chem.primitive_coordinates import Primitive,eval_primitive,grad_primitive
from matrix_dvr.periodic_hermite import angular_features
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_qm.property_surface import (ArchitectPropertyComponent,ArchitectPropertySurfaceProblem,
    fit_architect_property_surface)
from matrix_smith import build_vibronic_esalc_chart,build_gic_b_matrix
from matrix_trinity.kinetic_bath_response import _normal
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.gaussian_coordinate_source import gaussian_mixed_coordinate_source

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def fingerprint(fchk,log,coordinates):
    state,frame=reorient_electronic_state(electronic_state_from_gaussian_fchk(fchk),coordinates)
    raw=_read_fchk_blocks(fchk)
    values=np.asarray(raw['ETran state values']);nstate=int(raw['ETran scalars'][0])
    energies=values[:16*nstate].reshape(nstate,16)[:,0]-float(raw['SCF Energy'])
    ids,_,vectors,_=gaussian_state_fingerprint_data(log,excitation_energies_hartree=energies)
    side=int(np.sqrt(vectors.shape[1]));n=state.nao
    if side>n+1 or side*side!=vectors.shape[1]:raise ValueError('Incompatible printed orbital space')
    density=np.zeros((len(ids),n,n));density[:,:side-1,:side-1]=vectors.reshape(len(ids),side,side)[:,1:,1:]
    return state,density


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    start=perf_counter();fit=ROOT/'complete-conditional-bath-v4'
    audit=json.loads((fit/'electronic-property-audit-v1/result.json').read_text())
    tnodes=np.array([p['t'] for p in audit['electronic_points']])
    mu=np.array(audit['phase_matched_dipoles_au']);slope=np.array(audit['phase_matched_path_derivatives_au'])
    chart=np.load(fit/'observations.npz');origin=chart['origin_angstrom'];D=chart['transform_angstrom']
    path=np.load(ROOT/'path.npz')
    if not np.allclose(origin,path['planar_projection_angstrom'],atol=1e-7):raise ValueError('Path chart origin changed')
    if not np.allclose(D[:,0].reshape(-1,3),path['displacement_angstrom'],atol=1e-7):raise ValueError('Path tangent changed')
    prop=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_properties_20261028')
    raw=_read_fchk_blocks(prop/'properties.fchk')
    x=np.asarray(raw['Current cartesian coordinates']).reshape(-1,3)
    left,a=fingerprint(prop/'properties.fchk',prop/'properties.log',x)
    right,b=fingerprint(ROOT/'planar/point.fchk',ROOT/'planar/gauin.log',origin/.529177210903)
    mo=left.mo_coefficients[0].T@cross_ao_overlap(left,right)@right.mo_coefficients[0]
    score=configuration_transition_overlaps(a,b,mo)
    if np.argmax(abs(score[1]))!=1 or abs(score[1,1])<.9:raise ValueError('Property-reference root/phase ambiguous')
    phase=-1 if score[1,1].real<0 else 1;mu*=phase;slope*=phase
    zero=int(np.flatnonzero(tnodes==0)[0]);residual=mu-mu[zero]-tnodes[:,None]*slope[zero]
    slopes=slope-slope[zero]
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    def angles(ts):
        geometries=[origin+t*D[:,0].reshape(-1,3) for t in ts]
        q=np.array([np.angle(np.exp(1j*(eval_primitive(primitive,g)-provenance['planar_angle_radian']))) for g in geometries])
        dq=np.array([np.sum(grad_primitive(primitive,g)*D[:,0].reshape(-1,3)) for g in geometries])
        return q,dq
    q,dq=angles(tnodes);scale=max(abs(q))
    out=fit/'optical-property-curvature-v1';out.mkdir(exist_ok=True)
    fits=[];models=[]
    # Two predeclared orders bracket the five-point curvature response.
    for degree in (3,4):
        powers=np.arange(2,degree+1)[:,None]
        value=angular_features(q[:,None],powers,[scale])
        derivative=angular_features(q[:,None],powers,[scale],[1])*dq[:,None]
        design=np.vstack([value,.5*derivative]);target=np.vstack([residual,.5*slopes])
        def solve(mask):
            return fit_architect_property_surface(ArchitectPropertySurfaceProblem(
                property_name='transition_dipole_curvature',representation='periodic inversion response',
                basis_labels=tuple('angular_'+str(p) for p in range(2,degree+1)),
                design_matrix=design[mask],components=tuple(ArchitectPropertyComponent(
                    label=c,observations=target[mask,k],units='atomic') for k,c in enumerate(('x','y','z')))))
        train=np.ones(10,bool);train[[2,7]]=False # t=.5 held out, including analytic slope
        held=solve(train);prediction=design@held.coefficients.T
        full=solve(np.ones(10,bool));models.append((powers,full.coefficients))
        row=dict(degree=degree,holdout_t=.5,holdout_value_error_au=float(np.linalg.norm(prediction[2]-target[2])),
            holdout_slope_error_au_per_t=float(2*np.linalg.norm(prediction[7]-target[7])),
            maximum_training_value_error_au=float(np.linalg.norm((design@full.coefficients.T-target)[:5],axis=1).max()))
        fits.append(row);(out/f'property-fit-order{degree}.json').write_text(json.dumps(full.to_dict(),indent=2)+'\n')
    checkpoint=fit/'basis-weighted-q6-E4000-v1/active24-bath6.npz';z=np.load(checkpoint)
    refs=np.load(fit/'conditional-reference.npz');w,_,_=_normal(refs['kinetic_cm'][2,1:27,1:27],chart['hessian_cm'][2])
    _,qmap,_=_normal(refs['kinetic_cm'][2,1:27,1:27],chart['hessian_cm'][2])
    cmap=np.zeros((27,27));cmap[0,0]=.6;cmap[1:,1:]=qmap
    definition=build_vibronic_esalc_chart(ROOT/'planar-chart.xyzin')
    B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=origin).rows)
    old=ROOT/'anharmonic-optical-transfer-v1';saved=np.load(old/'absorption-model.npz')
    transport=np.linalg.solve(B@D@cmap,np.load(old/'embedding.npz')['esalc_from_reference_q'])
    omega=np.r_[saved['wf'][0],w]
    model=HarmonicVibronicModel(saved['wi'],omega,
        (transport@(np.sqrt(saved['wf'])[:,None]*saved['J']))/np.sqrt(omega)[:,None],
        transport@saved['shift'],float(saved['gap']),saved['mu'],saved['gradient'])
    source=gaussian_mixed_coordinate_source(model,np.array([0]),np.arange(1,27),z['bath_occupations'])
    rule=sine_product_quadrature([[-3.5,3.5]],[len(z['inversion_basis'])],[len(z['quadrature_points_t'])])
    t=rule['points'][:,0];mixed=source.evaluate((t/.6)[:,None],return_overlap=True)
    weighted=(rule['values']@z['inversion_basis']).T*np.sqrt(rule['weights'])[None,:]
    vectors=z['vectors'];nb=len(z['bath_occupations']);active=z['inversion_basis'].shape[1]
    moments={key:vectors.conj().T@(weighted@(mixed[key]/np.sqrt(.6)).reshape(len(t),-1)).reshape(active*nb,3)
        for key in ('FC','HT')}
    baseline=np.sum(abs(moments['FC']+moments['HT'])**2,axis=1)
    qgrid,_=angles(t)
    for row,(powers,coef) in zip(fits,models):
        correction=angular_features(qgrid[:,None],powers,[scale])@coef.T
        bank=(mixed['overlap']/np.sqrt(.6))[:,:,None]*correction[:,None,:]
        delta=vectors.conj().T@(weighted@bank.reshape(len(t),-1)).reshape(active*nb,3)
        strength=np.sum(abs(moments['FC']+moments['HT']+delta)**2,axis=1)
        row.update(strengths_au2=strength.tolist(),relative_change=(strength/baseline-1).tolist(),
            correction_amplitudes_real=delta.real.tolist())
    # Verify scalar source against an independently saved unit-moment channel.
    nonzero=int(np.argmax(abs(model.transition_dipole_au)))
    scalar_error=float(np.max(abs(mixed['FC'][:,:,nonzero]-mixed['overlap']*model.transition_dipole_au[nonzero])))
    result=dict(host=socket.getfqdn(),new_electronic_points=0,new_eigensolves=0,
        operator='existing linear FC+HT plus curvature-only periodic inversion response',
        unchanged_zero_value_and_slope=True,phase_anchor_overlap=float(score[1,1].real),phase_factor=phase,
        scalar_channel_absolute_error=scalar_error,baseline_strengths_au2=baseline.tolist(),fits=fits,
        sampled_t=[float(min(tnodes)),float(max(tnodes))],
        limitations=['Sensitivity only: no nonlinear transverse-property dependence',
            'Periodic continuation outside the five observed points is unvalidated',
            'Retains the declared planar optical tangent embedding and saved nuclear states'],
        source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),seconds=perf_counter()-start)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
