"""Finite periodic source-fit comparison in one orthonormal Cartesian bath.

The two electronic holdouts remain excluded. Candidate selection uses source
force/curvature/response errors only; no experimental rotational constant or
desired nuclear spectrum is read. Global qualification is reported separately.
"""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_fields import fit_periodic_vector_field,PeriodicQuadraticBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote scientific fit only')
    out=ROOT/'cartesian_normal_bath';z=np.load(out/'source.npz');q=z['q'];cm=219474.6313632
    g=(z['force']-z['force'][0])*cm;dg=z['force_first']*cm;H=z['hessian']*cm
    parent=np.load(ROOT/'parent_cartesian_field.npz');old=parent['coordinates_angstrom'];new=z['geometry_A'][0]
    u,_,vt=np.linalg.svd((old-old.mean(axis=0)).T@(new-new.mean(axis=0)));sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);rotation=u@sign@vt
    T=np.kron(np.eye(9),rotation);cubic=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],T,T,T,optimize=True)*cm/.529177210903**3
    h0=z['cartesian_hessian'][0]*cm;Q=z['frame'][0].reshape(27,17);Q1=z['frame_first'][0].reshape(27,17,4)
    X=z['path_first'][0].reshape(27,4);X2=z['path_second'][0].reshape(27,4,4)
    g2=np.einsum('ab,acd,ci,dj->bij',Q,cubic,X,X,optimize=True)+np.einsum('ab,ac,cij->bij',Q,h0,X2,optimize=True)
    mix=np.einsum('abi,ac,cj->bij',Q1,h0,X,optimize=True);g2+=mix+mix.swapaxes(-1,-2)
    H1=np.einsum('abi,ac,cd->bdi',Q1,h0,Q,optimize=True);H1+=H1.swapaxes(0,1)
    H1+=np.einsum('ab,acd,ce,di->bei',Q,cubic,Q,X,optimize=True)
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];tri=np.tril_indices(17);eye=np.eye(4,dtype=int);zero=np.zeros(4,int)
    L=np.linalg.cholesky(H[0]);Li=np.linalg.inv(L);W=Li@H@Li.T;e,V=np.linalg.eigh(W)
    logH=np.einsum('nij,nj,nkj->nik',V,np.log(e),V)
    htarget=logH[:,tri[0],tri[1]];hlinear=np.einsum('ab,bci,dc->adi',Li,H1,Li)[tri[0],tri[1]]
    hparity=parity[tri[0]]*parity[tri[1]]
    powers1=list(eye);coeff1=list(dg[0].T)
    for i in range(4):
        for j in range(i,4):powers1.append(eye[i]+eye[j]);coeff1.append(g2[:,i,j]*(.5 if i==j else 1.))
    train=~z['validation']&~z['reference'];held=z['validation'];scale=np.max(abs(q[train]),axis=0)
    actual=-np.linalg.solve(H,g[...,None])[...,0];lower=.5*np.einsum('ni,ni->n',g,actual)
    candidates=[];models=[]
    # A fixed finite model family; this never changes the electronic budget.
    for degree,ell,ridge in itertools.product((4,6),(.5,.8),(1e-6,.001)):
        lengths=np.array([ell]*3+[1.5]);fp=[p for p in itertools.product(range(degree+1),repeat=4) if 3<=sum(p)<=degree]
        hp=[p for p in itertools.product(range(5),repeat=4) if 2<=sum(p)<=4]
        force,faudit=fit_periodic_vector_field(q[train],np.stack([g[train],*[dg[train,:,i] for i in range(4)]]),
            orders=[zero,*eye],powers=fp,scales=scale,tail_lengths_radian=lengths,
            anchor_powers=powers1,anchor_coefficients=coeff1,component_parity=parity,relative_ridge=ridge,
            derivative_weights=[1.,.15,.15,.15,.15],envelope_power=1)
        matrix,haudit=fit_periodic_vector_field(q[train],htarget[None,train],orders=[zero],powers=hp,
            scales=scale,tail_lengths_radian=lengths,anchor_powers=eye,anchor_coefficients=hlinear.T,
            component_parity=hparity,relative_ridge=ridge,derivative_weights=[1.],envelope_power=1)
        model=PeriodicQuadraticBath(L,force,matrix);v=model.evaluate(q,derivatives=False)
        err=v['response']-actual;dh=np.linalg.norm(v['hessian']-H,axis=(1,2))/np.linalg.norm(H,axis=(1,2))
        de=v['energy_lowering']-lower
        score=max(float(abs(de[held]).max())/2.,float(abs(err[held]).max())/.005,float(dh[held].max())/.05)
        row=dict(degree=degree,intrinsic_tail_length_radian=ell,relative_ridge=ridge,
            held_lowering_errors_cm=de[held].tolist(),held_response_max_A=float(abs(err[held]).max()),
            held_H_relative_Frobenius_max=float(dh[held].max()),train_lowering_RMS_cm=float(np.sqrt(np.mean(de[train]**2))),
            source_score=score,force_audit=faudit,matrix_audit=haudit)
        candidates.append(row);models.append(model);print('CANDIDATE',json.dumps(row),flush=True)
    selected=int(np.argmin([r['source_score'] for r in candidates]));model=models[selected]
    (out/'model.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    grid=np.array(list(itertools.product(*([np.linspace(-np.pi/2,np.pi/2,7)]*3+[np.linspace(-np.pi,np.pi,13)]))))
    potential=DampedPeriodicHermiteSurface.from_dict(json.loads((ROOT/'global_angular_chart/damped_periodic_case9.json').read_text()))
    wide=model.evaluate(grid,derivatives=False);E=potential.evaluate(grid,allow_extrapolation=True)+wide['energy_lowering'];k=int(np.argmin(E))
    report=dict(schema='matrix.benchmark.cartesian_normal_bath_fit.v1',new_QM=0,candidates=candidates,selected_index=selected,
        selected=candidates[selected],source_count=13,training_count=int(train.sum()),holdout_count=int(held.sum()),
        source_origin_force_offset_subtracted_hartree_per_A=z['force'][0].tolist(),
        minimum_wide_BO_cm=float(E[k]),minimum_wide_theta_degrees=np.degrees(grid[k]).tolist(),
        maximum_wide_response_A=float(abs(wide['response']).max()),
        minimum_wide_H_eigenvalue_cm_per_A2=float(np.linalg.eigvalsh(wide['hessian']).min()),
        frame_independent_of_isotope_mass=True,source_selection_only=True,
        source_qualified=bool(candidates[selected]['source_score']<=1),physical_continuation_qualified=False,final_DeltaVib_ready=False)
    np.savez_compressed(out/'parent_anchor.npz',force_quadratic_cm_per_A=g2,hessian_first_cm_per_A2=H1,
        q=q,actual_response_A=actual,actual_lowering_cm=lower,wide_q=grid,wide_BO_cm=E,wide_response_A=wide['response'])
    (out/'fit_audit.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()
