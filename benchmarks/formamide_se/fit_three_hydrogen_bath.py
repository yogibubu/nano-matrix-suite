"""Extend the existing anchored transverse-response protocol to all three odd modes."""
from itertools import product
import hashlib
import json
import os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,CM,save
from matrix_dvr.analytic_bath import AnalyticHarmonicBath, polynomial_basis
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative


def powers(degree,minimum):
    return [p for p in product(range(degree+1),repeat=3) if minimum<=sum(p)<=degree and sum(p)%2==0]


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote finite-source fitting only')
    out=BASE/'adiabatic_3D'
    z=np.load(BASE/'native_modal_source_3D.npz');q=z['q'];active=z['active_modes'];bath=np.array([i for i in range(12) if i not in active])
    zero=np.argmin(np.linalg.norm(q,axis=1));train=~z['validation'];scale=np.max(abs(q),axis=0)
    H=z['hessian_hartree_per_q2'][:,bath][:,:,bath]*CM
    g=(z['gradient_hartree_per_q'][:,bath]-z['gradient_hartree_per_q'][zero,bath])*CM
    dg=z['hessian_hartree_per_q2'][:,bath][:,:,active]*CM
    cubicpath=ROOT/'isotope_fields/parent_cartesian_field.npz'
    field=np.load(cubicpath);cfg=np.load(ROOT/'DVR_NH2/chart.npz');ref=cfg['reference_A'];m=cfg['masses_amu']
    definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,ref,m,max_iterations=80,tolerance=1e-12)
    B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=ref).rows);aug=np.vstack([B,chart.rigid_constraint_rows])
    D=np.linalg.solve(aug,np.vstack([cfg['sonic_displacement_per_q'],np.zeros((6,12))]))
    bp=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=ref)
    if bp.numerical_fallback_primitives:raise ValueError('Analytic native chart curvature required')
    second=-np.linalg.solve(aug,np.vstack([np.einsum('iac,aj,ck->ijk',bp.to_dense(),D,D).reshape(12,144),np.zeros((6,144))])).reshape(18,12,12)
    x=field['coordinates_angstrom'];a=x-np.average(x,axis=0,weights=m);b=ref-np.average(ref,axis=0,weights=m)
    u,_,vt=np.linalg.svd((a*m[:,None]).T@b);rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    if np.max(abs(a@rotation-b))>1e-7:raise ValueError('Full Cartesian field and native reference frames disagree')
    Ds=np.einsum('iam,ba->ibm',D.reshape(6,3,12),rotation).reshape(18,12)/.529177210903
    ss=np.einsum('iamn,ba->ibmn',second.reshape(6,3,12,12),rotation).reshape(18,12,12)/.529177210903
    T3=np.einsum('abc,ai,bj,ck->ijk',field['F3'],Ds,Ds,Ds,optimize=True)
    term=np.einsum('ab,aij,bk->ijk',field['F2'],ss,Ds,optimize=True)
    T3=(T3+term+term.transpose(0,2,1)+term.transpose(2,0,1))*CM
    Q=T3[bath][:,active][:,:,active]
    if np.max(abs(Q-Q.swapaxes(-1,-2)))>1e-5:
        raise ValueError('Nonsymmetric native cubic anchor')
    Q=.5*(Q+Q.swapaxes(-1,-2))
    L0=np.linalg.cholesky(H[zero]);L=np.linalg.cholesky(H)
    triangles=list(zip(*np.tril_indices(len(bath))))
    target_chol=np.column_stack([np.log(L[:,i,j]/L0[i,j]) if i==j else
        (L[:,i,j]-L0[i,j])/np.sqrt(L0[i,i]*L0[j,j]) for i,j in triangles])
    energy=(z['energy_hartree']-z['energy_hartree'][zero])*CM
    weight=1/np.sqrt(1+(energy/1500)**4)
    baseline=.5*np.einsum('ni,bij,nj->nb',q,Q,q)
    baseline_first=np.einsum('bij,nj->nbi',Q,q)
    target=np.stack([g-baseline,*[(dg-baseline_first)[:,:,i] for i in range(3)]])
    factors=np.array([1.,.2,.2,.2])
    orders=[np.zeros(3,int),*np.eye(3,dtype=int)]
    groups={}
    for k in np.flatnonzero(train):
        key=min(tuple(np.round(q[k],8)),tuple(np.round(-q[k],8)))
        groups.setdefault(key,[]).append(k)
    folds=[[] for _ in range(5)]
    for k,ids in enumerate(groups.values()):folds[k%5].extend(ids)
    forces=[];chol=[]
    for degree in (4,6,8):
        p=powers(degree,4);A=np.array([polynomial_basis(q,p,scale,o) for o in orders])
        Aw=A*factors[:,None,None]*weight[None,:,None]
        yw=target*factors[:,None,None]*weight[None,:,None]
        coef,_,rank,_=np.linalg.lstsq(Aw[:,train].reshape(-1,len(p)),yw[:,train].reshape(-1,len(bath)),rcond=1e-12)
        if rank!=len(p):continue
        cv=np.zeros((len(q),len(bath)));valid=True
        for ids in folds:
            keep=train.copy();keep[ids]=False
            c,_,r,_=np.linalg.lstsq(Aw[:,keep].reshape(-1,len(p)),yw[:,keep].reshape(-1,len(bath)),rcond=1e-12)
            valid &= r==len(p);cv[ids]=A[0,ids]@c-target[0,ids]
        forces.append(dict(degree=degree,powers=p,coef=coef.T,cv_RMS=float(np.sqrt(np.mean(cv[train&(energy<2000)]**2))),rank_complete=bool(valid)))
    for degree in (2,4,6):
        p=powers(degree,2);A=polynomial_basis(q,p,scale)
        coef,_,rank,_=np.linalg.lstsq(A[train]*weight[train,None],target_chol[train]*weight[train,None],rcond=1e-12)
        if rank==len(p):chol.append(dict(degree=degree,powers=p,coef=coef.T))
    actual=-np.linalg.solve(H,g[...,None])[...,0]
    actual_energy=.5*np.einsum('ni,ni->n',g,actual)
    candidates=[];models=[]
    for f in forces:
        for c in chol:
            model=AnalyticHarmonicBath(scale,Q,f['powers'],f['coef'],L0,c['powers'],c['coef'])
            evaluated=model.evaluate(q)
            de=evaluated['energy_lowering']-actual_energy
            db=evaluated['response']-actual
            dh=evaluated['hessian']-H
            relative=float(np.max(np.linalg.norm(dh[~train],axis=(1,2))/np.linalg.norm(H[~train],axis=(1,2))))
            row=dict(force_degree=f['degree'],Hessian_degree=c['degree'],
                force_group_CV_low_energy_RMS_cm=f['cv_RMS'],force_group_CV_full_rank=f['rank_complete'],
                validation_lowering_max_cm=float(max(abs(de[~train]))),
                validation_response_max_q=float(np.max(abs(db[~train]))),validation_Hessian_relative_Frobenius_max=relative,
                training_low_energy_lowering_RMS_cm=float(np.sqrt(np.mean(de[train&(energy<2000)]**2))))
            row['qualified']=bool(f['rank_complete'] and row['validation_lowering_max_cm']<=2 and row['validation_response_max_q']<=.02 and relative<=.05)
            candidates.append(row);models.append(model)
    valid=[i for i,r in enumerate(candidates) if r['qualified']]
    chosen=min(valid,key=lambda i:(candidates[i]['force_group_CV_low_energy_RMS_cm'],candidates[i]['force_degree']+candidates[i]['Hessian_degree'])) if valid else min(range(len(candidates)),key=lambda i:candidates[i]['validation_lowering_max_cm'])
    model=models[chosen];row=candidates[chosen]
    derivative_error=0.
    for point in [np.array([.2,-.3,.1]),np.array([-.4,.2,.3])]:
        result=model.evaluate(point)
        for j in range(3):
            delta=1e-5*np.eye(3)[j]
            numerical=(model.evaluate(point+delta)['response']-model.evaluate(point-delta)['response'])/2e-5
            derivative_error=max(derivative_error,float(np.max(abs(numerical-result['response_first'][:,j]))))
    if derivative_error>1e-7:
        raise RuntimeError('Analytic response derivative identity failed')
    payload=dict(model=model.to_dict(),active_modes=active.tolist(),bath_modes=bath.tolist(),qualified=row['qualified'],
        selection=row,candidates=candidates,response_jacobian_max_error=derivative_error,
        selection_policy='Lowest grouped training CV force error among candidates satisfying reserved-point energy/response/Hessian gates; no microwave targets',
        source_points=95,training_points=90,validation_points=5,new_QM_jobs=0,selection_uses_MW_data=False,
        native_cubic_source_sha256=hashlib.sha256(cubicpath.read_bytes()).hexdigest(),
        reference_force_subtracted_cm=(z['gradient_hartree_per_q'][zero,bath]*CM).tolist(),
        scope='Local quadratic nine-even-mode relaxation; exact native cubic anchor, positive analytic Hessian; no QM at shifted geometries')
    save(out/'bath_model.json',payload)
    save(out/'source_response.json',dict(q=q.tolist(),response=actual.tolist(),energy_lowering_cm=actual_energy.tolist(),
        reference_Hessian_cm=H[zero].tolist(),active_modes=active.tolist(),bath_modes=bath.tolist()))
    print(json.dumps({k:v for k,v in payload.items() if k not in ('model','candidates')},indent=2),flush=True)


if __name__=='__main__':main()
