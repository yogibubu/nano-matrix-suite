"""Finite-source anchored harmonic bath on the unchanged four-coordinate chart."""
from pathlib import Path
import json,itertools,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
 if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.analytic_bath import AnalyticHarmonicBath,polynomial_basis,fit_weighted_feature_subspace
from matrix_dvr.periodic_hermite import angular_features
BASIS=os.environ.get("IA_BATH_BASIS","polynomial")
RCOND=float(os.environ.get('IA_BATH_RCOND','1e-9'))
BASIS_FN=angular_features if BASIS=="periodic" else polynomial_basis
CM=219474.6313632;BOHR=.529177210903

def save(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def main():
 if os.uname().nodename not in ['Mac.homenet.telecomitalia.it','oracle.sns.it']:raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';z=np.load(out/'native_source.npz');q=z['q'];d=4;nv=21;nb=17;train=~z['validation']&~z['reference'];held=z['validation'];scale=np.max(abs(q[train]),axis=0)
 # Diagonalize reflection only inside the existing transverse null space.
 D0=z['tangent_A_per_q'][0];reflected=D0.reshape(9,3,nv).copy();reflected[:,2]*=-1;R=np.linalg.lstsq(D0,reflected.reshape(27,nv),rcond=1e-12)[0];Rb=(R[d:,d:]+R[d:,d:].T)/2
 eigen,U=np.linalg.eigh(Rb);order=np.argsort(eigen)[::-1];U=U[:,order];parity=np.where(eigen[order]>0,1,-1)
 if max(abs(abs(eigen)-1))>1e-7 or sum(parity<0)!=2:raise ValueError('Transverse reflection partition is not 15 even plus 2 odd')
 T=np.eye(nv);T[d:,d:]=U;S=z['sonic_displacement_per_q']@T
 gradient=z['gradient_hartree_per_q']@T;Hfull=np.einsum('ai,nab,bj->nij',T,z['hessian_hartree_per_q2'],T,optimize=True)*CM
 D=np.einsum('nai,ij->naj',z['tangent_A_per_q'],T);DD=np.einsum('naij,ik,jl->nakl',z['second_A_per_q2'],T,T,optimize=True)
 # The exact source cubic is transported before any active/bath contraction.
 field=np.load(ROOT/'parent_cartesian_field.npz');m=z['masses_amu'];ref=z['reference_A'];x=field['coordinates_angstrom'];a=x-np.average(x,axis=0,weights=m);b=ref-np.average(ref,axis=0,weights=m);u,_,vt=np.linalg.svd((a*m[:,None]).T@b);rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
 if np.max(abs(a@rot-b))>1e-7:raise ValueError('Parent field and source reference differ')
 Ds=np.einsum('iam,ba->ibm',D[0].reshape(9,3,nv),rot).reshape(27,nv)/BOHR;DDs=np.einsum('iamn,ba->ibmn',DD[0].reshape(9,3,nv,nv),rot).reshape(27,nv,nv)/BOHR
 cubic=np.einsum('abc,ai,bj,ck->ijk',field['F3'],Ds,Ds,Ds,optimize=True);term=np.einsum('ab,aij,bk->ijk',field['F2'],DDs,Ds,optimize=True);cubic=(cubic+term+term.transpose(0,2,1)+term.transpose(2,0,1))*CM
 hb=Hfull[:,d:,d:];g=(gradient[:,d:]-gradient[0,d:])*CM;dg=Hfull[:,d:,:d];linear=Hfull[0,d:,:d];Q=cubic[d:,:d,:d];Q=(Q+Q.swapaxes(1,2))/2
 if BASIS=='periodic':
  invJ=np.linalg.inv(z['theta_first']);q=z['theta'];scale=np.max(abs(q[train]),axis=0)
  dg=np.einsum('nbi,nij->nbj',dg,invJ);linear=linear@invJ[0]
  Q=np.einsum('ai,bij,jc->bac',invJ[0].T,Q-np.einsum('bk,kij->bij',linear,z['theta_second'][0]),invJ[0])
 L0=np.linalg.cholesky(hb[0]);Ls=np.linalg.cholesky(hb);tri=list(zip(*np.tril_indices(nb)));target=np.column_stack([np.log(Ls[:,i,j]/L0[i,j]) if i==j else (Ls[:,i,j]-L0[i,j])/np.sqrt(L0[i,i]*L0[j,j]) for i,j in tri])
 eye=np.eye(d,dtype=int);anchor=np.zeros((len(tri),d))
 for k in range(d):
  hprime=np.einsum('bci,i->bc',cubic[d:,d:,:d],invJ[0,:,k]) if BASIS=='periodic' else cubic[d:,d:,k];a=np.linalg.solve(L0,hprime);a=np.linalg.solve(L0,a.T).T;P=np.tril(a);P[np.diag_indices(nb)]*=.5;Lprime=L0@P
  for c,(i,j) in enumerate(tri):anchor[c,k]=(Lprime[i,j]/L0[i,i] if i==j else Lprime[i,j]/np.sqrt(L0[i,i]*L0[j,j]))*scale[k]
 energy=(z['energy_hartree']-z['energy_hartree'][0])*CM;weight=1/np.sqrt(1+(energy/1500)**2)
 if BASIS=='periodic':
  bp=list(eye);bc=[linear[:,i] for i in range(d)]
  for i in range(d):
   bp.append(2*eye[i]);bc.append(.5*Q[:,i,i])
   for j in range(i+1,d):bp.append(eye[i]+eye[j]);bc.append(Q[:,i,j])
  bc=np.array(bc).T;baseforce=angular_features(q,bp,np.ones(d))@bc.T;basefirst=np.stack([angular_features(q,bp,np.ones(d),e)@bc.T for e in eye],axis=-1)
 else:
  baseforce=q@linear.T+.5*np.einsum('ni,bij,nj->nb',q,Q,q);basefirst=linear+np.einsum('bij,nj->nbi',Q,q)
 observations=np.stack([g-baseforce,*[(dg-basefirst)[:,:,i] for i in range(d)]]);orders=[np.zeros(d,int),*eye];factors=np.array([1.,.15,.15,.15,.15]) if BASIS=='periodic' else np.array([1.,.2,.2,.2,.2]);actual=-np.linalg.solve(hb,g[...,None])[...,0];lower=.5*np.einsum('ni,ni->n',g,actual)
 candidates=[];models=[]
 for force_extra in [0,2]:
  fp=[p for p in itertools.product(range(7),repeat=d) if 3<=sum(p)<=4+force_extra]
  # A component's parity determines the allowed total degree.
  mats=np.array([BASIS_FN(q,fp,scale,o) for o in orders]);coef=np.zeros((nb,len(fp)));force_ranks=[]
  for k in range(nb):
   ids=[i for i,p in enumerate(fp) if (-1)**sum(p)==parity[k]]
   A=mats[:,train][:,:,ids].reshape(-1,len(ids));Y=observations[:,train,k].reshape(-1,1);w=(factors[:,None]*weight[None,train]).ravel();c,audit=fit_weighted_feature_subspace(A,Y,w,rcond=RCOND);coef[k,ids]=c[:,0];force_ranks.append(audit['rank'])
  for hdegree in [2,3,4]:
   hp=[tuple(e) for e in eye]+[p for p in itertools.product(range(hdegree+1),repeat=d) if 2<=sum(p)<=hdegree];P=BASIS_FN(q,hp,scale);hc=np.zeros((len(tri),len(hp)));hc[:,:d]=anchor
   residual=target-P[:,:d]@anchor.T;ranks=[]
   for k,(i,j) in enumerate(tri):
    ids=[jterm for jterm,p in enumerate(hp) if sum(p)>=2 and (-1)**sum(p)==parity[i]*parity[j]]
    if ids:
     c,audit=fit_weighted_feature_subspace(P[train][:,ids],residual[train,k,None],weight[train],rcond=RCOND);hc[k,ids]=c[:,0];ranks.append(audit['rank'])
   model=AnalyticHarmonicBath(scale,Q,fp,coef,L0,hp,hc,force_linear=linear,basis_family=BASIS);values=model.evaluate(q,second=True)
   errors=values['energy_lowering']-lower;responseerror=values['response']-actual;herror=values['hessian']-hb;relative=np.linalg.norm(herror[held],axis=(1,2))/np.linalg.norm(hb[held],axis=(1,2))
   row=dict(basis_family=BASIS,rcond=RCOND,force_max_degree=4+force_extra,Hessian_max_degree=hdegree,force_component_ranks=force_ranks,Cholesky_component_ranks=sorted(set(ranks)),validation_lowering_errors_cm=errors[held].tolist(),validation_lowering_max_cm=float(max(abs(errors[held]))),validation_response_max_native=float(np.max(abs(responseerror[held]))),validation_Hessian_relative_Frobenius_max=float(max(relative)),training_lowering_RMS_cm=float(np.sqrt(np.mean(errors[train]**2))))
   row['qualified']=bool(row['validation_lowering_max_cm']<=2. and row['validation_response_max_native']<=.02 and max(relative)<=.05)
   candidates.append(row);models.append(model);print(json.dumps(row),flush=True)
 passing=[i for i,r in enumerate(candidates) if r['qualified']];chosen=min(passing,key=lambda i:(candidates[i]['force_max_degree']+candidates[i]['Hessian_max_degree'],candidates[i]['validation_lowering_max_cm'])) if passing else min(range(len(candidates)),key=lambda i:candidates[i]['validation_lowering_max_cm'])
 payload=dict(qualified=bool(passing),selection=candidates[chosen],candidates=candidates,model=models[chosen].to_dict(),active_modes=list(range(d)),bath_modes=list(range(d,nv)),bath_parity=parity.tolist(),full_coordinate_rechart=T.tolist(),new_QM=0,exact_reference_linear_active_bath_force=linear.tolist(),source_points=12,training=10,held_out=2,source_origin_force_subtracted_cm=(gradient[0,d:]*CM).tolist(),scope='Local quadratic 17-mode bath with anchored native cubic and positive Cholesky field; all field modes retained')
 save(out/('bath_model_'+BASIS+'_rcond'+str(RCOND)+'.json'),payload);np.savez_compressed(out/('bath_source_'+BASIS+'.npz'),q=q,native_q=z['q'],theta_first=z['theta_first'],theta_second=z['theta_second'],H=hb,g=g,dg=dg,reference_A=ref,masses_amu=m,sonic_displacement_per_q=S,coordinate_rechart=T,source_cubic_cm=cubic,gradient_hartree_per_q=gradient,hessian_cm=Hfull,tangents_A_per_q=D,second_A_per_q2=DD,bath_parity=parity,validation=z['validation'],reference=z['reference'])
 print('SELECTED',json.dumps(payload['selection']),flush=True)
if __name__=='__main__':main()
